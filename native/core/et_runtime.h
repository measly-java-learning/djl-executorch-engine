#ifndef MEASLY_ET_RUNTIME_H
#define MEASLY_ET_RUNTIME_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <type_traits>
#include <vector>

namespace measly::et {

// Borrowed input: data is a host pointer the caller keeps valid across forward().
// NOT zero-copy end to end. ExecuTorch's Method::set_input copies this into its arena for any
// input where MethodMeta::input_tensor_meta(i)->is_memory_planned() is true -- the export
// default (MemoryPlanningPass(alloc_graph_input=True)) -- and borrows the pointer only when
// the .pte was exported with alloc_graph_input=False.
struct InputDesc {
  const void* data;
  std::vector<int64_t> shape;
  int8_t scalarType;  // ExecuTorch ScalarType code
};

// Non-owning view of a single input tensor. Identical contract to InputDesc, without requiring the
// caller to heap-allocate a std::vector<int64_t> per input (used by the JNI hot path).
struct InputView {
  const void* data;
  std::span<const int64_t> shape;
  int8_t scalarType;  // ExecuTorch ScalarType code
};

// Borrowed output: data points into ExecuTorch's host arena, valid until the next
// forward()/destroy on the originating EtRuntime. Single-copy out happens in the consumer.
struct OutputView {
  std::vector<int64_t> shape;
  int8_t scalarType;
  const void* data;
  size_t nbytes;
};

// Static metadata for the "forward" method.
struct MethodMeta {
  int numInputs;
  std::vector<int8_t> inputScalarTypes;           // -1 for a non-tensor input
  std::vector<std::vector<int64_t>> inputShapes;   // per tensor input; empty for non-tensor (-1)
  // 1 = memory-planned: ExecuTorch copies this input into its arena at set_input; 0 = borrowed
  // pointer. Non-tensor inputs are 0 (no TensorInfo exists).
  std::vector<uint8_t> inputMemoryPlanned;
  // TensorInfo::name() per input: the exported graph's own record of what each positional input
  // is, independent of and not validated against NDList order on the Java side. Empty string for
  // a nameless tensor (TensorInfo::name() itself may return empty) and for a non-tensor input (no
  // TensorInfo exists). Purely diagnostic today -- nothing matches inputs by name -- but it is
  // what makes a positional mismatch (e.g. a source model with keyword-argument forward() whose
  // torch.export flattening order does not match what a caller assumed) readable in an error
  // message instead of requiring a native debugging session to notice.
  std::vector<std::string> inputNames;
  // Declared byte count per input, from TensorInfo::nbytes() at load. Exact for a static shape,
  // an upper bound for a dynamic one; 0 for a non-tensor input. Staging slots are sized from this
  // at construction, so a slot only ever grows when an input exceeds its declared bound.
  std::vector<size_t> inputNbytes;
  // Sum of MethodMeta::memory_planned_buffer_size(i) over num_memory_planned_buffers(), captured
  // once at load. This is ExecuTorch's planned activation arena for "forward". It does NOT include
  // the XNNPACK delegate workspace: xnn_workspace_t is opaque in the shipped xnnpack.h (create and
  // release only, no size accessor), and under the default `global` sharing mode that workspace is
  // not per-model in any case. Treat this as an exact lower bound on native footprint, not a total.
  size_t plannedArenaBytes = 0;
};

// " (name 'x')" for input i's exported tensor name, or "" when out of range or nameless. Shared by
// every per-input diagnostic that can fire during marshalling -- EtRuntime::forward()'s own
// exceptions and the JNI shim's, which has no access to a TU-local helper in et_runtime.cpp.
inline std::string nameSuffix(const MethodMeta& meta, size_t i) {
  if (i >= meta.inputNames.size() || meta.inputNames[i].empty()) {
    return "";
  }
  return " (name '" + meta.inputNames[i] + "')";
}

struct ForwardState;  // pimpl
struct RuntimeState;  // pimpl

// Platform tick-to-nanosecond conversion factor from ExecuTorch's PAL:
//   nanoseconds = ticks * numerator / denominator
struct TickRatio {
  uint64_t numerator = 1;
  uint64_t denominator = 1;
};

// Cumulative per-operator (or per-delegate) timing aggregate captured non-destructively while
// profiling is active. Intended for cold-path monitoring (EtEngineStats / JMX).
struct OpTiming {
  std::string name;
  bool isDelegate = false;
  uint64_t callCount = 0;
  uint64_t totalNanos = 0;
  uint64_t maxNanos = 0;
};

// Model file loading strategy, matching executorch::extension::Module::LoadMode.
enum class LoadMode : int {
  File = 0,                      // Read whole .pte into heap memory (FileDataLoader)
  Mmap = 1,                      // Memory-map .pte without mlock (MmapDataLoader::NoMlock)
  MmapUseMlock = 2,              // Memory-map + mlock; fail load if mlock fails
  MmapUseMlockIgnoreErrors = 3,  // Memory-map + mlock; ignore mlock failure
  MmapUseMadvise = 4,            // Memory-map + madvise(MADV_WILLNEED | MADV_SEQUENTIAL)
};

// Profiling verbosity level, matching executorch::runtime::EventTracerProfilingLevel.
enum class ProfilingLevel : int {
  AllEvents = 0,   // kProfileAllEvents (default)
  MethodOnly = 1,  // kProfileMethodOnly (method-level timing without per-op events)
};

// Debug output capture level, matching executorch::runtime::EventTracerDebugLogLevel.
// Values other than None require a DataSinkMode (MemoryBuffer or File).
enum class DebugLogLevel : int {
  None = 0,                 // kNoLogging (default)
  ProgramOutputs = 1,       // kProgramOutputs
  IntermediateOutputs = 2,  // kIntermediateOutputs
};

// Storage backend for ETDump debug blobs (tensor outputs logged under DebugLogLevel != None).
enum class DataSinkMode : int {
  None = 0,
  MemoryBuffer = 1,  // Bounded in-memory BufferDataSink; pulled via EtRuntime::debugBuffer()
  File = 2,          // Streaming BoundedFileDataSink; written to debugFilePath with optional cap
};

// Per-model profiling configuration. All sub-options require enabled == true.
struct ProfilingConfig {
  // Minimum non-zero static ETDump buffer size. ExecuTorch's ETDumpGen constructor hard-aborts
  // (ET_CHECK_MSG: buffer.size() > 131520, etdump_flatcc.cpp:202) if a smaller static Span is
  // supplied, so validateProfilingConfig() rejects anything in (0, kMinStaticEtdumpBufferBytes)
  // with std::invalid_argument before ETDumpGen is ever constructed.
  static constexpr size_t kMinStaticEtdumpBufferBytes = 131521;

  bool enabled = false;
  ProfilingLevel profilingLevel = ProfilingLevel::AllEvents;
  DebugLogLevel debugLogLevel = DebugLogLevel::None;
  // 0 = malloc-backed dynamic growth (default); > 0 = bounded static buffer passed to ETDumpGen.
  size_t etdumpBufferBytes = 0;
  DataSinkMode dataSink = DataSinkMode::None;
  // MemoryBuffer: fixed buffer capacity in bytes (must be > 0).
  // File: optional maximum file size cap in bytes (0 = uncapped).
  size_t debugBufferBytes = 0;
  // Required when dataSink == DataSinkMode::File.
  std::string debugFilePath;
  // Optional delegation intermediate-output allowlist (empty = log all delegate intermediates).
  std::vector<std::string> delegateFilterNames;
  std::vector<int32_t> delegateFilterIds;
};

// Owns the ExecuTorch EValue vector backing the views. RAII: dropping it ends the view lifetime.
class ForwardResult {
 public:
  explicit ForwardResult(std::unique_ptr<ForwardState> state);
  ~ForwardResult();
  ForwardResult(ForwardResult&&) noexcept;
  ForwardResult& operator=(ForwardResult&&) noexcept;
  ForwardResult(const ForwardResult&) = delete;
  ForwardResult& operator=(const ForwardResult&) = delete;
  std::span<const OutputView> outputs() const;

 private:
  std::unique_ptr<ForwardState> state_;
};

// Owns the ExecuTorch Module. Throws std::runtime_error on load/forward/meta failure.
class EtRuntime {
 public:
  // workspaceSharingMode: XNNPACK workspace sharing for THIS model, supplied as a per-load backend
  // runtime spec (Module::load(LoadBackendOptionsMap)). 0=Disabled, 1=PerModel, 2=Global, matching
  // executorch::backends::xnnpack::WorkspaceSharingMode in backends/xnnpack/runtime/XNNPACKBackend.h
  // -- a header the runtime tarball does NOT install, hence the hardcoded values.
  //
  // -1 omits the spec entirely, leaving whatever default the runtime was compiled with (Global for
  // our pin: EXECUTORCH_XNNPACK_SHARED_WORKSPACE=ON). Omitting is deliberately not the same as
  // passing 2 -- it follows the pin rather than pinning a value we would have to keep in sync.
  //
  // Any other value is passed through to ExecuTorch, which rejects it at delegate init and fails
  // the load. et_runtime_test.cpp depends on that to prove the spec reaches the backend.
  //
  // traceEvents attaches an ExecuTorch ETDump event tracer to this model. Costs are real and the
  // buffer is unbounded until pulled (see etDump), so this is a diagnostic, not a production mode.
  // Throws when the linked runtime has no event tracer -- profiling that silently records nothing
  // is worse than a failed load.
  explicit EtRuntime(const std::string& ptePath, int workspaceSharingMode = -1,
                     bool traceEvents = false, LoadMode loadMode = LoadMode::File,
                     const std::string& methodName = "forward",
                     bool shareMemoryArenas = false);
  // Rich profiling configuration overload. Validates config invariants before constructing Module
  // (throws std::invalid_argument on inconsistent config, invalid LoadMode, or unknown methodName;
  // std::runtime_error when devtools is unavailable or the file sink cannot be opened).
  EtRuntime(const std::string& ptePath, int workspaceSharingMode,
            const ProfilingConfig& profiling, LoadMode loadMode = LoadMode::File,
            const std::string& methodName = "forward",
            bool shareMemoryArenas = false);
  ~EtRuntime();
  EtRuntime(const EtRuntime&) = delete;
  EtRuntime& operator=(const EtRuntime&) = delete;

  // Sorted list of all method names declared in the loaded .pte program.
  std::vector<std::string> methodNames() const;
  // Name of the default method loaded at construction (slot 0; "forward" unless overridden).
  const std::string& defaultMethodName() const;
  // Idempotently loads and validates a named method from the .pte, returning its stable integer
  // methodId (0 for the default method). Runs the same load-time safety guards (OpenVINO,
  // alloc_graph_output=False, non-tensor inputs, dtype sizing) as construction.
  int loadMethod(const std::string& methodName);

  MethodMeta methodMeta() const;
  MethodMeta methodMeta(int methodId) const;

  // Total bytes currently held by this runtime's input staging slots across all loaded methods.
  // Returns 0 when every input is memory-planned (the export default) -- planned inputs are never
  // staged, so their slots stay at capacity 0. Cold path: O(totalInputs), intended for a
  // monitoring poll, not the forward path.
  size_t stagingBytes() const;

  ForwardResult forward(std::span<const InputDesc> inputs);
  ForwardResult forward(int methodId, std::span<const InputDesc> inputs);

  // Zero-allocation scoped forward: invokes `callback(userData, outputs)` synchronously with
  // borrowed OutputViews backed by RuntimeState-owned scratch metadata and ExecuTorch's output
  // arena. Both the OutputView descriptors and their data pointers are valid ONLY for the duration
  // of the callback -- callers cannot retain a stale view past return.
  using OutputCallback = void (*)(void* userData, std::span<const OutputView> outputs);
  void forwardBorrowed(std::span<const InputView> inputs, OutputCallback callback, void* userData);
  void forwardBorrowed(int methodId, std::span<const InputView> inputs, OutputCallback callback,
                       void* userData);

  template <typename Fn>
  void forward(std::span<const InputView> inputs, Fn&& consumeOutputs) {
    forward(0, inputs, std::forward<Fn>(consumeOutputs));
  }

  template <typename Fn>
  void forward(int methodId, std::span<const InputView> inputs, Fn&& consumeOutputs) {
    auto trampoline = [](void* ctx, std::span<const OutputView> outputs) {
      (*static_cast<std::remove_reference_t<Fn>*>(ctx))(outputs);
    };
    forwardBorrowed(methodId, inputs, trampoline, &consumeOutputs);
  }

  // Finalized ETDump covering every forward since the last call, or empty when not tracing and
  // when no forward has run yet. Each forward appends one "Execute" block; the runtime resets the
  // generator on the first block after a finalize, so pulling IS the drain.
  //
  // Unlike OutputView, the returned bytes are owned by the caller and outlive this runtime.
  //
  // Calling twice with no forward in between returns a copy of the same bytes: upstream's
  // get_etdump_data() matches none of its guard branches in the finalized state and would run the
  // builder's end sequence a second time, so the cached copy is a correctness guard, not an
  // optimization.
  std::vector<uint8_t> etDump();

  // Captured debug tensor bytes when DataSinkMode::MemoryBuffer is configured; empty otherwise.
  // Returns the slice [0 .. usedBytes) written so far.
  std::vector<uint8_t> debugBuffer() const;

  // Non-destructive profiling telemetry for monitoring (EtEngineStats / JMX). Never drains the
  // ETDump buffer or mutates builder state.
  size_t profileEventBlocks() const;
  int64_t profileDebugBufferUsedBytes() const;
  std::vector<OpTiming> profileOpTimings() const;

 private:
  std::unique_ptr<RuntimeState> state_;
};

// Intra-op (XNNPACK) thread pool size, backed by ExecuTorch's process-global
// extension::threadpool singleton. The pool sizes itself to the performance-core count by
// default and nothing reads an env var (verified for v1.3.1: no getenv in extension/threadpool,
// the vendored pthreadpool, XNNPACK init, or cpuinfo), so this is the ONLY control surface.
//
// setIntraOpThreads returns the count in effect AFTER the attempt. Upstream's
// _unsafe_reset_threadpool always returns true (it early-returns for n == 0 and for
// n == get_thread_count()), so a bool status would be meaningless -- callers compare instead.
//
// Enforced, not just documented: the core refuses a reset once any EtRuntime has been
// constructed -- a logged no-op returning the current count. XNNPACK captures the
// pthreadpool_t when it creates a runtime, and _unsafe_reset_threadpool destroys the old pool
// object, so a late reset is a use-after-free on the next forward(), not merely a race.
uint32_t setIntraOpThreads(uint32_t n);
uint32_t intraOpThreads();

// Size in bytes of the XNNPACK delegate's memory arena, or -1 when it cannot be read.
//
// Read through the backend-options API by string: XNNPACKBackend.h is not an installed header,
// so the backend name and option key cannot be included and are spelled out in the .cpp.
//
// Three properties a caller must not paper over:
//   * Process-wide. The runtime pins EXECUTORCH_XNNPACK_SHARED_WORKSPACE=ON, so every delegate
//     instance shares one arena and this figure is already the total. Never sum it per model.
//   * A high-water mark, including allocator alignment padding. The arena grows on demand and is
//     never shrunk, so it is the peak, not the live footprint, and slightly over-states tensor data.
//   * 0 before the first XNNPACK-delegated method loads. The arena is created lazily during
//     delegate init, so a 0 there is the correct answer, not a broken accessor -- which is why
//     failure is reported as -1 and never folded into 0.
//
// The option is a vendored patch in the pinned distribution, not upstream ExecuTorch. Against a
// stock runtime this returns -1 rather than failing to build, since it names the key by string.
int64_t xnnpackWorkspaceBytes();

// True when this build linked a runtime whose event tracer is compiled in, i.e. when profiling can
// actually record. Compile-time constant: the capability is a property of the linked runtime, not
// of anything discoverable at run time.
bool devtoolsAvailable();

// Platform tick-to-nanosecond conversion factor reported by ExecuTorch's PAL.
TickRatio ticksToNsRatio();

// True if `ptePath`'s "forward" method is delegated to `backend` (e.g. "OpenvinoBackend").
//
// Reads METADATA ONLY: it builds a bare Module and asks method_meta, never load_forward(). That
// distinction is the whole point. EtRuntime's ctor calls load_forward() unconditionally, and for a
// delegated model that IS delegate init -- which for OpenVINO means a dlopen under std::call_once
// with no retry. Anything that needs to act before delegate init must ask through here.
//
// Throws std::runtime_error if the file cannot be opened or its program cannot be read. Reporting
// false there would be indistinguishable from "needs no delegate" and would hide the real error.
bool pteUsesBackend(const std::string& ptePath, const std::string& backend);

// True if `backend` is registered in this build, i.e. its archive was linked. Answers "was the
// delegate compiled in", NOT "is it configured to run" -- registration is a link-time fact.
//
// Exposed because the two states need different advice and only the caller can tell them apart. A
// build with no delegate cannot run the model at all (re-export is the fix); a build WITH the
// delegate but no OpenVINO runtime for this platform can (supply a runtime). The delegate ships in
// every Linux runtime tarball, including linux-aarch64, while the OpenVINO runtime bundle is
// published for fewer platforms -- so the second case is real, not hypothetical.
bool isBackendRegistered(const std::string& backend);

// OpenVINO's own default CPU inference precision on this host ("f32", "bf16", ...), or
// "unavailable" if it cannot be determined.
//
// Reads through a FRESHLY CREATED ov::Core, so it reports what OpenVINO picks when nothing sets
// INFERENCE_PRECISION_HINT -- derived from CPU capability alone. That is NOT what a delegated model
// computes in. Since ExecuTorch 1.6.0, OpenvinoBackend::init() sets the hint on its own Core at
// import: the program's "inference_precision" compile spec when present, else "f32" on a CPU device
// (backends/openvino/runtime/OpenvinoBackend.cpp). ExecuTorch exposes no way to read that Core's
// value back, so this cannot report the per-model precision; it answers only whether the host has
// the bf16 hardware that makes a bf16-lowered program worthwhile.
//
// Creating a Core loads the CPU plugin and is not cheap. This is an on-demand diagnostic: never
// call it on the hot path or during model load.
std::string openVinoInferencePrecision(const std::string& libPath);

}  // namespace measly::et
#endif  // MEASLY_ET_RUNTIME_H
