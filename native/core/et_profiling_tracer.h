#ifndef MEASLY_ET_PROFILING_TRACER_H
#define MEASLY_ET_PROFILING_TRACER_H

#ifdef ET_HAVE_DEVTOOLS

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include <executorch/devtools/etdump/data_sinks/data_sink_base.h>
#include <executorch/devtools/etdump/etdump_flatcc.h>
#include <executorch/runtime/core/event_tracer.h>
#include <executorch/runtime/core/span.h>

#include "et_runtime.h"

namespace measly::et {

// EventTracer implementation backed by an owned ETDumpGen, adding two capabilities:
//   1. A bounded, non-destructive live per-operator timing table for JMX / EtEngineStats polling.
//   2. Clean static-buffer draining: upstream ETDumpGen::reset() (verified in ExecuTorch 1.6.0-1)
//      resets flatcc_builder but does NOT rewind ETDumpStaticAllocator::front_cursor/front_left, so
//      subsequent dumps keep growing backwards in a fixed buffer until exhaustion. Owning ETDumpGen
//      by unique_ptr lets drainEtDump() reconstruct it over the same caller-owned static Span while
//      keeping the EventTracer* held by Module/Method permanently stable.
//
// Syncs all non-virtual EventTracer base fields (chain_id_, debug_handle_, bundled_input_index_,
// event_tracer_debug_level_, event_tracer_profiling_level_) into inner_ before forwarding.
class EtProfilingTracer final : public executorch::runtime::EventTracer {
 public:
  static constexpr size_t kMaxTrackedOps = 512;

  explicit EtProfilingTracer(
      executorch::runtime::Span<uint8_t> staticBuffer = {nullptr, static_cast<size_t>(0)});
  ~EtProfilingTracer() override = default;

  void setDataSink(executorch::etdump::DataSinkBase* sink);
  executorch::etdump::DataSinkBase* dataSink() const;

  void create_event_block(const char* name) override;

  executorch::runtime::EventTracerEntry start_profiling(
      const char* name,
      executorch::runtime::ChainID chain_id = -1,
      executorch::runtime::DebugHandle debug_handle = 0) override;

  void end_profiling(executorch::runtime::EventTracerEntry prof_entry) override;

  executorch::runtime::EventTracerEntry start_profiling_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index) override;

  void end_profiling_delegate(
      executorch::runtime::EventTracerEntry prof_entry,
      const void* metadata,
      size_t metadata_len) override;

  void log_profiling_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      et_timestamp_t start_time,
      et_timestamp_t end_time,
      const void* metadata,
      size_t metadata_len) override;

  void track_allocation(
      executorch::runtime::AllocatorID id,
      size_t size) override;

  executorch::runtime::AllocatorID track_allocator(const char* name) override;

  executorch::runtime::Result<bool> log_evalue(
      const executorch::runtime::EValue& evalue,
      executorch::runtime::LoggedEValueType evalue_type =
          executorch::runtime::LoggedEValueType::kIntermediateOutput) override;

  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      const executorch::aten::Tensor& output) override;

  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      const executorch::runtime::ArrayRef<executorch::aten::Tensor> output) override;

  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      const int& output) override;

  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      const bool& output) override;

  executorch::runtime::Result<bool> log_intermediate_output_delegate(
      const char* name,
      executorch::runtime::DelegateDebugIntId delegate_debug_index,
      const double& output) override;

  void set_delegation_intermediate_output_filter(
      executorch::runtime::EventTracerFilterBase* event_tracer_filter) override;

  // Finalizes and copies the ETDump bytes, releases dynamic flatcc memory via
  // flatcc_builder_aligned_free, or reconstructs inner_ over the static Span so the next forward
  // starts fresh from the end of the static buffer.
  std::vector<uint8_t> drainEtDump();

  // Non-destructive monitoring queries.
  size_t eventBlockCount() const;
  std::vector<OpTiming> snapshotOpTimings() const;

 private:
  struct ActiveSpan {
    int64_t eventId;
    std::string name;
    bool isDelegate;
  };

  struct OpAccum {
    uint64_t callCount = 0;
    uint64_t totalTicks = 0;
    uint64_t maxTicks = 0;
    bool isDelegate = false;
  };

  void rebuildInner();
  void syncBaseStateToInner();
  void recordCompleted(const std::string& name, bool isDelegate, uint64_t durationTicks);

  executorch::runtime::Span<uint8_t> staticBuffer_;
  executorch::etdump::DataSinkBase* dataSink_ = nullptr;
  executorch::runtime::EventTracerFilterBase* filter_ = nullptr;
  std::unique_ptr<executorch::etdump::ETDumpGen> inner_;

  // Only accessed on the owning execution thread (same one-model-per-thread contract as forward()).
  std::vector<ActiveSpan> active_;

  // Guarded by mu_ so JMX / EtEngineStats.snapshot() can read safely without interfering with
  // ETDump accumulation.
  mutable std::mutex mu_;
  std::unordered_map<std::string, OpAccum> ops_;
};

}  // namespace measly::et

#endif  // ET_HAVE_DEVTOOLS
#endif  // MEASLY_ET_PROFILING_TRACER_H
