package org.measly.executorch.engine;

import ai.djl.BaseModel;
import ai.djl.MalformedModelException;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import org.measly.executorch.jni.EtMethodMeta;
import org.measly.executorch.jni.EtNative;
import org.measly.executorch.profiling.EtDumpParser;
import org.measly.executorch.profiling.EtDumpReport;
import org.measly.executorch.profiling.EtProfilingConfig;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.FileNotFoundException;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;

/** ExecuTorch {@link ai.djl.Model}: loads a .pte and owns its native handle via the block. */
public class EtModel extends BaseModel {

    private static final Logger logger = LoggerFactory.getLogger(EtModel.class);

    private static final String PTE_SUFFIX = ".pte";

    EtModel(String name, NDManager manager) {
        super(name);
        this.manager = manager;
        this.manager.setName("etModel");
        dataType = DataType.FLOAT32;
    }

    @Override
    public void load(Path modelPath, String prefix, Map<String, ?> options)
            throws IOException, MalformedModelException {
        setModelDir(modelPath);
        if (block != null) {
            throw new UnsupportedOperationException("ExecuTorch does not support dynamic blocks");
        }
        Path modelFile;
        if (prefix != null) {
            modelFile = findPteFile(prefix);
        } else {
            modelFile = findPteFile(modelName, modelDir.toFile().getName(), "model.pte");
        }
        if (modelFile == null) {
            throw new FileNotFoundException(".pte file not found in: " + modelPath);
        }
        // Per-model, resolved fresh on every load: nothing is sealed, and load order does not
        // matter. Throws IllegalArgumentException for a bad per-model option. Resolved before the
        // intra-op seal below so a bad option here fails fast, before anything irreversible happens.
        int workspaceSharingMode =
                EtWorkspaceSharing.resolve(options, System.getProperty(EtWorkspaceSharing.PROPERTY));
        int loadMode = EtLoadMode.resolve(options, System.getProperty(EtLoadMode.PROPERTY));
        String methodName = EtMultiMethodOptions.resolveMethodName(options);
        boolean shareMemoryArenas = EtMultiMethodOptions.resolveShareMemoryArenas(options);
        // Per-model, like the sharing mode: resolved fresh on every load, nothing sealed. Throws
        // IllegalArgumentException for any bad or inconsistent option, before anything irreversible.
        EtProfilingConfig profilingConfig = EtProfilingConfig.fromOptions(options);
        boolean profiling = profilingConfig.isEnabled();
        if (profiling && !EtNative.devtoolsAvailable()) {
            throw new UnsupportedOperationException(
                    "profiling requested but this platform's ExecuTorch runtime has no event tracer"
                            + " compiled in; profiling is not provisioned here");
        }
        // First load seals the process-global intra-op thread pool (applies pending/property value,
        // logs the outcome); later loads are no-ops. Must precede loadModule: delegate init during
        // load submits work to the pool.
        EtEngine.sealIntraOpThreads();
        logger.info(
                "model {} method={} shareMemoryArenas={} workspaceSharingMode={} loadMode={}"
                        + " profiling={}",
                getName(),
                methodName,
                shareMemoryArenas,
                EtWorkspaceSharing.name(workspaceSharingMode),
                EtLoadMode.name(loadMode),
                profiling);
        // Not unit-tested below this point: loadModule/methodMeta/destroy require the native library
        // (integration-tested via EtModelTest#loadAndForwardAddModel).
        // Before loadModule, never after: that call constructs the native runtime, whose ctor calls
        // load_method() -- delegate init. For OpenVINO that is a dlopen under std::call_once with
        // no retry, so anything we need to configure has to be configured by now. Cheap in the
        // common case: returns immediately once configured, and when no bundle is on the classpath.
        OpenVinoRuntime.ensureReady(modelFile);
        // Timed from here so loadNanos covers delegate initialisation: EtRuntime's constructor
        // calls Module::load_method() unconditionally, so the XNNPACK setup cost lands in load,
        // not in the first forward.
        final long loadStartNanos = System.nanoTime();
        long handle;
        if (profiling) {
            String[] filterNames =
                    profilingConfig.getDelegateFilterNames().isEmpty()
                            ? null
                            : profilingConfig.getDelegateFilterNames().toArray(new String[0]);
            int[] filterIds = null;
            if (!profilingConfig.getDelegateFilterIds().isEmpty()) {
                filterIds =
                        profilingConfig.getDelegateFilterIds().stream()
                                .mapToInt(Integer::intValue)
                                .toArray();
            }
            handle =
                    EtNative.loadModuleWithProfiling(
                            modelFile.toString(),
                            workspaceSharingMode,
                            loadMode,
                            true,
                            profilingConfig.getProfilingLevel().nativeCode(),
                            profilingConfig.getDebugLogLevel().nativeCode(),
                            profilingConfig.getEtdumpBufferBytes(),
                            profilingConfig.getDataSinkMode(),
                            profilingConfig.getDebugBufferBytes(),
                            profilingConfig.getDebugFilePath(),
                            filterNames,
                            filterIds,
                            methodName,
                            shareMemoryArenas);
        } else {
            handle =
                    EtNative.loadModule(
                            modelFile.toString(),
                            workspaceSharingMode,
                            false,
                            loadMode,
                            methodName,
                            shareMemoryArenas);
        }
        EtMethodMeta meta;
        Set<String> availableMethods;
        try {
            meta = EtNative.methodMeta(handle);
            String[] names = EtNative.methodNames(handle);
            availableMethods =
                    names == null
                            ? Collections.emptySet()
                            : new LinkedHashSet<>(Arrays.asList(names));
        } catch (RuntimeException e) {
            EtNative.destroy(handle); // don't leak the native module if metadata query fails
            throw e;
        }
        final long loadNanos = System.nanoTime() - loadStartNanos;
        EtSymbolBlock etBlock =
                new EtSymbolBlock(handle, (EtNDManager) manager, meta, methodName, availableMethods);
        EtModelCounters counters =
                new EtModelCounters(
                        getName(),
                        EtWorkspaceSharing.name(workspaceSharingMode),
                        meta.plannedArenaBytes,
                        loadNanos,
                        profiling);
        etBlock.attachCounters(counters);
        block = etBlock;
        // The registry holds the block weakly and these counters strongly, so a caller who drops
        // the model without closing it is purged rather than pinned, and its forwards survive.
        EtEngineStats.register(handle, etBlock, counters);
        // After registration so the first JMX read already sees this model. One-shot: later loads
        // return immediately.
        EtEngineStats.registerMBeanOnce();
        for (int i = 0; i < meta.numInputs; i++) {
            logger.info("model {} input {} memoryPlanned={}", getName(), i, meta.inputMemoryPlanned[i]);
        }
        wasLoaded = true;
    }

    @Override
    public void close() {
        if (block instanceof EtSymbolBlock) {
            ((EtSymbolBlock) block).close();
        }
        super.close();
    }

    /**
     * Returns an unmodifiable set of all method names declared in the loaded {@code .pte} program,
     * in sorted order, or an empty set if the model has not been loaded.
     *
     * @return sorted, unmodifiable set of declared method names
     */
    public Set<String> methodNames() {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        if (etBlock == null) {
            return Collections.emptySet();
        }
        return etBlock.methodNames();
    }

    /**
     * Returns the default method name loaded into this model's DJL {@code Block} (executed by
     * {@code Predictor.predict()} / {@code Block.forward()}), or {@code null} if not yet loaded.
     * Defaults to {@code "forward"} unless overridden via {@link EtEngine#METHOD_NAME_OPTION}.
     *
     * @return the default method name, or {@code null} before {@link #load}
     */
    public String defaultMethodName() {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        return etBlock == null ? null : etBlock.defaultMethodName();
    }

    /**
     * Eagerly loads and validates a named method from this model's {@code .pte} program.
     * Idempotent if the method is already loaded.
     *
     * <p>Use this at startup to pay delegate initialization cost up front and fail fast on missing
     * methods before serving traffic. Secondary methods share weights with the default method and
     * (when loaded with {@link EtEngine#SHARE_MEMORY_ARENAS_OPTION} {@code =true}) share planned
     * activation/mutable arenas.
     *
     * @param methodName name of a method declared in this {@code .pte}
     * @throws IllegalArgumentException if {@code methodName} is null, blank, or not present in the
     *     {@code .pte}
     * @throws IllegalStateException if the model has not been loaded or has been closed
     */
    public void loadMethod(String methodName) {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        if (etBlock == null) {
            throw new IllegalStateException("loadMethod() called before model was loaded");
        }
        etBlock.loadMethod(methodName);
    }

    /**
     * Executes a named method on this model, lazily loading it on first invocation if it was not
     * already loaded via {@link #loadMethod(String)}.
     *
     * <p><b>Threading:</b> follows the same single-threaded contract as {@code Predictor.predict()}
     * / {@code Block.forward()}. Do not execute two methods on the same {@code EtModel}
     * concurrently, and do not close the model while a call is in flight.
     *
     * @param methodName name of a method declared in this {@code .pte}
     * @param inputs positional input tensors for the method
     * @return output tensors produced by the method
     * @throws IllegalArgumentException if {@code methodName} is null, blank, or unknown, or if
     *     input count or dtypes do not match the method's metadata
     * @throws IllegalStateException if the model has not been loaded or has been closed
     */
    public NDList forward(String methodName, NDList inputs) {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        if (etBlock == null) {
            throw new IllegalStateException("forward() called before model was loaded");
        }
        return etBlock.forward(methodName, inputs);
    }

    /**
     * Finalized ETDump covering every forward since the last call, for offline analysis with
     * ExecuTorch's Inspector.
     *
     * <p>Empty when this model was not loaded with {@link EtEngine#PROFILING_OPTION}, or when no
     * forward has run since the last call. The dump grows across every forward until pulled, so a
     * long-running profiled model should be drained periodically.
     *
     * <p><b>Threading:</b> pull only from the thread that owns the model, or with no forward in
     * flight. A pull concurrent with a forward races on the native runtime's
     * {@code dumpFinalized}/{@code everForwarded}/{@code lastDump} state and on {@code ETDumpGen},
     * which upstream does not document as thread-safe; the lock {@link EtSymbolBlock#etDump()}
     * takes serializes a pull against {@code close()} only, and {@code forwardInternal} is
     * deliberately lock-free. The repo's one-model-per-thread {@code forward()} rule already
     * implies this; the dump API makes it explicit.
     *
     * @return the ETDump bytes, never null
     */
    public byte[] etDump() {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        if (etBlock == null || etBlock.isClosed()) {
            return new byte[0];
        }
        return etBlock.etDump();
    }

    /**
     * Pulls the finalized ETDump via {@link #etDump()} and parses it in-process into a structured
     * {@link EtDumpReport} using this platform's PAL tick-to-nanosecond ratio.
     *
     * <p>Shares the exact drain and threading semantics of {@link #etDump()}: pulling drains the
     * ETDump buffer, and callers may still access the raw ETDump bytes via {@link
     * EtDumpReport#rawBytes()} for offline Python {@code Inspector} + ETRecord analysis.
     *
     * @return immutable parsed report, or {@link EtDumpReport#empty()} when unprofiled or no
     *     forward has run
     */
    public EtDumpReport profileReport() {
        byte[] dump = etDump();
        if (dump.length == 0) {
            return EtDumpReport.empty();
        }
        long[] ratio = EtNative.ticksToNsRatio();
        long num = (ratio != null && ratio.length == 2 && ratio[0] > 0) ? ratio[0] : 1L;
        long den = (ratio != null && ratio.length == 2 && ratio[1] > 0) ? ratio[1] : 1L;
        return EtDumpParser.parse(dump, num, den);
    }

    /**
     * Returns the debug tensor bytes captured in-memory when loaded with {@link
     * EtEngine#PROFILING_DEBUG_BUFFER_BYTES_OPTION} (or {@link
     * EtProfilingConfig.Builder#memoryDebugBuffer(long)}).
     *
     * <p>Empty when no in-memory debug buffer was configured, when using a file data sink, or once
     * the model is closed.
     *
     * @return captured debug buffer bytes, never null
     */
    public byte[] etDumpDebugBuffer() {
        EtSymbolBlock etBlock = (EtSymbolBlock) block;
        if (etBlock == null || etBlock.isClosed()) {
            return new byte[0];
        }
        return etBlock.etDumpDebugBuffer();
    }

    /**
     * Searches {@code modelDir} for a .pte file matching any of the given prefixes.
     * Mirrors the private findModelFile logic in OrtModel, adapted for .pte.
     */
    private Path findPteFile(String... prefixes) {
        if (Files.isRegularFile(modelDir)) {
            Path file = modelDir;
            modelDir = modelDir.getParent();
            String fileName = file.toFile().getName();
            if (fileName.endsWith(PTE_SUFFIX)) {
                modelName = fileName.substring(0, fileName.length() - 4);
            } else {
                modelName = fileName;
            }
            return file;
        }
        for (String prefix : prefixes) {
            Path candidate = modelDir.resolve(prefix);
            if (Files.isRegularFile(candidate)) {
                return candidate;
            }
            if (!prefix.endsWith(PTE_SUFFIX)) {
                candidate = modelDir.resolve(prefix + PTE_SUFFIX);
                if (Files.isRegularFile(candidate)) {
                    return candidate;
                }
            }
        }
        return null;
    }
}
