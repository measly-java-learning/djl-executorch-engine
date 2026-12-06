package org.measly.executorch.engine;

import java.nio.ByteBuffer;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.DataType;
import ai.djl.ndarray.types.Shape;
import ai.djl.nn.AbstractSymbolBlock;
import ai.djl.nn.ParameterList;
import ai.djl.training.ParameterStore;
import ai.djl.util.PairList;
import org.measly.executorch.jni.EtMethodMeta;
import org.measly.executorch.jni.EtNative;
import org.measly.executorch.jni.EtOpTiming;
import org.measly.executorch.jni.EtTensor;

/**
 * Runs ExecuTorch forward() by marshalling NDList &lt;-&gt; EtTensor[].
 *
 * <p>Not safe for concurrent {@code forward()} calls on the same model: the underlying
 * ExecuTorch {@code Module} may not support concurrent execution. Use one {@code Model} /
 * {@code Predictor} per thread, and do not close the model while a forward call is in flight.
 *
 * <p>A {@code forward()} that <i>starts</i> after {@link #close()} throws
 * {@link IllegalStateException}. A {@code close()} that lands <i>during</i> a forward is still
 * undefined — that is the contract above, not something this class enforces.
 *
 * <p><b>Threading, and why more threads is usually wrong <i>under the default sharing mode</i>.</b>
 * The rule above is about <i>safety</i>, not throughput. XNNPACK-delegated models already
 * parallelize inside a single {@code forward()} on ExecuTorch's shared intra-op pool, and under the
 * shipped {@code global} workspace sharing mode concurrent delegate calls serialize on one
 * process-global workspace mutex — so N {@code Predictor}s on N threads is typically slower than
 * one, not N× faster. Tune {@code ai.djl.executorch.num_threads} before adding caller threads.
 * Measured on a 4-core/8-thread host with MobileNetV2: 1 thread 462 forwards/s, 4 threads 305, 8
 * threads 147 (peak RSS 33 MB → 224 MB). Ratios on larger hosts are unmeasured.
 *
 * <p><b>These figures are conditional on that mutex.</b> Loading a model with
 * {@code Criteria.optOption("workspaceSharingMode", "disabled")} gives it a private workspace, and
 * caller threads then scale: measured achieved parallelism at one intra-op thread was 1.12× / 1.12×
 * / 1.12× / 1.17× at 1/2/4/8 caller threads under {@code global}, versus 1.12× / 2.23× / 4.35× /
 * 7.13× under {@code disabled}. The cost is activation-arena memory per delegate instance. Prefer
 * intra-op tuning first; reach for {@code disabled} when several models with differing call rates
 * share a JVM and memory is not the binding constraint.
 */
public class EtSymbolBlock extends AbstractSymbolBlock implements AutoCloseable {

    private volatile long handle;
    private EtNDManager manager;
    private final EtMethodMeta meta;
    private final String defaultMethodName;
    private final Set<String> availableMethodNames;
    private final ConcurrentHashMap<String, MethodSlot> loadedMethods = new ConcurrentHashMap<>();
    // Serializes the stats/method-load cold path against close(): toStats() reads the native
    // handle and queries staging bytes, loadMethodSlot() loads a secondary method, close()
    // destroys the handle, and a destroy between the read and the JNI call would be a
    // use-after-free. The lock is taken only by close(), toStats(), etDump(), and first-time
    // secondary method loads — never by forwardInternal, so the hot path stays lock-free.
    private final Object statsLock = new Object();
    // Attached by EtModel.load right after construction. Null only in the narrow window before
    // that, and in tests that build a block directly.
    private volatile EtModelCounters counters;

    private static final class MethodSlot {
        final int id;
        final EtMethodMeta meta;

        MethodSlot(int id, EtMethodMeta meta) {
            this.id = id;
            this.meta = meta;
        }
    }

    EtSymbolBlock(
            long handle,
            EtNDManager manager,
            EtMethodMeta meta,
            String defaultMethodName,
            Set<String> availableMethodNames) {
        this.handle = handle;
        this.manager = manager;
        this.meta = java.util.Objects.requireNonNull(meta, "meta");
        this.defaultMethodName =
                java.util.Objects.requireNonNull(defaultMethodName, "defaultMethodName");
        this.availableMethodNames =
                Collections.unmodifiableSet(
                        new LinkedHashSet<>(
                                java.util.Objects.requireNonNull(
                                        availableMethodNames, "availableMethodNames")));
        this.loadedMethods.put(this.defaultMethodName, new MethodSlot(0, this.meta));
    }

    @Override
    protected NDList forwardInternal(
            ParameterStore parameterStore,
            NDList inputs,
            boolean training,
            PairList<String, Object> params) {
        return forwardSlot(0, meta, inputs);
    }

    /** Executes a named method on this model, lazily loading it on first invocation. */
    NDList forward(String methodName, NDList inputs) {
        if (methodName == null || methodName.trim().isEmpty()) {
            throw new IllegalArgumentException("methodName must not be null or empty");
        }
        if (defaultMethodName.equals(methodName)) {
            return forwardSlot(0, meta, inputs);
        }
        MethodSlot slot = loadedMethods.get(methodName);
        if (slot == null) {
            slot = loadMethodSlot(methodName);
        }
        return forwardSlot(slot.id, slot.meta, inputs);
    }

    /** Eagerly loads and caches a named method (idempotent). */
    void loadMethod(String methodName) {
        if (methodName == null || methodName.trim().isEmpty()) {
            throw new IllegalArgumentException("methodName must not be null or empty");
        }
        loadMethodSlot(methodName);
    }

    String defaultMethodName() {
        return defaultMethodName;
    }

    Set<String> methodNames() {
        return availableMethodNames;
    }

    private MethodSlot loadMethodSlot(String methodName) {
        synchronized (statsLock) {
            final long h = handle;
            if (h == 0) {
                throw new IllegalStateException(
                        "loadMethod() called on a closed ExecuTorch model; the native module has"
                                + " been released.");
            }
            MethodSlot existing = loadedMethods.get(methodName);
            if (existing != null) {
                return existing;
            }
            int id = EtNative.loadMethod(h, methodName);
            EtMethodMeta slotMeta = EtNative.methodMetaForId(h, id);
            MethodSlot created = new MethodSlot(id, slotMeta);
            loadedMethods.put(methodName, created);
            return created;
        }
    }

    private NDList forwardSlot(int methodId, EtMethodMeta slotMeta, NDList inputs) {
        // Read the handle once, before any marshalling: a zero handle means close() already
        // destroyed the native module, and passing it on is a null dereference inside native code,
        // i.e. a JVM crash rather than an exception. The field is volatile, so no lock is needed
        // and the hot path pays one load. This closes the ordered use-after-close only — a close()
        // concurrent with a forward in flight remains the documented caller contract.
        final long h = handle;
        if (h == 0) {
            throw new IllegalStateException(
                    "forward() called on a closed ExecuTorch model; the native module has been"
                            + " released. Use one Model/Predictor per thread and do not close a"
                            + " model that is still in use.");
        }
        final int count = inputs.size();
        if (count != slotMeta.numInputs) {
            throw new IllegalArgumentException(
                    "ExecuTorch model expects " + slotMeta.numInputs + " inputs, got " + count);
        }
        // Struct-of-arrays layout for EtNative.forward: validate dtypes against slotMeta (allowing
        // slotMeta.inputScalarTypes to be passed directly with no per-call int[] allocation),
        // resolve direct buffers without DirectByteBuffer.duplicate() churn, and flatten shapes
        // directly without an intermediate long[][].
        ByteBuffer[] buffers = new ByteBuffer[count];
        int totalDims = 0;
        for (int i = 0; i < count; ++i) {
            EtNDArray et = manager.from(inputs.get(i));
            int st = EtDataTypes.toScalarType(et.getDataType());
            if (st != slotMeta.inputScalarTypes[i]) {
                throw new IllegalArgumentException(
                        "Input " + i + nameSuffix(slotMeta, i) + " dtype " + et.getDataType()
                                + " != model's expected ScalarType "
                                + slotMeta.inputScalarTypes[i]);
            }
            ByteBuffer buf = et.rawDirectBuffer();
            if (!buf.isDirect()) {
                ByteBuffer direct = manager.allocateDirect(buf.remaining());
                direct.put(buf);
                direct.rewind();
                buf = direct;
            }
            buffers[i] = buf;
            totalDims += et.getShape().dimension();
        }
        long[] flatShapes = new long[totalDims];
        int[] shapeOffsets = new int[count + 1];
        int offset = 0;
        for (int i = 0; i < count; ++i) {
            long[] shape = inputs.get(i).getShape().getShape();
            int len = shape.length;
            if (len == 1) {
                flatShapes[offset++] = shape[0];
            } else if (len > 0) {
                System.arraycopy(shape, 0, flatShapes, offset, len);
                offset += len;
            }
            shapeOffsets[i + 1] = offset;
        }
        final long startNanos = System.nanoTime();
        EtTensor[] out =
                (methodId == 0)
                        ? EtNative.forward(
                                h, flatShapes, shapeOffsets, slotMeta.inputScalarTypes, buffers)
                        : EtNative.forwardMethod(
                                h,
                                methodId,
                                flatShapes,
                                shapeOffsets,
                                slotMeta.inputScalarTypes,
                                buffers);
        EtModelCounters c = counters;
        if (c != null) {
            c.recordForward(System.nanoTime() - startNanos);
        }
        NDManager rm = inputs.isEmpty() ? manager : inputs.head().getManager();
        EtNDManager target = (rm instanceof EtNDManager) ? (EtNDManager) rm : manager;
        NDList ret = new NDList(out.length);
        for (EtTensor t : out) {
            DataType dt = EtDataTypes.fromScalarType(t.scalarType);
            ret.add(target.wrap(t.data, new Shape(t.shape), dt));
        }
        return ret;
    }

    /**
     * {@code " (name 'x')"} for input {@code i}'s exported tensor name, or {@code ""} when out of
     * range or nameless. Purely diagnostic -- nothing matches inputs by name -- but it is what
     * makes a positional mismatch (e.g. a source model with keyword-argument {@code forward()}
     * whose export flattening order does not match {@code NDList} order) readable in an error
     * message instead of requiring a native debugging session to notice.
     */
    private static String nameSuffix(EtMethodMeta slotMeta, int i) {
        if (slotMeta.inputNames == null || i >= slotMeta.inputNames.length
                || slotMeta.inputNames[i] == null || slotMeta.inputNames[i].isEmpty()) {
            return "";
        }
        return " (name '" + slotMeta.inputNames[i] + "')";
    }

    @Override
    public void removeLastBlock() {
        throw new UnsupportedOperationException("ExecuTorch does not support removeLastBlock");
    }

    @Override
    public ParameterList getDirectParameters() {
        return new ParameterList();
    }

    @Override
    public void close() {
        // Mutual exclusion with toStats(): a concurrent snapshot poll must never observe the
        // handle between destroy() freeing it and the handle read.
        synchronized (statsLock) {
            if (handle != 0) {
                // Deregister first so no poll can reach a handle this method is about to free.
                // The rollup itself is order-independent — the registry holds the counters object
                // directly, so it no longer has to read them back through this block.
                EtEngineStats.deregister(handle);
                EtNative.destroy(handle);
                handle = 0;
            }
        }
    }

    /** @return true once the native handle has been released by {@link #close()}. */
    boolean isClosed() {
        return handle == 0;
    }

    /**
     * Finalized ETDump for this model, or empty once closed.
     *
     * <p>Runs under {@link #statsLock}, the same monitor {@link #close()} holds while it destroys
     * the native handle: a concurrent {@code close()} cannot free the handle between the non-zero
     * check and {@code EtNative.etDump(...)}, so a pull can never hand a freed pointer to native
     * code. The lock — not the volatile read — is what makes this safe; the volatile read alone
     * gives visibility, not exclusion. Cold path; forward() stays lock-free.
     *
     * @return the ETDump bytes, never null
     */
    byte[] etDump() {
        synchronized (statsLock) {
            final long h = handle;
            return h == 0 ? new byte[0] : EtNative.etDump(h);
        }
    }

    /** Captured in-memory debug buffer bytes, or empty once closed. */
    byte[] etDumpDebugBuffer() {
        synchronized (statsLock) {
            final long h = handle;
            return h == 0 ? new byte[0] : EtNative.etDumpDebugBuffer(h);
        }
    }

    /** Attaches the counters this block updates on each forward. Called once, at load. */
    void attachCounters(EtModelCounters counters) {
        this.counters = counters;
    }

    /**
     * Builds an immutable snapshot of this model's counters and native footprint.
     *
     * <p>Runs under {@link #statsLock}, the same monitor {@link #close()} holds while it destroys
     * the native handle: a concurrent {@code close()} cannot free the handle between the non-zero
     * check and {@code EtNative.stagingBytes(...)}, so a poll can never hand a freed pointer to
     * native code. A closed block reports {@code -1} staging bytes, meaning "unavailable" —
     * distinct from a memory-planned model's genuine {@code 0}.
     *
     * @return the snapshot, or {@code null} if no counters were ever attached
     */
    EtModelStats toStats() {
        EtModelCounters c = counters;
        if (c == null) {
            return null;
        }
        synchronized (statsLock) {
            final long h = handle;
            long staging = -1L;
            long profileEventBlocks = c.profiling() ? -1L : 0L;
            long profileDebugBytes = -1L;
            java.util.List<EtOpTimingStats> opTimings = java.util.Collections.emptyList();
            if (h != 0) {
                try {
                    staging = EtNative.stagingBytes(h);
                } catch (RuntimeException e) {
                    staging = -1L; // a monitoring read must never propagate
                }
                if (c.profiling()) {
                    try {
                        profileEventBlocks = EtNative.profileEventBlocks(h);
                    } catch (RuntimeException e) {
                        profileEventBlocks = -1L;
                    }
                    try {
                        profileDebugBytes = EtNative.profileDebugBufferUsedBytes(h);
                    } catch (RuntimeException e) {
                        profileDebugBytes = -1L;
                    }
                    try {
                        EtOpTiming[] raw = EtNative.profileOpTimings(h);
                        if (raw != null && raw.length > 0) {
                            java.util.List<EtOpTimingStats> list =
                                    new java.util.ArrayList<>(raw.length);
                            for (EtOpTiming t : raw) {
                                if (t != null) {
                                    list.add(
                                            new EtOpTimingStats(
                                                    t.name,
                                                    t.delegate,
                                                    t.callCount,
                                                    t.totalNanos,
                                                    t.maxNanos));
                                }
                            }
                            opTimings = list;
                        }
                    } catch (RuntimeException e) {
                        opTimings = java.util.Collections.emptyList();
                    }
                }
            }
            return new EtModelStats(
                    c.name(),
                    c.workspaceSharingMode(),
                    c.profiling(),
                    c.plannedArenaBytes(),
                    staging,
                    c.loadNanos(),
                    c.forwardCount(),
                    c.forwardTotalNanos(),
                    c.forwardMaxNanos(),
                    profileEventBlocks,
                    profileDebugBytes,
                    opTimings);
        }
    }

    /** @return the metadata captured at load (test seam, mirrors {@link #isClosed()}). */
    EtMethodMeta meta() {
        return meta;
    }
}
