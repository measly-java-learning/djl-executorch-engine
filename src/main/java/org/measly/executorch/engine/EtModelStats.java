package org.measly.executorch.engine;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * An immutable point-in-time view of one loaded model's counters and native footprint.
 *
 * <p>Getters follow JavaBean naming because this type is exposed through an MXBean, which converts
 * it to {@code CompositeData} automatically. Do not add setters.
 *
 * <p><b>Byte fields use {@code -1} for "unavailable" and {@code 0} for "genuinely zero".</b> The
 * distinction matters: {@link #getStagingBytes()} is legitimately {@code 0} for a memory-planned
 * model, which is every model exported with ExecuTorch's defaults.
 *
 * <p><b>The three forward counters are sampled individually, not as an atomic triple.</b> A
 * snapshot taken while that model is running can therefore pair a count of N with a total that
 * still reflects N-1 forwards, so {@code forwardTotalNanos / forwardCount} is a slightly noisy
 * mean at high call rates. This is deliberate: making the read atomic would mean locking the
 * forward path, and the skew is at most one in-flight call. The counters are individually
 * monotonic, and {@code forwardMaxNanos <= forwardTotalNanos} always holds.
 */
public final class EtModelStats {

    private final String name;
    private final String workspaceSharingMode;
    private final boolean profiling;
    private final long plannedArenaBytes;
    private final long stagingBytes;
    private final long loadNanos;
    private final long forwardCount;
    private final long forwardTotalNanos;
    private final long forwardMaxNanos;
    private final long profileEventBlocks;
    private final long profileDebugBufferUsedBytes;
    private final List<EtOpTimingStats> operatorTimings;

    EtModelStats(
            String name,
            String workspaceSharingMode,
            boolean profiling,
            long plannedArenaBytes,
            long stagingBytes,
            long loadNanos,
            long forwardCount,
            long forwardTotalNanos,
            long forwardMaxNanos,
            long profileEventBlocks,
            long profileDebugBufferUsedBytes,
            List<EtOpTimingStats> operatorTimings) {
        this.name = name;
        this.workspaceSharingMode = workspaceSharingMode;
        this.profiling = profiling;
        this.plannedArenaBytes = plannedArenaBytes;
        this.stagingBytes = stagingBytes;
        this.loadNanos = loadNanos;
        this.forwardCount = forwardCount;
        this.forwardTotalNanos = forwardTotalNanos;
        this.forwardMaxNanos = forwardMaxNanos;
        this.profileEventBlocks = profileEventBlocks;
        this.profileDebugBufferUsedBytes = profileDebugBufferUsedBytes;
        this.operatorTimings =
                operatorTimings == null || operatorTimings.isEmpty()
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(operatorTimings));
    }

    /** @return the DJL model name */
    public String getName() {
        return name;
    }

    /** @return the effective XNNPACK workspace sharing mode, or {@code unspecified} */
    public String getWorkspaceSharingMode() {
        return workspaceSharingMode;
    }

    /**
     * Whether this model was loaded with an ExecuTorch event tracer attached.
     *
     * <p>A profiled model accumulates an ETDump across every forward until the owner pulls it, so a
     * {@code true} here on a long-lived production model is worth investigating.
     *
     * @return true when profiling is enabled for this model
     */
    public boolean isProfiling() {
        return profiling;
    }

    /**
     * @return ExecuTorch's planned activation arena in bytes. Excludes the XNNPACK delegate
     *     workspace, which cannot be sized from this layer: {@code xnn_workspace_t} is opaque in
     *     the shipped {@code xnnpack.h}. Tracked upstream at
     *     <a href="https://github.com/measly-java-learning/executorch-runtime-dist/issues/17">
     *     executorch-runtime-dist#17</a>.
     */
    public long getPlannedArenaBytes() {
        return plannedArenaBytes;
    }

    /**
     * @return bytes held by the engine's input staging slots; {@code 0} when every input is
     *     memory-planned (the export default), {@code -1} if the model is closed
     */
    public long getStagingBytes() {
        return stagingBytes;
    }

    /** @return wall time spent loading this model, including delegate initialisation */
    public long getLoadNanos() {
        return loadNanos;
    }

    /** @return completed forward calls */
    public long getForwardCount() {
        return forwardCount;
    }

    /** @return summed wall time of all forward calls; divide by count for the mean */
    public long getForwardTotalNanos() {
        return forwardTotalNanos;
    }

    /** @return the slowest single forward observed */
    public long getForwardMaxNanos() {
        return forwardMaxNanos;
    }

    /**
     * Number of ETDump event blocks currently buffered in memory without draining the dump.
     *
     * <p>Returns {@code 0} when profiling is disabled, or {@code -1} when the model is closed or
     * unreadable. A continuously growing figure on a long-lived profiled model indicates the owner
     * is not draining via {@link EtModel#etDump()} / {@link EtModel#profileReport()}.
     *
     * @return currently buffered event block count, or {@code -1} if unavailable
     */
    public long getProfileEventBlocks() {
        return profileEventBlocks;
    }

    /**
     * Bytes currently written to the attached ETDump debug data sink (memory buffer or file), or
     * {@code -1} when no debug data sink is configured or the model is closed.
     *
     * @return debug sink bytes used, or {@code -1} if unavailable
     */
    public long getProfileDebugBufferUsedBytes() {
        return profileDebugBufferUsedBytes;
    }

    /**
     * Live, non-destructive cumulative per-operator (and per-delegate) timing summaries recorded
     * since load, sorted by total time descending. Empty when profiling is disabled or unavailable.
     *
     * <p>Reading this list never drains or mutates the model's ETDump buffer.
     *
     * @return unmodifiable list of per-operator timing summaries
     */
    public List<EtOpTimingStats> getOperatorTimings() {
        return operatorTimings;
    }
}
