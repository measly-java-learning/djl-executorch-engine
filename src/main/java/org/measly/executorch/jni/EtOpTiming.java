package org.measly.executorch.jni;

/**
 * Internal JNI transfer object for one cumulative per-operator (or per-delegate) timing entry
 * captured non-destructively while profiling is active.
 *
 * <p><b>Internal.</b> {@code public} only because JNI linkage requires it. Consumers should read
 * {@link org.measly.executorch.engine.EtOpTimingStats} from {@link
 * org.measly.executorch.engine.EtModelStats#getOperatorTimings()} or parse full dumps via {@link
 * org.measly.executorch.profiling.EtDumpReport}.
 */
public final class EtOpTiming {

    public final String name;
    public final boolean delegate;
    public final long callCount;
    public final long totalNanos;
    public final long maxNanos;

    public EtOpTiming(
            String name, boolean delegate, long callCount, long totalNanos, long maxNanos) {
        this.name = name;
        this.delegate = delegate;
        this.callCount = callCount;
        this.totalNanos = totalNanos;
        this.maxNanos = maxNanos;
    }
}
