package org.measly.executorch.engine;

/**
 * Immutable cumulative timing summary for one operator or backend delegate on a profiled model,
 * exposed non-destructively via {@link EtModelStats#getOperatorTimings()} and the JMX MXBean.
 *
 * <p>Getters follow JavaBean naming so JMX MXBean introspection converts this type to {@code
 * CompositeData} automatically. Do not add setters.
 */
public final class EtOpTimingStats {

    private final String name;
    private final boolean delegate;
    private final long callCount;
    private final long totalNanos;
    private final long maxNanos;

    EtOpTimingStats(
            String name, boolean delegate, long callCount, long totalNanos, long maxNanos) {
        this.name = name == null ? "" : name;
        this.delegate = delegate;
        this.callCount = callCount;
        this.totalNanos = totalNanos;
        this.maxNanos = maxNanos;
    }

    /** @return operator or delegate event name */
    public String getName() {
        return name;
    }

    /** @return true if this timing entry originated from a backend delegate */
    public boolean isDelegate() {
        return delegate;
    }

    /** @return cumulative invocations recorded since model load */
    public long getCallCount() {
        return callCount;
    }

    /** @return cumulative execution time in nanoseconds since model load */
    public long getTotalNanos() {
        return totalNanos;
    }

    /** @return slowest single invocation observed in nanoseconds */
    public long getMaxNanos() {
        return maxNanos;
    }
}
