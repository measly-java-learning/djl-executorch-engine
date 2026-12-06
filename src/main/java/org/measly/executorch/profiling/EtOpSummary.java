package org.measly.executorch.profiling;

/** Aggregated timing summary for one operator or delegate event name across an {@link EtDumpReport}. */
public final class EtOpSummary {

    private final String name;
    private final boolean delegate;
    private final long callCount;
    private final long totalNanos;
    private final long minNanos;
    private final long maxNanos;
    private final double meanNanos;
    private final long p50Nanos;
    private final long p95Nanos;
    private final double percentOfTotal;

    public EtOpSummary(
            String name,
            boolean delegate,
            long callCount,
            long totalNanos,
            long minNanos,
            long maxNanos,
            double meanNanos,
            long p50Nanos,
            long p95Nanos,
            double percentOfTotal) {
        this.name = name;
        this.delegate = delegate;
        this.callCount = callCount;
        this.totalNanos = totalNanos;
        this.minNanos = minNanos;
        this.maxNanos = maxNanos;
        this.meanNanos = meanNanos;
        this.p50Nanos = p50Nanos;
        this.p95Nanos = p95Nanos;
        this.percentOfTotal = percentOfTotal;
    }

    public String getName() {
        return name;
    }

    public boolean isDelegate() {
        return delegate;
    }

    public long getCallCount() {
        return callCount;
    }

    public long getTotalNanos() {
        return totalNanos;
    }

    public long getMinNanos() {
        return minNanos;
    }

    public long getMaxNanos() {
        return maxNanos;
    }

    public double getMeanNanos() {
        return meanNanos;
    }

    public long getP50Nanos() {
        return p50Nanos;
    }

    public long getP95Nanos() {
        return p95Nanos;
    }

    /** @return share of summed event duration across the report, in {@code [0.0, 100.0]} */
    public double getPercentOfTotal() {
        return percentOfTotal;
    }
}
