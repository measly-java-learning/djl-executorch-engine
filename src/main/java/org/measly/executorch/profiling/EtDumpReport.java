package org.measly.executorch.profiling;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Immutable parsed view of an ExecuTorch ETDump, supporting in-process operator timing summaries,
 * console table formatting, Chrome Trace / Perfetto JSON export, and raw-byte preservation for
 * offline Python {@code Inspector} + ETRecord graph-op correlation.
 */
public final class EtDumpReport {

    private static final EtDumpReport EMPTY =
            new EtDumpReport(EtDumpParser.SUPPORTED_VERSION, Collections.emptyList(), new byte[0]);

    private final int version;
    private final List<EtEventBlock> eventBlocks;
    private final byte[] rawBytes;

    EtDumpReport(int version, List<EtEventBlock> eventBlocks, byte[] rawBytes) {
        this.version = version;
        this.eventBlocks = Collections.unmodifiableList(new ArrayList<>(eventBlocks));
        this.rawBytes =
                rawBytes == null || rawBytes.length == 0
                        ? new byte[0]
                        : Arrays.copyOf(rawBytes, rawBytes.length);
    }

    /** @return an empty report (returned for unprofiled models or before the first forward) */
    public static EtDumpReport empty() {
        return EMPTY;
    }

    public int getVersion() {
        return version;
    }

    public List<EtEventBlock> getEventBlocks() {
        return eventBlocks;
    }

    public boolean isEmpty() {
        return eventBlocks.isEmpty();
    }

    /** @return defensive copy of the original ETDump bytes (empty when {@link #empty()}) */
    public byte[] rawBytes() {
        return rawBytes.length == 0 ? new byte[0] : Arrays.copyOf(rawBytes, rawBytes.length);
    }

    /**
     * Aggregates all {@link EtProfileEvent}s across every block in this report by operator/delegate
     * display name, sorted by total duration descending.
     */
    public List<EtOpSummary> summarizeByOperator() {
        Map<String, List<Long>> durationsByKey = new LinkedHashMap<>();
        Map<String, Boolean> delegateByKey = new LinkedHashMap<>();
        long grandTotalNanos = 0L;

        for (EtEventBlock block : eventBlocks) {
            for (EtProfileEvent ev : block.getProfileEvents()) {
                String key = ev.getDisplayName();
                durationsByKey.computeIfAbsent(key, k -> new ArrayList<>()).add(ev.getDurationNanos());
                delegateByKey.merge(key, ev.isDelegate(), (a, b) -> a || b);
                grandTotalNanos += ev.getDurationNanos();
            }
        }

        List<EtOpSummary> summaries = new ArrayList<>(durationsByKey.size());
        for (Map.Entry<String, List<Long>> e : durationsByKey.entrySet()) {
            String name = e.getKey();
            List<Long> samples = e.getValue();
            samples.sort(Long::compareTo);
            int n = samples.size();
            long total = 0L;
            for (long d : samples) {
                total += d;
            }
            long min = samples.get(0);
            long max = samples.get(n - 1);
            double mean = (double) total / (double) n;
            long p50 = percentile(samples, 0.50);
            long p95 = percentile(samples, 0.95);
            double pct = grandTotalNanos > 0L ? (100.0 * total) / (double) grandTotalNanos : 0.0;
            summaries.add(
                    new EtOpSummary(
                            name,
                            delegateByKey.getOrDefault(name, false),
                            n,
                            total,
                            min,
                            max,
                            mean,
                            p50,
                            p95,
                            pct));
        }

        summaries.sort(
                Comparator.comparingLong(EtOpSummary::getTotalNanos)
                        .reversed()
                        .thenComparing(EtOpSummary::getName));
        return Collections.unmodifiableList(summaries);
    }

    /** Formats a human-readable ASCII summary table sorted by total operator duration descending. */
    public String formatTable() {
        if (eventBlocks.isEmpty()) {
            return "(empty ETDump report)";
        }
        List<EtOpSummary> rows = summarizeByOperator();
        int nameWidth = Math.max(8, rows.stream().mapToInt(r -> r.getName().length()).max().orElse(8));
        nameWidth = Math.min(nameWidth, 64);

        StringBuilder sb = new StringBuilder();
        sb.append(
                String.format(
                        Locale.ROOT,
                        "ETDump v%d | %d event block(s) | %d bytes%n",
                        version,
                        eventBlocks.size(),
                        rawBytes.length));
        String headerFmt =
                "%-" + nameWidth + "s  %-8s  %6s  %10s  %10s  %10s  %10s  %6s%n";
        String rowFmt =
                "%-" + nameWidth + "s  %-8s  %6d  %10.3f  %10.1f  %10.1f  %10.1f  %5.1f%%%n";
        sb.append(
                String.format(
                        Locale.ROOT,
                        headerFmt,
                        "Operator",
                        "Kind",
                        "Calls",
                        "Total(ms)",
                        "Mean(us)",
                        "P95(us)",
                        "Max(us)",
                        "Share"));
        for (int i = 0; i < nameWidth + 74; i++) {
            sb.append('-');
        }
        sb.append(System.lineSeparator());
        for (EtOpSummary s : rows) {
            String name = s.getName();
            if (name.length() > nameWidth) {
                name = name.substring(0, nameWidth - 3) + "...";
            }
            sb.append(
                    String.format(
                            Locale.ROOT,
                            rowFmt,
                            name,
                            s.isDelegate() ? "delegate" : "op",
                            s.getCallCount(),
                            s.getTotalNanos() / 1_000_000.0,
                            s.getMeanNanos() / 1_000.0,
                            s.getP95Nanos() / 1_000.0,
                            s.getMaxNanos() / 1_000.0,
                            s.getPercentOfTotal()));
        }
        long totalAllocEvents = 0L;
        long totalAllocBytes = 0L;
        long totalDebugEvents = 0L;
        for (EtEventBlock b : eventBlocks) {
            totalAllocEvents += b.getAllocationEvents().size();
            for (EtAllocationEvent a : b.getAllocationEvents()) {
                totalAllocBytes += a.getAllocationSizeBytes();
            }
            totalDebugEvents += b.getDebugEvents().size();
        }
        if (totalAllocEvents > 0 || totalDebugEvents > 0) {
            sb.append(
                    String.format(
                            Locale.ROOT,
                            "Allocations: %d event(s) (%d bytes) | Debug events: %d%n",
                            totalAllocEvents,
                            totalAllocBytes,
                            totalDebugEvents));
        }
        return sb.toString();
    }

    /**
     * Exports all profile events as a Chrome Trace Event JSON document loadable directly in
     * {@code https://ui.perfetto.dev/} or {@code chrome://tracing}.
     *
     * <p>Timestamps are normalized relative to the earliest event timestamp in the report and
     * emitted in microseconds ({@code ts}, {@code dur}).
     */
    public String toChromeTraceJson() {
        long minStartTicks = Long.MAX_VALUE;
        boolean hasAny = false;
        for (EtEventBlock b : eventBlocks) {
            for (EtProfileEvent ev : b.getProfileEvents()) {
                if (!hasAny || Long.compareUnsigned(ev.getStartTicks(), minStartTicks) < 0) {
                    minStartTicks = ev.getStartTicks();
                    hasAny = true;
                }
            }
        }

        // Derive an approximate ticks-per-nanosecond scale from events with positive duration/ticks,
        // falling back to 1.0 when durations are sub-tick.
        double nsPerTick = 1.0;
        for (EtEventBlock b : eventBlocks) {
            for (EtProfileEvent ev : b.getProfileEvents()) {
                long dt =
                        Long.compareUnsigned(ev.getEndTicks(), ev.getStartTicks()) > 0
                                ? (ev.getEndTicks() - ev.getStartTicks())
                                : 0L;
                if (dt > 0 && ev.getDurationNanos() > 0) {
                    nsPerTick = (double) ev.getDurationNanos() / (double) dt;
                    break;
                }
            }
        }

        StringBuilder sb = new StringBuilder();
        sb.append("{\"displayTimeUnit\":\"ms\",\"traceEvents\":[");
        boolean first = true;
        for (int blockIdx = 0; blockIdx < eventBlocks.size(); blockIdx++) {
            EtEventBlock block = eventBlocks.get(blockIdx);
            for (EtProfileEvent ev : block.getProfileEvents()) {
                if (!first) {
                    sb.append(',');
                }
                first = false;
                long relTicks =
                        hasAny && Long.compareUnsigned(ev.getStartTicks(), minStartTicks) >= 0
                                ? (ev.getStartTicks() - minStartTicks)
                                : 0L;
                double tsMicros = (relTicks * nsPerTick) / 1_000.0;
                double durMicros = ev.getDurationNanos() / 1_000.0;
                sb.append("{\"name\":");
                appendJsonString(sb, ev.getDisplayName());
                sb.append(",\"cat\":");
                appendJsonString(sb, ev.isDelegate() ? "delegate" : "op");
                sb.append(",\"ph\":\"X\",\"pid\":1,\"tid\":");
                sb.append(blockIdx + 1);
                sb.append(",\"ts\":");
                sb.append(String.format(Locale.ROOT, "%.3f", tsMicros));
                sb.append(",\"dur\":");
                sb.append(String.format(Locale.ROOT, "%.3f", durMicros));
                sb.append(",\"args\":{\"block\":");
                appendJsonString(sb, block.getName());
                sb.append(",\"chainIndex\":");
                sb.append(ev.getChainIndex());
                sb.append(",\"instructionId\":");
                sb.append(ev.getInstructionId());
                if (ev.isDelegate()) {
                    sb.append(",\"delegateDebugIdInt\":");
                    sb.append(ev.getDelegateDebugIdInt());
                    if (!ev.getDelegateDebugIdStr().isEmpty()) {
                        sb.append(",\"delegateDebugIdStr\":");
                        appendJsonString(sb, ev.getDelegateDebugIdStr());
                    }
                }
                sb.append("}}");
            }
        }
        sb.append("]}");
        return sb.toString();
    }

    private static long percentile(List<Long> sorted, double p) {
        int idx = (int) Math.ceil(p * sorted.size()) - 1;
        if (idx < 0) {
            idx = 0;
        }
        if (idx >= sorted.size()) {
            idx = sorted.size() - 1;
        }
        return sorted.get(idx);
    }

    private static void appendJsonString(StringBuilder sb, String s) {
        sb.append('"');
        if (s != null) {
            for (int i = 0; i < s.length(); i++) {
                char c = s.charAt(i);
                switch (c) {
                    case '"':
                        sb.append("\\\"");
                        break;
                    case '\\':
                        sb.append("\\\\");
                        break;
                    case '\b':
                        sb.append("\\b");
                        break;
                    case '\f':
                        sb.append("\\f");
                        break;
                    case '\n':
                        sb.append("\\n");
                        break;
                    case '\r':
                        sb.append("\\r");
                        break;
                    case '\t':
                        sb.append("\\t");
                        break;
                    default:
                        if (c < 0x20) {
                            sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
                        } else {
                            sb.append(c);
                        }
                        break;
                }
            }
        }
        sb.append('"');
    }
}
