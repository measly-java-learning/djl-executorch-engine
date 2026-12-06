package org.measly.executorch.profiling;

import java.util.Arrays;

/**
 * A single timed operator or delegate execution event recorded in an ETDump {@link EtEventBlock}.
 */
public final class EtProfileEvent {

    private final String name;
    private final int chainIndex;
    private final int instructionId;
    private final int delegateDebugIdInt;
    private final String delegateDebugIdStr;
    private final byte[] delegateMetadata;
    private final long startTicks;
    private final long endTicks;
    private final long durationNanos;

    public EtProfileEvent(
            String name,
            int chainIndex,
            int instructionId,
            int delegateDebugIdInt,
            String delegateDebugIdStr,
            byte[] delegateMetadata,
            long startTicks,
            long endTicks,
            long durationNanos) {
        this.name = name == null ? "" : name;
        this.chainIndex = chainIndex;
        this.instructionId = instructionId;
        this.delegateDebugIdInt = delegateDebugIdInt;
        this.delegateDebugIdStr = delegateDebugIdStr == null ? "" : delegateDebugIdStr;
        this.delegateMetadata =
                delegateMetadata == null || delegateMetadata.length == 0
                        ? new byte[0]
                        : Arrays.copyOf(delegateMetadata, delegateMetadata.length);
        this.startTicks = startTicks;
        this.endTicks = endTicks;
        this.durationNanos = durationNanos;
    }

    /** @return operator name, or empty string for delegate events identified solely by delegate ID */
    public String getName() {
        return name;
    }

    /**
     * @return best display name for reporting: {@link #getName()} when present, else {@link
     *     #getDelegateDebugIdStr()}, else {@code delegate#<id>}, else {@code <unnamed>}
     */
    public String getDisplayName() {
        if (!name.isEmpty()) {
            return name;
        }
        if (!delegateDebugIdStr.isEmpty()) {
            return delegateDebugIdStr;
        }
        if (delegateDebugIdInt >= 0) {
            return "delegate#" + delegateDebugIdInt;
        }
        return "<unnamed>";
    }

    public int getChainIndex() {
        return chainIndex;
    }

    public int getInstructionId() {
        return instructionId;
    }

    /** @return delegate integer debug ID, or {@code -1} when not set */
    public int getDelegateDebugIdInt() {
        return delegateDebugIdInt;
    }

    /** @return delegate string debug ID, or empty string when not set */
    public String getDelegateDebugIdStr() {
        return delegateDebugIdStr;
    }

    /** @return true if this event was logged by a backend delegate */
    public boolean isDelegate() {
        return delegateDebugIdInt >= 0 || !delegateDebugIdStr.isEmpty();
    }

    /** @return defensive copy of optional delegate metadata bytes (empty if absent) */
    public byte[] getDelegateMetadata() {
        return delegateMetadata.length == 0
                ? new byte[0]
                : Arrays.copyOf(delegateMetadata, delegateMetadata.length);
    }

    /** @return raw platform start timestamp in PAL ticks */
    public long getStartTicks() {
        return startTicks;
    }

    /** @return raw platform end timestamp in PAL ticks */
    public long getEndTicks() {
        return endTicks;
    }

    /** @return elapsed duration converted to nanoseconds */
    public long getDurationNanos() {
        return durationNanos;
    }
}
