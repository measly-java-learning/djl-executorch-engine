package org.measly.executorch.profiling;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * One {@code RunData} event block from an ETDump (for example, one {@code "Execute"} block per
 * {@code forward()} invocation, or a {@code "MethodLoad"} block).
 */
public final class EtEventBlock {

    private final String name;
    private final int bundledInputIndex;
    private final List<String> allocators;
    private final List<EtProfileEvent> profileEvents;
    private final List<EtAllocationEvent> allocationEvents;
    private final List<EtDebugEvent> debugEvents;

    public EtEventBlock(
            String name,
            int bundledInputIndex,
            List<String> allocators,
            List<EtProfileEvent> profileEvents,
            List<EtAllocationEvent> allocationEvents,
            List<EtDebugEvent> debugEvents) {
        this.name = name == null ? "" : name;
        this.bundledInputIndex = bundledInputIndex;
        this.allocators =
                allocators == null
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(allocators));
        this.profileEvents =
                profileEvents == null
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(profileEvents));
        this.allocationEvents =
                allocationEvents == null
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(allocationEvents));
        this.debugEvents =
                debugEvents == null
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(debugEvents));
    }

    public String getName() {
        return name;
    }

    public int getBundledInputIndex() {
        return bundledInputIndex;
    }

    public List<String> getAllocators() {
        return allocators;
    }

    public List<EtProfileEvent> getProfileEvents() {
        return profileEvents;
    }

    public List<EtAllocationEvent> getAllocationEvents() {
        return allocationEvents;
    }

    public List<EtDebugEvent> getDebugEvents() {
        return debugEvents;
    }
}
