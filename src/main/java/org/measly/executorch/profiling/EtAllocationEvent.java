package org.measly.executorch.profiling;

/** A single memory allocation event recorded in an ETDump {@link EtEventBlock}. */
public final class EtAllocationEvent {

    private final long allocatorId;
    private final String allocatorName;
    private final long allocationSizeBytes;

    public EtAllocationEvent(long allocatorId, String allocatorName, long allocationSizeBytes) {
        this.allocatorId = allocatorId;
        this.allocatorName = allocatorName == null ? "" : allocatorName;
        this.allocationSizeBytes = allocationSizeBytes;
    }

    /** @return 1-based ExecuTorch allocator identifier */
    public long getAllocatorId() {
        return allocatorId;
    }

    /** @return resolved allocator name from the block's allocator table, or empty if unknown */
    public String getAllocatorName() {
        return allocatorName;
    }

    /** @return size of this allocation in bytes */
    public long getAllocationSizeBytes() {
        return allocationSizeBytes;
    }
}
