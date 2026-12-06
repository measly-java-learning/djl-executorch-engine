package org.measly.executorch.profiling;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * A debug output event recorded in an ETDump {@link EtEventBlock} when {@link EtDebugLogLevel} is
 * {@link EtDebugLogLevel#PROGRAM_OUTPUTS} or {@link EtDebugLogLevel#INTERMEDIATE_OUTPUTS}.
 */
public final class EtDebugEvent {

    private final String name;
    private final long chainIndex;
    private final int instructionId;
    private final int delegateDebugIdInt;
    private final String delegateDebugIdStr;
    private final boolean programOutput;
    private final List<EtTensorDebugInfo> tensors;
    private final Long intValue;
    private final Double doubleValue;
    private final Boolean boolValue;

    public EtDebugEvent(
            String name,
            long chainIndex,
            int instructionId,
            int delegateDebugIdInt,
            String delegateDebugIdStr,
            boolean programOutput,
            List<EtTensorDebugInfo> tensors,
            Long intValue,
            Double doubleValue,
            Boolean boolValue) {
        this.name = name == null ? "" : name;
        this.chainIndex = chainIndex;
        this.instructionId = instructionId;
        this.delegateDebugIdInt = delegateDebugIdInt;
        this.delegateDebugIdStr = delegateDebugIdStr == null ? "" : delegateDebugIdStr;
        this.programOutput = programOutput;
        this.tensors =
                tensors == null
                        ? Collections.emptyList()
                        : Collections.unmodifiableList(new ArrayList<>(tensors));
        this.intValue = intValue;
        this.doubleValue = doubleValue;
        this.boolValue = boolValue;
    }

    public String getName() {
        return name;
    }

    public long getChainIndex() {
        return chainIndex;
    }

    public int getInstructionId() {
        return instructionId;
    }

    public int getDelegateDebugIdInt() {
        return delegateDebugIdInt;
    }

    public String getDelegateDebugIdStr() {
        return delegateDebugIdStr;
    }

    public boolean isDelegate() {
        return delegateDebugIdInt >= 0 || !delegateDebugIdStr.isEmpty();
    }

    /** @return true if ExecuTorch tagged this event as a top-level program output */
    public boolean isProgramOutput() {
        return programOutput;
    }

    /** @return logged tensor descriptors (0, 1, or N for TensorList) */
    public List<EtTensorDebugInfo> getTensors() {
        return tensors;
    }

    /** @return scalar integer value if this event logged an int, else {@code null} */
    public Long getIntValue() {
        return intValue;
    }

    /** @return scalar double value if this event logged a float/double, else {@code null} */
    public Double getDoubleValue() {
        return doubleValue;
    }

    /** @return scalar boolean value if this event logged a bool, else {@code null} */
    public Boolean getBoolValue() {
        return boolValue;
    }
}
