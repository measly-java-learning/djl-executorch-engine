package org.measly.executorch.profiling;

import java.util.Locale;

/**
 * Verbosity of tensor/output debug logging recorded into the ETDump data sink.
 *
 * <p>Mirrors {@code executorch::runtime::EventTracerDebugLogLevel}. Any level other than {@link
 * #NONE} requires a debug data sink (either an in-memory buffer or a file path) in {@link
 * EtProfilingConfig}.
 */
public enum EtDebugLogLevel {
    /** Do not log tensor outputs (default). */
    NONE(0, "none"),
    /** Log final program outputs only. */
    PROGRAM_OUTPUTS(1, "program_outputs"),
    /** Log both intermediate operator outputs and final program outputs. */
    INTERMEDIATE_OUTPUTS(2, "intermediate_outputs");

    private final int nativeCode;
    private final String optionValue;

    EtDebugLogLevel(int nativeCode, String optionValue) {
        this.nativeCode = nativeCode;
        this.optionValue = optionValue;
    }

    /** @return internal wire code matching {@code measly::et::DebugLogLevel} */
    public int nativeCode() {
        return nativeCode;
    }

    /** @return canonical string representation accepted by {@code profilingDebugLevel} */
    public String optionValue() {
        return optionValue;
    }

    /** Parses a case-insensitive option string ({@code none}, {@code program_outputs}, {@code intermediate_outputs}). */
    public static EtDebugLogLevel parse(String raw) {
        if (raw == null) {
            throw new IllegalArgumentException("profilingDebugLevel must not be null");
        }
        String norm = raw.trim().toLowerCase(Locale.ROOT);
        switch (norm) {
            case "none":
                return NONE;
            case "program_outputs":
                return PROGRAM_OUTPUTS;
            case "intermediate_outputs":
                return INTERMEDIATE_OUTPUTS;
            default:
                throw new IllegalArgumentException(
                        "profilingDebugLevel: unrecognized value '"
                                + raw
                                + "'; expected none|program_outputs|intermediate_outputs");
        }
    }
}
