package org.measly.executorch.profiling;

import java.util.Locale;

/**
 * Granularity of profiling events recorded by ExecuTorch's {@code EventTracer}.
 *
 * <p>Mirrors {@code executorch::runtime::EventTracerProfilingLevel}.
 */
public enum EtProfilingLevel {
    /** Record all profiling events including per-operator and delegate timings (default). */
    ALL_EVENTS(0, "all"),
    /** Record method-level execution timing only, omitting per-operator events. */
    METHOD_ONLY(1, "method_only");

    private final int nativeCode;
    private final String optionValue;

    EtProfilingLevel(int nativeCode, String optionValue) {
        this.nativeCode = nativeCode;
        this.optionValue = optionValue;
    }

    /** @return internal wire code matching {@code measly::et::ProfilingLevel} */
    public int nativeCode() {
        return nativeCode;
    }

    /** @return canonical string representation accepted by {@code profilingLevel} */
    public String optionValue() {
        return optionValue;
    }

    /** Parses a case-insensitive option string ({@code all} or {@code method_only}). */
    public static EtProfilingLevel parse(String raw) {
        if (raw == null) {
            throw new IllegalArgumentException("profilingLevel must not be null");
        }
        String norm = raw.trim().toLowerCase(Locale.ROOT);
        switch (norm) {
            case "all":
            case "all_events":
                return ALL_EVENTS;
            case "method_only":
                return METHOD_ONLY;
            default:
                throw new IllegalArgumentException(
                        "profilingLevel: unrecognized value '"
                                + raw
                                + "'; expected all|method_only");
        }
    }
}
