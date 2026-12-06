package org.measly.executorch.engine;

import java.util.Locale;
import java.util.Map;

/**
 * Resolves the per-model multi-method options ({@code methodName} and {@code shareMemoryArenas})
 * from DJL model options.
 *
 * <p>Both are strictly per-model (no JVM-wide property counterpart): method names are specific to a
 * particular {@code .pte}, and sharing memory arenas across methods is an opt-in tailored to
 * multi-method models executed sequentially on one {@link EtModel}.
 */
final class EtMultiMethodOptions {

    /** DJL per-model option key selecting the default method loaded at model load time. */
    static final String METHOD_NAME_OPTION = "methodName";

    /** Default method name when {@link #METHOD_NAME_OPTION} is absent. */
    static final String DEFAULT_METHOD_NAME = "forward";

    /**
     * DJL per-model option key enabling ExecuTorch's {@code share_memory_arenas} flag on {@code
     * Module}, sharing planned activation/mutable arenas across methods in the same {@code .pte}.
     */
    static final String SHARE_MEMORY_ARENAS_OPTION = "shareMemoryArenas";

    private EtMultiMethodOptions() {}

    /**
     * Resolves {@link #METHOD_NAME_OPTION}.
     *
     * @param options the model's DJL options; may be null
     * @return trimmed non-empty method name, defaulting to {@value #DEFAULT_METHOD_NAME}
     * @throws IllegalArgumentException if the option is present and empty/blank
     */
    static String resolveMethodName(Map<String, ?> options) {
        Object raw = options == null ? null : options.get(METHOD_NAME_OPTION);
        if (raw == null) {
            return DEFAULT_METHOD_NAME;
        }
        String v = String.valueOf(raw).trim();
        if (v.isEmpty()) {
            throw new IllegalArgumentException(
                    METHOD_NAME_OPTION + ": value must not be empty");
        }
        return v;
    }

    /**
     * Resolves {@link #SHARE_MEMORY_ARENAS_OPTION}.
     *
     * @param options the model's DJL options; may be null
     * @return whether to share planned memory arenas across methods in this module
     * @throws IllegalArgumentException if the option is present and neither {@code true} nor {@code
     *     false} (case-insensitive, trimmed)
     */
    static boolean resolveShareMemoryArenas(Map<String, ?> options) {
        Object raw = options == null ? null : options.get(SHARE_MEMORY_ARENAS_OPTION);
        if (raw == null) {
            return false;
        }
        String v = String.valueOf(raw).trim().toLowerCase(Locale.ROOT);
        switch (v) {
            case "true":
                return true;
            case "false":
                return false;
            default:
                throw new IllegalArgumentException(
                        SHARE_MEMORY_ARENAS_OPTION
                                + ": unrecognized value '"
                                + raw
                                + "'; expected true|false");
        }
    }
}
