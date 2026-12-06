package org.measly.executorch.engine;

import java.util.Locale;
import java.util.Map;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Resolves the per-model ExecuTorch file loading mode ({@code Module::LoadMode}) from a DJL model
 * option or a JVM-wide default property.
 *
 * <p>Per-model and independent across loaded models: unlike {@code ai.djl.executorch.num_threads},
 * nothing is process-global or sealed at first load.
 *
 * <p>Values map 1:1 to {@code measly::et::LoadMode} in {@code native/core/et_runtime.h}, which
 * maps to {@code executorch::extension::Module::LoadMode}.
 */
final class EtLoadMode {

    /** DJL per-model option key, e.g. {@code Criteria.optOption("loadMode", "mmap_madvise")}. */
    static final String OPTION_KEY = "loadMode";

    /** JVM-wide default for models that do not carry {@link #OPTION_KEY}. */
    static final String PROPERTY = "ai.djl.executorch.load_mode";

    /** Read the whole .pte file into private heap memory ({@code FileDataLoader}). */
    static final int FILE = 0;

    /** Memory-map the .pte file without locking pages ({@code MmapDataLoader::NoMlock}). */
    static final int MMAP = 1;

    /** Memory-map and {@code mlock()} pages; fail the load if {@code mlock()} fails. */
    static final int MMAP_MLOCK = 2;

    /** Memory-map and {@code mlock()} pages; ignore {@code mlock()} failures. */
    static final int MMAP_MLOCK_IGNORE_ERRORS = 3;

    /**
     * Memory-map with {@code madvise(MADV_WILLNEED | MADV_SEQUENTIAL)} (and {@code F_RDADVISE} on
     * Apple platforms; plain {@code mmap} on Windows).
     */
    static final int MMAP_MADVISE = 4;

    /** Default load mode when neither per-model option nor JVM property is supplied. */
    static final int DEFAULT = FILE;

    private static final Logger logger = LoggerFactory.getLogger(EtLoadMode.class);

    private EtLoadMode() {}

    /**
     * Maps a load-mode name to its native int.
     *
     * @param value one of {@code file}, {@code mmap}, {@code mmap_mlock}, {@code
     *     mmap_mlock_ignore_errors}, {@code mmap_madvise}; case-insensitive and trimmed
     * @return the native mode int
     * @throws IllegalArgumentException if the value is not one of the five recognized names
     */
    static int parse(String value) {
        String v = value == null ? "" : value.trim().toLowerCase(Locale.ROOT);
        switch (v) {
            case "file":
                return FILE;
            case "mmap":
                return MMAP;
            case "mmap_mlock":
                return MMAP_MLOCK;
            case "mmap_mlock_ignore_errors":
                return MMAP_MLOCK_IGNORE_ERRORS;
            case "mmap_madvise":
                return MMAP_MADVISE;
            default:
                throw new IllegalArgumentException(
                        OPTION_KEY
                                + ": unrecognized value '"
                                + value
                                + "'; expected"
                                + " file|mmap|mmap_mlock|mmap_mlock_ignore_errors|mmap_madvise");
        }
    }

    /**
     * Renders a resolved mode int as a human-readable name, for logging.
     *
     * @param mode one of {@link #FILE}..{@link #MMAP_MADVISE}
     * @return canonical lowercase name, or {@code "unknown(<mode>)"} for any other int
     */
    static String name(int mode) {
        switch (mode) {
            case FILE:
                return "file";
            case MMAP:
                return "mmap";
            case MMAP_MLOCK:
                return "mmap_mlock";
            case MMAP_MLOCK_IGNORE_ERRORS:
                return "mmap_mlock_ignore_errors";
            case MMAP_MADVISE:
                return "mmap_madvise";
            default:
                return "unknown(" + mode + ")";
        }
    }

    /**
     * Applies the precedence chain: per-model option, then JVM property, then {@link #DEFAULT}.
     *
     * <p>A key present with a null value counts as absent. A bad per-model option throws (explicit
     * per-model intent must not degrade silently); a bad JVM property WARNs and falls back to
     * {@link #DEFAULT} (matching {@link EtWorkspaceSharing#resolve}).
     *
     * @param options the DJL model options map; may be null
     * @param propertyValue the value of {@link #PROPERTY}, passed in so this stays pure and
     *     testable; may be null
     * @return the native load mode int
     * @throws IllegalArgumentException if the per-model option carries an unrecognized value
     */
    static int resolve(Map<String, ?> options, String propertyValue) {
        Object raw = options == null ? null : options.get(OPTION_KEY);
        if (raw != null) {
            return parse(String.valueOf(raw));
        }
        if (propertyValue == null) {
            return DEFAULT;
        }
        try {
            return parse(propertyValue);
        } catch (IllegalArgumentException e) {
            logger.warn(
                    "{}='{}' is not a recognized load mode; ignoring and using default ({})",
                    PROPERTY,
                    propertyValue,
                    name(DEFAULT));
            return DEFAULT;
        }
    }
}
