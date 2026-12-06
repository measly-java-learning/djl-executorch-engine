package org.measly.executorch.profiling;

import ai.djl.repository.zoo.Criteria;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/**
 * Immutable per-model profiling configuration for ExecuTorch's {@code ETDump} event tracer.
 *
 * <p>Profiling is strictly a per-model, load-time decision — there is deliberately no JVM system
 * property counterpart, preventing a single flag from silently attaching unbounded event buffers to
 * every model in a process.
 *
 * <p>Configure via {@link #builder()} and apply to a DJL {@link Criteria.Builder} with {@link
 * #applyTo(Criteria.Builder)}, or pass the individual option keys published on {@link
 * org.measly.executorch.engine.EtEngine}.
 */
public final class EtProfilingConfig {

    /**
     * Minimum non-zero static ETDump buffer size in bytes. ExecuTorch's {@code ETDumpGen} hard-aborts
     * on smaller static spans ({@code buffer.size() > 131520}); anything in {@code (0,
     * MIN_STATIC_BUFFER_BYTES)} is rejected with {@link IllegalArgumentException}.
     */
    public static final long MIN_STATIC_BUFFER_BYTES = 131_521L;

    /** Data sink mode codes matching {@code measly::et::DataSinkMode}. */
    public static final int DATA_SINK_NONE = 0;
    public static final int DATA_SINK_MEMORY_BUFFER = 1;
    public static final int DATA_SINK_FILE = 2;

    /** Option keys (also re-exported on {@code EtEngine}). */
    public static final String PROFILING_OPTION = "profiling";
    public static final String PROFILING_LEVEL_OPTION = "profilingLevel";
    public static final String PROFILING_DEBUG_LEVEL_OPTION = "profilingDebugLevel";
    public static final String PROFILING_BUFFER_BYTES_OPTION = "profilingBufferBytes";
    public static final String PROFILING_DEBUG_BUFFER_BYTES_OPTION = "profilingDebugBufferBytes";
    public static final String PROFILING_DEBUG_FILE_OPTION = "profilingDebugFile";
    public static final String PROFILING_DEBUG_FILE_MAX_BYTES_OPTION = "profilingDebugFileMaxBytes";
    public static final String PROFILING_DELEGATE_FILTER_OPTION = "profilingDelegateFilter";

    private static final EtProfilingConfig DISABLED = new Builder().enabled(false).build();

    private final boolean enabled;
    private final EtProfilingLevel profilingLevel;
    private final EtDebugLogLevel debugLogLevel;
    private final long etdumpBufferBytes;
    private final int dataSinkMode;
    private final long debugBufferBytes;
    private final String debugFilePath;
    private final List<String> delegateFilterNames;
    private final List<Integer> delegateFilterIds;

    private EtProfilingConfig(Builder b) {
        this.enabled = b.enabled;
        this.profilingLevel = b.profilingLevel;
        this.debugLogLevel = b.debugLogLevel;
        this.etdumpBufferBytes = b.etdumpBufferBytes;
        this.dataSinkMode = b.dataSinkMode;
        this.debugBufferBytes = b.debugBufferBytes;
        this.debugFilePath = b.debugFilePath;
        this.delegateFilterNames = Collections.unmodifiableList(new ArrayList<>(b.delegateFilterNames));
        this.delegateFilterIds = Collections.unmodifiableList(new ArrayList<>(b.delegateFilterIds));
    }

    /** @return a disabled profiling configuration */
    public static EtProfilingConfig disabled() {
        return DISABLED;
    }

    /** @return a new builder with profiling enabled by default */
    public static Builder builder() {
        return new Builder();
    }

    public boolean isEnabled() {
        return enabled;
    }

    public EtProfilingLevel getProfilingLevel() {
        return profilingLevel;
    }

    public EtDebugLogLevel getDebugLogLevel() {
        return debugLogLevel;
    }

    /** @return 0 for dynamic growth, or &gt;= {@link #MIN_STATIC_BUFFER_BYTES} for a bounded static buffer */
    public long getEtdumpBufferBytes() {
        return etdumpBufferBytes;
    }

    /** @return {@link #DATA_SINK_NONE}, {@link #DATA_SINK_MEMORY_BUFFER}, or {@link #DATA_SINK_FILE} */
    public int getDataSinkMode() {
        return dataSinkMode;
    }

    /** @return in-memory buffer capacity, or optional file cap (0 = uncapped for file sink) */
    public long getDebugBufferBytes() {
        return debugBufferBytes;
    }

    /** @return file path when using a file data sink, or empty string otherwise */
    public String getDebugFilePath() {
        return debugFilePath;
    }

    public List<String> getDelegateFilterNames() {
        return delegateFilterNames;
    }

    public List<Integer> getDelegateFilterIds() {
        return delegateFilterIds;
    }

    /**
     * Writes this configuration into a DJL {@link Criteria.Builder}'s option map.
     *
     * @param criteria the criteria builder to populate
     * @param <I> input type
     * @param <O> output type
     * @return the same {@code criteria} builder for chaining
     */
    public <I, O> Criteria.Builder<I, O> applyTo(Criteria.Builder<I, O> criteria) {
        if (!enabled) {
            criteria.optOption(PROFILING_OPTION, "false");
            return criteria;
        }
        criteria.optOption(PROFILING_OPTION, "true");
        if (profilingLevel != EtProfilingLevel.ALL_EVENTS) {
            criteria.optOption(PROFILING_LEVEL_OPTION, profilingLevel.optionValue());
        }
        if (debugLogLevel != EtDebugLogLevel.NONE) {
            criteria.optOption(PROFILING_DEBUG_LEVEL_OPTION, debugLogLevel.optionValue());
        }
        if (etdumpBufferBytes > 0) {
            criteria.optOption(PROFILING_BUFFER_BYTES_OPTION, Long.toString(etdumpBufferBytes));
        }
        if (dataSinkMode == DATA_SINK_MEMORY_BUFFER) {
            criteria.optOption(PROFILING_DEBUG_BUFFER_BYTES_OPTION, Long.toString(debugBufferBytes));
        } else if (dataSinkMode == DATA_SINK_FILE) {
            criteria.optOption(PROFILING_DEBUG_FILE_OPTION, debugFilePath);
            if (debugBufferBytes > 0) {
                criteria.optOption(
                        PROFILING_DEBUG_FILE_MAX_BYTES_OPTION, Long.toString(debugBufferBytes));
            }
        }
        if (!delegateFilterNames.isEmpty() || !delegateFilterIds.isEmpty()) {
            List<String> tokens = new ArrayList<>(delegateFilterNames.size() + delegateFilterIds.size());
            tokens.addAll(delegateFilterNames);
            for (Integer id : delegateFilterIds) {
                tokens.add(Integer.toString(id));
            }
            criteria.optOption(PROFILING_DELEGATE_FILTER_OPTION, String.join(",", tokens));
        }
        return criteria;
    }

    /**
     * Parses a DJL model options map into a validated {@link EtProfilingConfig}.
     *
     * @param options the model options map; may be null
     * @return validated profiling config
     * @throws IllegalArgumentException if any option value is malformed or inconsistent
     */
    public static EtProfilingConfig fromOptions(Map<String, ?> options) {
        if (options == null || options.isEmpty()) {
            return DISABLED;
        }
        boolean hasSubOption =
                options.containsKey(PROFILING_LEVEL_OPTION)
                        || options.containsKey(PROFILING_DEBUG_LEVEL_OPTION)
                        || options.containsKey(PROFILING_BUFFER_BYTES_OPTION)
                        || options.containsKey(PROFILING_DEBUG_BUFFER_BYTES_OPTION)
                        || options.containsKey(PROFILING_DEBUG_FILE_OPTION)
                        || options.containsKey(PROFILING_DEBUG_FILE_MAX_BYTES_OPTION)
                        || options.containsKey(PROFILING_DELEGATE_FILTER_OPTION);

        Object rawEnabled = options.get(PROFILING_OPTION);
        boolean enabled;
        if (rawEnabled == null) {
            if (hasSubOption) {
                throw new IllegalArgumentException(
                        "profiling sub-options require " + PROFILING_OPTION + "=true");
            }
            return DISABLED;
        }
        String v = String.valueOf(rawEnabled).trim().toLowerCase(Locale.ROOT);
        switch (v) {
            case "true":
                enabled = true;
                break;
            case "false":
                enabled = false;
                break;
            default:
                throw new IllegalArgumentException(
                        PROFILING_OPTION
                                + ": unrecognized value '"
                                + rawEnabled
                                + "'; expected true|false");
        }
        if (!enabled) {
            if (hasSubOption) {
                throw new IllegalArgumentException(
                        "profiling sub-options cannot be set when " + PROFILING_OPTION + "=false");
            }
            return DISABLED;
        }

        Builder b = builder().enabled(true);
        if (options.get(PROFILING_LEVEL_OPTION) != null) {
            b.profilingLevel(EtProfilingLevel.parse(String.valueOf(options.get(PROFILING_LEVEL_OPTION))));
        }
        if (options.get(PROFILING_DEBUG_LEVEL_OPTION) != null) {
            b.debugLogLevel(EtDebugLogLevel.parse(String.valueOf(options.get(PROFILING_DEBUG_LEVEL_OPTION))));
        }
        if (options.get(PROFILING_BUFFER_BYTES_OPTION) != null) {
            b.etdumpBufferBytes(
                    parseNonNegativeLong(
                            PROFILING_BUFFER_BYTES_OPTION, options.get(PROFILING_BUFFER_BYTES_OPTION)));
        }

        Object memBuf = options.get(PROFILING_DEBUG_BUFFER_BYTES_OPTION);
        Object fileOpt = options.get(PROFILING_DEBUG_FILE_OPTION);
        Object fileMaxOpt = options.get(PROFILING_DEBUG_FILE_MAX_BYTES_OPTION);
        if (memBuf != null && fileOpt != null) {
            throw new IllegalArgumentException(
                    "specify only one of "
                            + PROFILING_DEBUG_BUFFER_BYTES_OPTION
                            + " or "
                            + PROFILING_DEBUG_FILE_OPTION);
        }
        if (memBuf != null) {
            if (fileMaxOpt != null) {
                throw new IllegalArgumentException(
                        PROFILING_DEBUG_FILE_MAX_BYTES_OPTION
                                + " requires "
                                + PROFILING_DEBUG_FILE_OPTION);
            }
            b.memoryDebugBuffer(parsePositiveLong(PROFILING_DEBUG_BUFFER_BYTES_OPTION, memBuf));
        } else if (fileOpt != null) {
            String path = String.valueOf(fileOpt).trim();
            if (path.isEmpty()) {
                throw new IllegalArgumentException(
                        PROFILING_DEBUG_FILE_OPTION + " must not be empty");
            }
            long cap =
                    fileMaxOpt == null
                            ? 0L
                            : parseNonNegativeLong(PROFILING_DEBUG_FILE_MAX_BYTES_OPTION, fileMaxOpt);
            b.fileDebugSink(Path.of(path), cap);
        } else if (fileMaxOpt != null) {
            throw new IllegalArgumentException(
                    PROFILING_DEBUG_FILE_MAX_BYTES_OPTION
                            + " requires "
                            + PROFILING_DEBUG_FILE_OPTION);
        }

        Object filterOpt = options.get(PROFILING_DELEGATE_FILTER_OPTION);
        if (filterOpt != null) {
            String rawFilter = String.valueOf(filterOpt).trim();
            if (!rawFilter.isEmpty()) {
                for (String token : rawFilter.split(",")) {
                    String t = token.trim();
                    if (t.isEmpty()) {
                        continue;
                    }
                    try {
                        b.allowDelegateDebugId(Integer.parseInt(t));
                    } catch (NumberFormatException ignored) {
                        b.allowDelegateDebugName(t);
                    }
                }
            }
        }
        return b.build();
    }

    private static long parseNonNegativeLong(String key, Object raw) {
        long val;
        try {
            val = Long.parseLong(String.valueOf(raw).trim());
        } catch (NumberFormatException e) {
            throw new IllegalArgumentException(key + ": expected integer bytes, got '" + raw + "'", e);
        }
        if (val < 0) {
            throw new IllegalArgumentException(key + ": must be >= 0, got " + val);
        }
        return val;
    }

    private static long parsePositiveLong(String key, Object raw) {
        long val = parseNonNegativeLong(key, raw);
        if (val <= 0) {
            throw new IllegalArgumentException(key + ": must be > 0, got " + val);
        }
        return val;
    }

    /** Fluent builder for {@link EtProfilingConfig}. */
    public static final class Builder {
        private boolean enabled = true;
        private EtProfilingLevel profilingLevel = EtProfilingLevel.ALL_EVENTS;
        private EtDebugLogLevel debugLogLevel = EtDebugLogLevel.NONE;
        private long etdumpBufferBytes = 0L;
        private int dataSinkMode = DATA_SINK_NONE;
        private long debugBufferBytes = 0L;
        private String debugFilePath = "";
        private final Set<String> delegateFilterNames = new LinkedHashSet<>();
        private final Set<Integer> delegateFilterIds = new LinkedHashSet<>();

        private Builder() {}

        public Builder enabled(boolean enabled) {
            this.enabled = enabled;
            return this;
        }

        public Builder profilingLevel(EtProfilingLevel level) {
            if (level == null) {
                throw new IllegalArgumentException("profilingLevel must not be null");
            }
            this.profilingLevel = level;
            return this;
        }

        public Builder debugLogLevel(EtDebugLogLevel level) {
            if (level == null) {
                throw new IllegalArgumentException("debugLogLevel must not be null");
            }
            this.debugLogLevel = level;
            return this;
        }

        /**
         * Configures a bounded static ETDump buffer (or {@code 0} for dynamic malloc-backed growth).
         * Non-zero values must be at least {@link #MIN_STATIC_BUFFER_BYTES}.
         */
        public Builder etdumpBufferBytes(long bytes) {
            if (bytes < 0) {
                throw new IllegalArgumentException("etdumpBufferBytes must be >= 0, got " + bytes);
            }
            this.etdumpBufferBytes = bytes;
            return this;
        }

        /** Configures a bounded in-memory {@code BufferDataSink} for debug outputs. */
        public Builder memoryDebugBuffer(long capacityBytes) {
            if (capacityBytes <= 0) {
                throw new IllegalArgumentException(
                        "debugBufferBytes must be > 0, got " + capacityBytes);
            }
            this.dataSinkMode = DATA_SINK_MEMORY_BUFFER;
            this.debugBufferBytes = capacityBytes;
            this.debugFilePath = "";
            return this;
        }

        /** Configures a streaming file data sink for debug outputs with optional byte cap ({@code 0} = uncapped). */
        public Builder fileDebugSink(Path file, long maxBytes) {
            if (file == null || file.toString().trim().isEmpty()) {
                throw new IllegalArgumentException("debugFile must not be null or empty");
            }
            if (maxBytes < 0) {
                throw new IllegalArgumentException("maxBytes must be >= 0, got " + maxBytes);
            }
            this.dataSinkMode = DATA_SINK_FILE;
            this.debugFilePath = file.toString();
            this.debugBufferBytes = maxBytes;
            return this;
        }

        public Builder fileDebugSink(Path file) {
            return fileDebugSink(file, 0L);
        }

        public Builder allowDelegateDebugName(String name) {
            if (name != null && !name.isEmpty()) {
                this.delegateFilterNames.add(name);
            }
            return this;
        }

        public Builder allowDelegateDebugNames(Collection<String> names) {
            if (names != null) {
                for (String n : names) {
                    allowDelegateDebugName(n);
                }
            }
            return this;
        }

        public Builder allowDelegateDebugId(int id) {
            this.delegateFilterIds.add(id);
            return this;
        }

        public Builder allowDelegateDebugIds(Collection<Integer> ids) {
            if (ids != null) {
                this.delegateFilterIds.addAll(ids);
            }
            return this;
        }

        public EtProfilingConfig build() {
            if (!enabled) {
                if (profilingLevel != EtProfilingLevel.ALL_EVENTS
                        || debugLogLevel != EtDebugLogLevel.NONE
                        || etdumpBufferBytes != 0L
                        || dataSinkMode != DATA_SINK_NONE
                        || debugBufferBytes != 0L
                        || !debugFilePath.isEmpty()
                        || !delegateFilterNames.isEmpty()
                        || !delegateFilterIds.isEmpty()) {
                    throw new IllegalArgumentException(
                            "profiling sub-options cannot be configured when profiling is disabled");
                }
                return new EtProfilingConfig(this);
            }
            if (etdumpBufferBytes > 0 && etdumpBufferBytes < MIN_STATIC_BUFFER_BYTES) {
                throw new IllegalArgumentException(
                        "etdumpBufferBytes must be 0 (dynamic) or >= "
                                + MIN_STATIC_BUFFER_BYTES
                                + ", got "
                                + etdumpBufferBytes);
            }
            if (debugLogLevel != EtDebugLogLevel.NONE && dataSinkMode == DATA_SINK_NONE) {
                throw new IllegalArgumentException(
                        "debugLogLevel="
                                + debugLogLevel.optionValue()
                                + " requires either memoryDebugBuffer(...) or fileDebugSink(...)");
            }
            return new EtProfilingConfig(this);
        }
    }
}
