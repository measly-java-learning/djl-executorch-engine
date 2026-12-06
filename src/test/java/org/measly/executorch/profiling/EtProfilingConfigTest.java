package org.measly.executorch.profiling;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.repository.zoo.Criteria;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.measly.executorch.engine.EtEngine;

class EtProfilingConfigTest {

    @Test
    void disabledByDefaultAndNullMap() {
        assertFalse(EtProfilingConfig.fromOptions(null).isEnabled());
        assertFalse(EtProfilingConfig.fromOptions(Map.of()).isEnabled());
        assertFalse(EtProfilingConfig.fromOptions(Map.of(EtEngine.PROFILING_OPTION, "false")).isEnabled());
        assertFalse(EtProfilingConfig.disabled().isEnabled());
    }

    @Test
    void applyToAndFromOptionsRoundTripMemoryBuffer() {
        EtProfilingConfig cfg =
                EtProfilingConfig.builder()
                        .profilingLevel(EtProfilingLevel.METHOD_ONLY)
                        .debugLogLevel(EtDebugLogLevel.PROGRAM_OUTPUTS)
                        .etdumpBufferBytes(262_144L)
                        .memoryDebugBuffer(65_536L)
                        .allowDelegateDebugName("conv_0")
                        .allowDelegateDebugId(7)
                        .build();

        Criteria.Builder<Object, Object> cb = Criteria.builder().setTypes(Object.class, Object.class);
        cfg.applyTo(cb);
        EtProfilingConfig parsed = EtProfilingConfig.fromOptions(cb.build().getOptions());

        assertTrue(parsed.isEnabled());
        assertEquals(EtProfilingLevel.METHOD_ONLY, parsed.getProfilingLevel());
        assertEquals(EtDebugLogLevel.PROGRAM_OUTPUTS, parsed.getDebugLogLevel());
        assertEquals(262_144L, parsed.getEtdumpBufferBytes());
        assertEquals(EtProfilingConfig.DATA_SINK_MEMORY_BUFFER, parsed.getDataSinkMode());
        assertEquals(65_536L, parsed.getDebugBufferBytes());
        assertEquals(List.of("conv_0"), parsed.getDelegateFilterNames());
        assertEquals(List.of(7), parsed.getDelegateFilterIds());
    }

    @Test
    void applyToAndFromOptionsRoundTripFileSink() {
        Path p = Path.of("/tmp/et_debug_test.bin");
        EtProfilingConfig cfg =
                EtProfilingConfig.builder()
                        .debugLogLevel(EtDebugLogLevel.INTERMEDIATE_OUTPUTS)
                        .fileDebugSink(p, 1_048_576L)
                        .build();

        Criteria.Builder<Object, Object> cb = Criteria.builder().setTypes(Object.class, Object.class);
        cfg.applyTo(cb);
        EtProfilingConfig parsed = EtProfilingConfig.fromOptions(cb.build().getOptions());

        assertTrue(parsed.isEnabled());
        assertEquals(EtDebugLogLevel.INTERMEDIATE_OUTPUTS, parsed.getDebugLogLevel());
        assertEquals(EtProfilingConfig.DATA_SINK_FILE, parsed.getDataSinkMode());
        assertEquals(p.toString(), parsed.getDebugFilePath());
        assertEquals(1_048_576L, parsed.getDebugBufferBytes());
    }

    @Test
    void rejectsInvalidOptionCombinations() {
        // Sub-option without profiling=true
        assertThrows(
                IllegalArgumentException.class,
                () -> EtProfilingConfig.fromOptions(Map.of(EtEngine.PROFILING_LEVEL_OPTION, "method_only")));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtProfilingConfig.fromOptions(
                                Map.of(
                                        EtEngine.PROFILING_OPTION,
                                        "false",
                                        EtEngine.PROFILING_BUFFER_BYTES_OPTION,
                                        "262144")));
        // Static buffer below ExecuTorch minimum
        assertThrows(
                IllegalArgumentException.class,
                () -> EtProfilingConfig.builder().etdumpBufferBytes(65_536L).build());
        // Debug logging without data sink
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtProfilingConfig.builder()
                                .debugLogLevel(EtDebugLogLevel.PROGRAM_OUTPUTS)
                                .build());
        // Both memory and file sinks
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtProfilingConfig.fromOptions(
                                Map.of(
                                        EtEngine.PROFILING_OPTION,
                                        "true",
                                        EtEngine.PROFILING_DEBUG_BUFFER_BYTES_OPTION,
                                        "1024",
                                        EtEngine.PROFILING_DEBUG_FILE_OPTION,
                                        "/tmp/x.bin")));
        // Unrecognized level strings
        assertThrows(IllegalArgumentException.class, () -> EtProfilingLevel.parse("verbose"));
        assertThrows(IllegalArgumentException.class, () -> EtDebugLogLevel.parse("tensors"));
    }
}
