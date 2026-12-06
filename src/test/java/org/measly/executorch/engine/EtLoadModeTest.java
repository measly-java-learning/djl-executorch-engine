package org.measly.executorch.engine;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.translate.NoopTranslator;
import java.nio.file.Path;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.measly.executorch.TestSupport;
import org.measly.executorch.jni.EtNative;

/** Unit and integration tests for {@link EtLoadMode} and {@link EtEngine#LOAD_MODE_OPTION}. */
class EtLoadModeTest {

    @Test
    void parseAcceptsAllFiveModesCaseInsensitivelyAndTrimmed() {
        assertEquals(EtLoadMode.FILE, EtLoadMode.parse("file"));
        assertEquals(EtLoadMode.MMAP, EtLoadMode.parse("mmap"));
        assertEquals(EtLoadMode.MMAP_MLOCK, EtLoadMode.parse("mmap_mlock"));
        assertEquals(
                EtLoadMode.MMAP_MLOCK_IGNORE_ERRORS,
                EtLoadMode.parse("mmap_mlock_ignore_errors"));
        assertEquals(EtLoadMode.MMAP_MADVISE, EtLoadMode.parse("mmap_madvise"));
        assertEquals(EtLoadMode.MMAP_MADVISE, EtLoadMode.parse("  MMAP_MADVISE  "));
    }

    @Test
    void parseRejectsUnrecognizedValuesAndNamesLegalOnes() {
        IllegalArgumentException e =
                assertThrows(IllegalArgumentException.class, () -> EtLoadMode.parse("mmmap"));
        assertTrue(e.getMessage().contains("mmmap"), "message must quote bad value");
        assertTrue(e.getMessage().contains("mmap_madvise"), "message must list legal values");
    }

    @Test
    void parseRejectsBareIntegers() {
        assertThrows(IllegalArgumentException.class, () -> EtLoadMode.parse("0"));
        assertThrows(IllegalArgumentException.class, () -> EtLoadMode.parse("4"));
    }

    @Test
    void optionWinsOverProperty() {
        Map<String, String> options =
                Collections.singletonMap(EtLoadMode.OPTION_KEY, "mmap_madvise");
        assertEquals(EtLoadMode.MMAP_MADVISE, EtLoadMode.resolve(options, "file"));
    }

    @Test
    void propertyAppliesWhenNoOptionIsPresent() {
        assertEquals(EtLoadMode.MMAP, EtLoadMode.resolve(Collections.emptyMap(), "mmap"));
        assertEquals(EtLoadMode.MMAP_MADVISE, EtLoadMode.resolve(null, "mmap_madvise"));
    }

    @Test
    void nothingSpecifiedUsesDefault() {
        assertEquals(EtLoadMode.DEFAULT, EtLoadMode.resolve(Collections.emptyMap(), null));
        assertEquals(EtLoadMode.DEFAULT, EtLoadMode.resolve(null, null));
    }

    @Test
    void nullOptionValueCountsAsAbsent() {
        Map<String, String> options = new HashMap<>();
        options.put(EtLoadMode.OPTION_KEY, null);
        assertEquals(EtLoadMode.MMAP, EtLoadMode.resolve(options, "mmap"));
        assertEquals(EtLoadMode.DEFAULT, EtLoadMode.resolve(options, null));
    }

    @Test
    void badOptionThrowsButBadPropertyFallsBackToDefault() {
        Map<String, String> options = Collections.singletonMap(EtLoadMode.OPTION_KEY, "bogus");
        assertThrows(IllegalArgumentException.class, () -> EtLoadMode.resolve(options, null));
        assertEquals(EtLoadMode.DEFAULT, EtLoadMode.resolve(Collections.emptyMap(), "bogus"));
    }

    @Test
    void nameRendersEachMode() {
        assertEquals("file", EtLoadMode.name(EtLoadMode.FILE));
        assertEquals("mmap", EtLoadMode.name(EtLoadMode.MMAP));
        assertEquals("mmap_mlock", EtLoadMode.name(EtLoadMode.MMAP_MLOCK));
        assertEquals(
                "mmap_mlock_ignore_errors", EtLoadMode.name(EtLoadMode.MMAP_MLOCK_IGNORE_ERRORS));
        assertEquals("mmap_madvise", EtLoadMode.name(EtLoadMode.MMAP_MADVISE));
        assertEquals("unknown(99)", EtLoadMode.name(99));
    }

    @Test
    void loadAndForwardSucceedsAcrossMmapModes() throws Exception {
        for (String mode : new String[] {"file", "mmap", "mmap_madvise", "mmap_mlock_ignore_errors"}) {
            try (Model model = Model.newInstance("add-" + mode, EtEngine.ENGINE_NAME)) {
                model.load(
                        Path.of(TestSupport.addPtePath()),
                        null,
                        Collections.singletonMap(EtEngine.LOAD_MODE_OPTION, mode));
                try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator());
                        NDManager mgr = model.getNDManager().newSubManager()) {
                    NDList inputs =
                            new NDList(
                                    mgr.create(new float[] {2.5f}, new Shape(1)),
                                    mgr.create(new float[] {3.5f}, new Shape(1)));
                    try (NDList out = predictor.predict(inputs)) {
                        assertEquals(6.0f, out.head().toByteBuffer().getFloat(0), 1e-6f);
                    }
                }
            }
        }
    }

    @Test
    void loadWithMmapMadviseAndProfilingWorksTogether() throws Exception {
        if (!EtNative.devtoolsAvailable()) {
            return;
        }
        Map<String, Object> opts = new HashMap<>();
        opts.put(EtEngine.LOAD_MODE_OPTION, "mmap_madvise");
        opts.put(EtEngine.PROFILING_OPTION, "true");
        try (EtModel model = (EtModel) Model.newInstance("add-mmap-prof", EtEngine.ENGINE_NAME)) {
            model.load(Path.of(TestSupport.addPtePath()), null, opts);
            try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator());
                    NDManager mgr = model.getNDManager().newSubManager()) {
                NDList inputs =
                        new NDList(
                                mgr.create(new float[] {1.0f}, new Shape(1)),
                                mgr.create(new float[] {4.0f}, new Shape(1)));
                try (NDList out = predictor.predict(inputs)) {
                    assertEquals(5.0f, out.head().toByteBuffer().getFloat(0), 1e-6f);
                }
            }
            assertTrue(model.etDump().length > 0, "expected non-empty ETDump under mmap_madvise");
        }
    }

    @Test
    void invalidNativeLoadModeThrowsIllegalArgumentException() {
        assertThrows(
                IllegalArgumentException.class,
                () -> EtNative.loadModule(TestSupport.addPtePath(), -1, false, 99));
    }
}
