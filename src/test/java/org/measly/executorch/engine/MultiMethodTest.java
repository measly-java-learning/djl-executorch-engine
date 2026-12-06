package org.measly.executorch.engine;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.translate.NoopTranslator;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashSet;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import org.measly.executorch.TestSupport;

/** Unit and integration tests for multi-method {@code .pte} models and {@code shareMemoryArenas}. */
class MultiMethodTest {

    @Test
    void resolveMethodNameDefaultsToForwardAndTrimsCustomName() {
        assertEquals("forward", EtMultiMethodOptions.resolveMethodName(null));
        assertEquals("forward", EtMultiMethodOptions.resolveMethodName(Collections.emptyMap()));
        assertEquals(
                "encode",
                EtMultiMethodOptions.resolveMethodName(
                        Collections.singletonMap(EtEngine.METHOD_NAME_OPTION, "  encode  ")));
    }

    @Test
    void resolveMethodNameRejectsEmptyOrBlank() {
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtMultiMethodOptions.resolveMethodName(
                                Collections.singletonMap(EtEngine.METHOD_NAME_OPTION, "")));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtMultiMethodOptions.resolveMethodName(
                                Collections.singletonMap(EtEngine.METHOD_NAME_OPTION, "   ")));
    }

    @Test
    void resolveShareMemoryArenasAcceptsBooleansAndRejectsGarbage() {
        assertFalse(EtMultiMethodOptions.resolveShareMemoryArenas(null));
        assertFalse(EtMultiMethodOptions.resolveShareMemoryArenas(Collections.emptyMap()));
        assertTrue(
                EtMultiMethodOptions.resolveShareMemoryArenas(
                        Collections.singletonMap(EtEngine.SHARE_MEMORY_ARENAS_OPTION, "true")));
        assertTrue(
                EtMultiMethodOptions.resolveShareMemoryArenas(
                        Collections.singletonMap(
                                EtEngine.SHARE_MEMORY_ARENAS_OPTION, "  TRUE  ")));
        assertFalse(
                EtMultiMethodOptions.resolveShareMemoryArenas(
                        Collections.singletonMap(EtEngine.SHARE_MEMORY_ARENAS_OPTION, "false")));
        assertThrows(
                IllegalArgumentException.class,
                () ->
                        EtMultiMethodOptions.resolveShareMemoryArenas(
                                Collections.singletonMap(
                                        EtEngine.SHARE_MEMORY_ARENAS_OPTION, "yes")));
    }

    @Test
    void loadMultiMethodModelAndExecuteBothMethods() throws Exception {
        TestSupport.assumeMultiMethodModelAvailable();
        Map<String, String> options =
                Collections.singletonMap(EtEngine.METHOD_NAME_OPTION, "add_one");

        try (Model rawModel = Model.newInstance("multi_method", EtEngine.ENGINE_NAME)) {
            EtModel model = (EtModel) rawModel;
            model.load(Path.of(TestSupport.multiMethodPtePath()), null, options);

            assertEquals("add_one", model.defaultMethodName());
            Set<String> expectedNames =
                    new LinkedHashSet<>(Arrays.asList("add_one", "weighted_sum"));
            assertEquals(expectedNames, model.methodNames());

            // 1) Standard DJL Predictor runs the configured default method ("add_one").
            try (Predictor<NDList, NDList> predictor =
                            model.newPredictor(new NoopTranslator());
                    NDManager manager = model.getNDManager().newSubManager()) {
                NDList in =
                        new NDList(manager.create(new float[] {1f, 2f, 3f, 4f}, new Shape(4)));
                NDList out = predictor.predict(in);
                assertArrayEquals(new float[] {2f, 3f, 4f, 5f}, out.singletonOrThrow().toFloatArray(), 1e-6f);
            }

            // 2) Eager loadMethod is idempotent and allows executing secondary methods on the same model.
            model.loadMethod("weighted_sum");
            model.loadMethod("weighted_sum");
            model.loadMethod("add_one");

            try (NDManager manager = model.getNDManager().newSubManager()) {
                NDList wsIn =
                        new NDList(
                                manager.create(new float[] {1.5f, -2f}, new Shape(2)),
                                manager.create(new float[] {4f, 5f}, new Shape(2)));
                NDList wsOut = model.forward("weighted_sum", wsIn);
                assertArrayEquals(
                        new float[] {15f, 11f},
                        wsOut.singletonOrThrow().toFloatArray(),
                        1e-6f);

                // Calling the default method by name also works cleanly.
                NDList addIn =
                        new NDList(manager.create(new float[] {10f, 20f, 30f, 40f}, new Shape(4)));
                NDList addOut = model.forward("add_one", addIn);
                assertArrayEquals(
                        new float[] {11f, 21f, 31f, 41f},
                        addOut.singletonOrThrow().toFloatArray(),
                        1e-6f);
            }
        }
    }

    @Test
    void lazyLoadSecondaryMethodAndShareMemoryArenas() throws Exception {
        TestSupport.assumeMultiMethodModelAvailable();
        Map<String, String> options = new HashMap<>();
        options.put(EtEngine.METHOD_NAME_OPTION, "add_one");
        options.put(EtEngine.SHARE_MEMORY_ARENAS_OPTION, "true");

        try (Model rawModel = Model.newInstance("multi_method_shared", EtEngine.ENGINE_NAME)) {
            EtModel model = (EtModel) rawModel;
            model.load(Path.of(TestSupport.multiMethodPtePath()), null, options);

            try (NDManager manager = model.getNDManager().newSubManager()) {
                for (int i = 0; i < 4; i++) {
                    NDList addIn =
                            new NDList(
                                    manager.create(
                                            new float[] {i, i + 1f, i + 2f, i + 3f},
                                            new Shape(4)));
                    NDList addOut = model.forward("add_one", addIn);
                    assertArrayEquals(
                            new float[] {i + 1f, i + 2f, i + 3f, i + 4f},
                            addOut.singletonOrThrow().toFloatArray(),
                            1e-6f);

                    // First iteration lazily loads weighted_sum; subsequent iterations reuse cache.
                    NDList wsIn =
                            new NDList(
                                    manager.create(new float[] {3f, 4f}, new Shape(2)),
                                    manager.create(new float[] {5f, 6f}, new Shape(2)));
                    NDList wsOut = model.forward("weighted_sum", wsIn);
                    assertArrayEquals(
                            new float[] {21f, 26f},
                            wsOut.singletonOrThrow().toFloatArray(),
                            1e-6f);
                }
            }
        }
    }

    @Test
    void missingMethodAndClosedModelErrorContracts() throws Exception {
        TestSupport.assumeMultiMethodModelAvailable();

        // 1) Loading multi_method.pte without methodName defaults to "forward", which is absent.
        try (Model rawModel = Model.newInstance("missing_forward", EtEngine.ENGINE_NAME)) {
            IllegalArgumentException ex =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> rawModel.load(Path.of(TestSupport.multiMethodPtePath())));
            assertTrue(ex.getMessage().contains("add_one"), "should list available methods");
            assertTrue(ex.getMessage().contains("weighted_sum"), "should list available methods");
        }

        // 2) Unknown secondary method, bad input arity, and closed-model calls.
        EtModel closedModel;
        try (Model rawModel = Model.newInstance("multi_errors", EtEngine.ENGINE_NAME)) {
            EtModel model = (EtModel) rawModel;
            closedModel = model;
            model.load(
                    Path.of(TestSupport.multiMethodPtePath()),
                    null,
                    Collections.singletonMap(EtEngine.METHOD_NAME_OPTION, "add_one"));

            IllegalArgumentException ex =
                    assertThrows(
                            IllegalArgumentException.class,
                            () -> model.loadMethod("no_such_method"));
            assertTrue(ex.getMessage().contains("add_one"));
            assertTrue(ex.getMessage().contains("weighted_sum"));

            try (NDManager manager = model.getNDManager().newSubManager()) {
                NDList oneTensor = new NDList(manager.create(new float[] {1f, 2f}, new Shape(2)));
                // weighted_sum expects 2 inputs, not 1.
                assertThrows(
                        IllegalArgumentException.class,
                        () -> model.forward("weighted_sum", oneTensor));
            }
        }

        // After close, loadMethod and forward must throw IllegalStateException.
        assertThrows(IllegalStateException.class, () -> closedModel.loadMethod("weighted_sum"));
        assertThrows(IllegalStateException.class, () -> closedModel.loadMethod("add_one"));
        assertThrows(
                IllegalStateException.class,
                () -> closedModel.forward("add_one", new NDList()));
    }
}
