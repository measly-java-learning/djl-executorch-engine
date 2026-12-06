package org.measly.executorch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import ai.djl.Model;
import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import ai.djl.translate.NoopTranslator;
import java.nio.FloatBuffer;
import java.nio.file.Path;
import org.junit.jupiter.api.Test;
import org.measly.executorch.engine.EtEngine;

/**
 * End-to-end JVM integration test proving {@code quantized_ops_lib} ({@code
 * quantized_decomposed::quantize_per_tensor} / {@code dequantize_per_tensor}) is linked and
 * registered in the shipped native library.
 */
class QuantizedModelIT {

    @Test
    void loadsAndExecutesInt8QdqModel() throws Exception {
        TestSupport.assumeQuantizedModelAvailable();
        try (Model model = Model.newInstance("quantized-add", EtEngine.ENGINE_NAME)) {
            model.load(Path.of(TestSupport.quantizedAddPtePath()));
            try (Predictor<NDList, NDList> predictor = model.newPredictor(new NoopTranslator());
                    NDManager mgr = model.getNDManager().newSubManager()) {
                // Exact multiples of scale=0.25
                NDList in1 =
                        new NDList(
                                mgr.create(new float[] {1.0f, 2.0f, 3.0f, 4.0f}, new Shape(4)),
                                mgr.create(new float[] {0.5f, 1.5f, 2.5f, 3.5f}, new Shape(4)));
                try (NDList out1 = predictor.predict(in1)) {
                    assertEquals(new Shape(4), out1.head().getShape());
                    float[] got = new float[4];
                    FloatBuffer fb = out1.head().toByteBuffer().asFloatBuffer();
                    fb.get(got);
                    assertArrayEquals(new float[] {1.5f, 3.5f, 5.5f, 7.5f}, got, 1e-6f);
                }

                // Non-grid values confirm actual INT8 quantization rounding to the 0.25 step grid
                NDList in2 =
                        new NDList(
                                mgr.create(new float[] {0.1f, 0.4f, -0.3f, 1.1f}, new Shape(4)),
                                mgr.create(new float[] {0.0f, 0.0f, 0.0f, 0.0f}, new Shape(4)));
                try (NDList out2 = predictor.predict(in2)) {
                    float[] got = new float[4];
                    out2.head().toByteBuffer().asFloatBuffer().get(got);
                    assertArrayEquals(new float[] {0.0f, 0.5f, -0.25f, 1.0f}, got, 1e-6f);
                }
            }
        }
    }
}
