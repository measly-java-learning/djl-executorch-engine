package org.measly.example;

import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.Batchifier;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import org.measly.executorch.engine.EtEngine;
import org.measly.executorch.engine.EtEngineStats;
import org.measly.executorch.engine.EtModel;
import org.measly.executorch.engine.EtModelStats;
import org.measly.executorch.profiling.EtDumpReport;
import org.measly.executorch.profiling.EtProfilingConfig;

/**
 * Runnable end-to-end profiling example.
 *
 * <p>Defaults to the committed XNNPACK-delegated {@code native/spike/conv.pte} model ({@code
 * [1, 3, 16, 16]}) so it runs immediately from a fresh clone with no export step. Pass a custom
 * {@code .pte} directory, model name, and shape ({@code 1,3,224,224}) to profile an exported model
 * such as {@code mobilenet_v2.pte}.
 *
 * <p>Demonstrates:
 *
 * <ol>
 *   <li>Per-model opt-in via {@link EtProfilingConfig} (bounded static ETDump buffer).
 *   <li>Non-destructive live telemetry via {@link EtEngineStats#snapshot()} before draining.
 *   <li>In-process Java ETDump parsing via {@link EtModel#profileReport()} + {@link
 *       EtDumpReport#formatTable()}.
 *   <li>Exporting both {@code profile.etdump} (for Python {@code Inspector} + ETRecord) and {@code
 *       trace.json} (loadable directly in {@code https://ui.perfetto.dev/}).
 * </ol>
 */
public final class ProfilingExample {

    private ProfilingExample() {}

    public static void main(String[] args) throws Exception {
        if (!EtEngine.devtoolsAvailable()) {
            System.err.println(
                    "ExecuTorch devtools event tracer is not provisioned in this native library.");
            System.exit(1);
        }

        Path modelDir = Paths.get(args.length > 0 ? args[0] : "native/spike");
        String modelName = args.length > 1 ? args[1] : "conv";
        long[] dims = args.length > 2 ? parseShape(args[2]) : new long[] {1, 3, 16, 16};
        int iterations = args.length > 3 ? Integer.parseInt(args[3]) : 5;
        Path outDir = Paths.get("example/build/profile");
        Files.createDirectories(outDir);

        Shape shape = new Shape(dims);
        int elems = (int) shape.size();
        float[] input = new float[elems];
        for (int i = 0; i < elems; i++) {
            input[i] = 0.5f;
        }

        Translator<float[], float[]> translator =
                new Translator<float[], float[]>() {
                    @Override
                    public NDList processInput(TranslatorContext ctx, float[] in) {
                        return new NDList(ctx.getNDManager().create(in, shape));
                    }

                    @Override
                    public float[] processOutput(TranslatorContext ctx, NDList list) {
                        return list.singletonOrThrow().toFloatArray();
                    }

                    @Override
                    public Batchifier getBatchifier() {
                        return null;
                    }
                };

        EtProfilingConfig profiling =
                EtProfilingConfig.builder()
                        .etdumpBufferBytes(262_144L) // bounded 256 KiB static ETDump buffer
                        .build();

        Criteria.Builder<float[], float[]> cb =
                Criteria.builder()
                        .setTypes(float[].class, float[].class)
                        .optEngine(EtEngine.ENGINE_NAME)
                        .optModelPath(modelDir)
                        .optModelName(modelName)
                        .optTranslator(translator);
        profiling.applyTo(cb);

        try (ZooModel<float[], float[]> model = cb.build().loadModel();
                Predictor<float[], float[]> predictor = model.newPredictor()) {
            for (int i = 0; i < iterations; i++) {
                predictor.predict(input);
            }

            // 1. Live non-destructive monitoring snapshot (does NOT drain the ETDump).
            EtModelStats stats =
                    EtEngineStats.snapshot().getModels().stream()
                            .filter(EtModelStats::isProfiling)
                            .findFirst()
                            .orElseThrow();
            System.out.printf(
                    "Live stats before drain: model=%s forwards=%d bufferedEventBlocks=%d trackedOps=%d%n%n",
                    stats.getName(),
                    stats.getForwardCount(),
                    stats.getProfileEventBlocks(),
                    stats.getOperatorTimings().size());

            // 2. Drain and parse the ETDump in-process (no Python required).
            EtModel etModel = (EtModel) model.getWrappedModel();
            EtDumpReport report = etModel.profileReport();
            System.out.println(report.formatTable());

            // 3. Write artifacts for Perfetto UI and ExecuTorch Python Inspector.
            Path etdumpPath = outDir.resolve(modelName + ".etdump");
            Path tracePath = outDir.resolve(modelName + ".trace.json");
            Files.write(etdumpPath, report.rawBytes());
            Files.writeString(tracePath, report.toChromeTraceJson(), StandardCharsets.UTF_8);
            System.out.println("Wrote raw ETDump (for Python Inspector): " + etdumpPath.toAbsolutePath());
            System.out.println("Wrote Chrome Trace (for ui.perfetto.dev): " + tracePath.toAbsolutePath());
        }
    }

    private static long[] parseShape(String csv) {
        String[] parts = csv.split(",");
        long[] dims = new long[parts.length];
        for (int i = 0; i < parts.length; i++) {
            dims[i] = Long.parseLong(parts[i].trim());
        }
        return dims;
    }
}
