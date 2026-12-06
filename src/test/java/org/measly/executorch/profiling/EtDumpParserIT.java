package org.measly.executorch.profiling;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import ai.djl.inference.Predictor;
import ai.djl.ndarray.NDArray;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.types.Shape;
import ai.djl.repository.zoo.Criteria;
import ai.djl.repository.zoo.ZooModel;
import ai.djl.translate.Batchifier;
import ai.djl.translate.Translator;
import ai.djl.translate.TranslatorContext;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.measly.executorch.AddTranslator;
import org.measly.executorch.TestSupport;
import org.measly.executorch.engine.EtEngine;
import org.measly.executorch.engine.EtModel;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * Live round-trip integration tests for {@link EtDumpParser}, {@link EtDumpReport}, bounded static
 * ETDump buffers, in-memory &amp; file debug sinks, and XNNPACK delegate profiling against the
 * pinned ExecuTorch 1.6.0 runtime.
 */
class EtDumpParserIT {

    private static final Logger logger = LoggerFactory.getLogger(EtDumpParserIT.class);

    private static Criteria<float[], Float> addCriteria(EtProfilingConfig config) {
        Criteria.Builder<float[], Float> b =
                Criteria.builder()
                        .setTypes(float[].class, Float.class)
                        .optEngine("ExecuTorch")
                        .optModelPath(Paths.get("native/spike"))
                        .optModelName("add")
                        .optTranslator(new AddTranslator());
        config.applyTo(b);
        return b.build();
    }

    @Test
    void parsesLiveEtDumpAndFormatsTableAndChromeTrace(@TempDir Path tmpDir) throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        try (ZooModel<float[], Float> model =
                        addCriteria(EtProfilingConfig.builder().build()).loadModel();
                Predictor<float[], Float> predictor = model.newPredictor()) {
            EtModel etModel = (EtModel) model.getWrappedModel();
            assertTrue(etModel.profileReport().isEmpty(), "empty before first forward");

            for (int i = 0; i < 3; i++) {
                assertEquals(5f, predictor.predict(new float[] {2f, 3f}), 1e-6f);
            }
            EtDumpReport report = etModel.profileReport();
            assertFalse(report.isEmpty());
            assertEquals(EtDumpParser.SUPPORTED_VERSION, report.getVersion());
            assertTrue(
                    report.getEventBlocks().size() >= 3,
                    "expected >= 3 event blocks, got " + report.getEventBlocks().size());

            List<EtOpSummary> ops = report.summarizeByOperator();
            assertFalse(ops.isEmpty(), "expected parsed profile events");
            for (EtOpSummary op : ops) {
                assertFalse(op.getName().isEmpty());
                assertTrue(op.getCallCount() >= 1);
                assertTrue(op.getTotalNanos() >= op.getMaxNanos());
                assertTrue(op.getMaxNanos() >= op.getMinNanos());
            }

            String table = report.formatTable();
            logger.info("EtDumpParserIT add.pte table:\n{}", table);
            assertTrue(table.contains("Operator"));
            assertTrue(table.contains("ETDump v0"));

            String traceJson = report.toChromeTraceJson();
            assertTrue(traceJson.startsWith("{\"displayTimeUnit\":\"ms\",\"traceEvents\":["));
            assertTrue(traceJson.endsWith("]}"));
            assertTrue(traceJson.contains("\"ph\":\"X\""));

            // Round-trip from disk file
            Path etdumpFile = tmpDir.resolve("add.etdump");
            Files.write(etdumpFile, report.rawBytes());
            EtDumpReport fromDisk = EtDumpParser.parse(etdumpFile);
            assertEquals(report.getEventBlocks().size(), fromDisk.getEventBlocks().size());
            assertEquals(ops.size(), fromDisk.summarizeByOperator().size());
        }
    }

    @Test
    void boundedStaticBufferDrainsAndReParsesCleanly() throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        EtProfilingConfig cfg = EtProfilingConfig.builder().etdumpBufferBytes(262_144L).build();
        try (ZooModel<float[], Float> model = addCriteria(cfg).loadModel();
                Predictor<float[], Float> predictor = model.newPredictor()) {
            EtModel etModel = (EtModel) model.getWrappedModel();
            for (int i = 0; i < 4; i++) {
                assertEquals(5f, predictor.predict(new float[] {2f, 3f}), 1e-6f);
            }
            EtDumpReport first = etModel.profileReport();
            assertTrue(first.getEventBlocks().size() >= 4);

            // Next forward after pull starts fresh in the same bounded static buffer.
            assertEquals(5f, predictor.predict(new float[] {2f, 3f}), 1e-6f);
            EtDumpReport second = etModel.profileReport();
            assertFalse(second.isEmpty());
            assertTrue(
                    second.getEventBlocks().size() < first.getEventBlocks().size(),
                    "static buffer must drain cleanly on pull");
        }
    }

    @Test
    void memoryDebugBufferCapturesExactProgramOutputFloat() throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        EtProfilingConfig cfg =
                EtProfilingConfig.builder()
                        .debugLogLevel(EtDebugLogLevel.PROGRAM_OUTPUTS)
                        .memoryDebugBuffer(65_536L)
                        .build();
        try (ZooModel<float[], Float> model = addCriteria(cfg).loadModel();
                Predictor<float[], Float> predictor = model.newPredictor()) {
            EtModel etModel = (EtModel) model.getWrappedModel();
            assertEquals(5f, predictor.predict(new float[] {2f, 3f}), 1e-6f);

            EtDumpReport report = etModel.profileReport();
            byte[] debugBuf = etModel.etDumpDebugBuffer();
            assertTrue(debugBuf.length > 0, "expected captured debug bytes");

            boolean foundExactOutput = false;
            for (EtEventBlock block : report.getEventBlocks()) {
                for (EtDebugEvent dbg : block.getDebugEvents()) {
                    if (dbg.isProgramOutput() && !dbg.getTensors().isEmpty()) {
                        EtTensorDebugInfo t = dbg.getTensors().get(0);
                        assertEquals((byte) 6, t.getScalarType(), "expected Float32 output");
                        byte[] raw = t.sliceBytes(debugBuf);
                        assertEquals(4, raw.length);
                        float value = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).getFloat();
                        assertEquals(5.0f, value, 1e-6f);
                        foundExactOutput = true;
                    }
                }
            }
            assertTrue(foundExactOutput, "expected a program-output tensor debug event with 5.0f");
        }
    }

    @Test
    void fileDebugSinkStreamsIntermediateAndProgramOutputsToDisk(@TempDir Path tmpDir)
            throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        Path debugFile = tmpDir.resolve("add_debug.bin");
        EtProfilingConfig cfg =
                EtProfilingConfig.builder()
                        .debugLogLevel(EtDebugLogLevel.INTERMEDIATE_OUTPUTS)
                        .fileDebugSink(debugFile, 1_048_576L)
                        .build();
        try (ZooModel<float[], Float> model = addCriteria(cfg).loadModel();
                Predictor<float[], Float> predictor = model.newPredictor()) {
            EtModel etModel = (EtModel) model.getWrappedModel();
            assertEquals(5f, predictor.predict(new float[] {2f, 3f}), 1e-6f);

            EtDumpReport report = etModel.profileReport();
            assertEquals(0, etModel.etDumpDebugBuffer().length, "file sink uses disk, not memory buffer");
            assertTrue(Files.exists(debugFile));
            byte[] fileBytes = Files.readAllBytes(debugFile);
            assertTrue(fileBytes.length > 0);

            boolean matched = false;
            for (EtEventBlock block : report.getEventBlocks()) {
                for (EtDebugEvent dbg : block.getDebugEvents()) {
                    if (dbg.isProgramOutput() && !dbg.getTensors().isEmpty()) {
                        byte[] raw = dbg.getTensors().get(0).sliceBytes(fileBytes);
                        float value = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).getFloat();
                        assertEquals(5.0f, value, 1e-6f);
                        matched = true;
                    }
                }
            }
            assertTrue(matched, "expected program output readable from file debug sink");
        }
    }

    @Test
    void xnnpackDelegatedConvModelParsesDelegateAndOpEvents() throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        Translator<float[], float[]> convTranslator =
                new Translator<float[], float[]>() {
                    @Override
                    public NDList processInput(TranslatorContext ctx, float[] input) {
                        return new NDList(ctx.getNDManager().create(input, new Shape(1, 3, 16, 16)));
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

        Criteria.Builder<float[], float[]> cb =
                Criteria.builder()
                        .setTypes(float[].class, float[].class)
                        .optEngine("ExecuTorch")
                        .optModelPath(Paths.get("native/spike"))
                        .optModelName("conv")
                        .optTranslator(convTranslator);
        EtProfilingConfig.builder().build().applyTo(cb);

        try (ZooModel<float[], float[]> model = cb.build().loadModel();
                Predictor<float[], float[]> predictor = model.newPredictor()) {
            float[] input = new float[1 * 3 * 16 * 16];
            predictor.predict(input);
            predictor.predict(input);
            EtDumpReport report = ((EtModel) model.getWrappedModel()).profileReport();
            assertFalse(report.isEmpty());
            List<EtOpSummary> ops = report.summarizeByOperator();
            assertFalse(ops.isEmpty());
            logger.info("EtDumpParserIT conv.pte table:\n{}", report.formatTable());
        }
    }
}
