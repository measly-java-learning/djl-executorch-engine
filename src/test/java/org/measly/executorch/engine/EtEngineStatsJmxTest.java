package org.measly.executorch.engine;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import ai.djl.Model;
import ai.djl.ndarray.NDList;
import ai.djl.ndarray.NDManager;
import ai.djl.ndarray.types.Shape;
import java.lang.management.ManagementFactory;
import java.nio.file.Paths;
import java.util.Map;
import javax.management.MBeanServer;
import javax.management.ObjectName;
import javax.management.openmbean.CompositeData;
import org.measly.executorch.TestSupport;
import org.junit.jupiter.api.Test;

class EtEngineStatsJmxTest {

    private static ObjectName name() throws Exception {
        return new ObjectName(EtEngineStats.OBJECT_NAME);
    }

    @Test
    void registersAndExposesTheSnapshotAsCompositeData() throws Exception {
        TestSupport.assumeNativeLibraryAvailable();
        EtEngineStats.registerMBean();
        try {
            MBeanServer server = ManagementFactory.getPlatformMBeanServer();
            assertTrue(server.isRegistered(name()));
            // An MXBean converts the value type automatically; if EtStatsSnapshot is not a
            // conforming bean this throws instead of returning CompositeData.
            Object value = server.getAttribute(name(), "Snapshot");
            assertNotNull(value);
            CompositeData data = (CompositeData) value;
            assertEquals("1.6.0", data.get("executorchVersion"));
            assertNotNull(data.get("models"));
            // The MXBean surface is derived from the getters by reflection, so a new field reaches
            // JMX only if its getter is bean-conforming. Asserting the key is present catches a
            // getter that snapshot() populates but JMX silently drops.
            assertNotNull(
                    data.get("xnnpackWorkspaceBytes"),
                    "the workspace figure must survive the CompositeData conversion");
        } finally {
            EtEngineStats.unregisterMBean();
        }
    }

    @Test
    void registrationIsIdempotent() throws Exception {
        TestSupport.assumeNativeLibraryAvailable();
        EtEngineStats.registerMBean();
        try {
            // A second call must not throw InstanceAlreadyExistsException out to the caller.
            assertDoesNotThrow(EtEngineStats::registerMBean);
            assertTrue(ManagementFactory.getPlatformMBeanServer().isRegistered(name()));
        } finally {
            EtEngineStats.unregisterMBean();
        }
    }

    @Test
    void unregisterIsSafeWhenNotRegistered() {
        assertDoesNotThrow(EtEngineStats::unregisterMBean);
        assertDoesNotThrow(EtEngineStats::unregisterMBean);
    }

    @Test
    void exposesProfiledModelTelemetryAndOperatorTimingsAsCompositeData() throws Exception {
        TestSupport.assumeNativeAvailable();
        assumeTrue(EtEngine.devtoolsAvailable(), "devtools not provisioned here");

        EtEngineStats.registerMBean();
        try (Model model = Model.newInstance("jmx-profiled-conv", "ExecuTorch")) {
            model.load(
                    Paths.get("native/spike"),
                    "conv",
                    Map.of(EtEngine.PROFILING_OPTION, "true"));
            try (NDManager manager = NDManager.newBaseManager("ExecuTorch");
                    NDList inputs = new NDList(manager.ones(new Shape(1, 3, 16, 16)));
                    NDList outputs = model.getBlock().forward(null, inputs, false)) {
                assertNotNull(outputs);
            }

            MBeanServer server = ManagementFactory.getPlatformMBeanServer();
            CompositeData snapshot = (CompositeData) server.getAttribute(name(), "Snapshot");
            CompositeData[] models = (CompositeData[]) snapshot.get("models");
            assertNotNull(models);

            CompositeData target = null;
            for (CompositeData m : models) {
                if ("jmx-profiled-conv".equals(m.get("name"))) {
                    target = m;
                    break;
                }
            }
            assertNotNull(target, "profiled model must appear in JMX snapshot");
            assertEquals(Boolean.TRUE, target.get("profiling"));
            assertTrue(((Long) target.get("profileEventBlocks")) >= 1L);
            assertEquals(-1L, target.get("profileDebugBufferUsedBytes"));
            CompositeData[] ops = (CompositeData[]) target.get("operatorTimings");
            assertNotNull(ops);
            assertTrue(ops.length > 0, "expected operatorTimings CompositeData entries");
            assertNotNull(ops[0].get("name"));
            assertNotNull(ops[0].get("delegate"));
            assertTrue(((Long) ops[0].get("callCount")) >= 1L);
        } finally {
            EtEngineStats.unregisterMBean();
        }
    }
}
