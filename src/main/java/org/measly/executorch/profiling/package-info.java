/**
 * Supported public profiling API for the DJL ExecuTorch engine.
 *
 * <p>Provides per-model profiling configuration ({@link
 * org.measly.executorch.profiling.EtProfilingConfig}), zero-dependency in-process ETDump FlatBuffer
 * parsing ({@link org.measly.executorch.profiling.EtDumpParser}), structured reports ({@link
 * org.measly.executorch.profiling.EtDumpReport}) with ASCII table and Perfetto/Chrome-Trace export,
 * and debug-buffer tensor inspection.
 *
 * <p>Changes to this package follow semantic versioning alongside {@code
 * org.measly.executorch.engine} and {@code org.measly.executorch.translate}.
 */
package org.measly.executorch.profiling;
