package org.measly.executorch.profiling;

import java.util.Arrays;

/**
 * Tensor metadata recorded inside an ETDump {@link EtDebugEvent}, including its byte offset into
 * the companion debug buffer or debug file written by {@code DataSinkBase}.
 */
public final class EtTensorDebugInfo {

    private final byte scalarType;
    private final long[] sizes;
    private final long[] strides;
    private final long debugDataOffset;

    public EtTensorDebugInfo(byte scalarType, long[] sizes, long[] strides, long debugDataOffset) {
        this.scalarType = scalarType;
        this.sizes = sizes == null ? new long[0] : Arrays.copyOf(sizes, sizes.length);
        this.strides = strides == null ? new long[0] : Arrays.copyOf(strides, strides.length);
        this.debugDataOffset = debugDataOffset;
    }

    /** @return ExecuTorch {@code ScalarType} byte code (e.g. 6 = Float32) */
    public byte getScalarType() {
        return scalarType;
    }

    public long[] getSizes() {
        return Arrays.copyOf(sizes, sizes.length);
    }

    public long[] getStrides() {
        return Arrays.copyOf(strides, strides.length);
    }

    /** @return byte offset into the companion debug data sink, or {@code -1} when not written */
    public long getDebugDataOffset() {
        return debugDataOffset;
    }

    /** @return total number of elements (product of {@link #getSizes()}, 1 for a 0-D scalar tensor) */
    public long elementCount() {
        long n = 1L;
        for (long d : sizes) {
            if (d < 0) {
                return -1L;
            }
            n = Math.multiplyExact(n, d);
        }
        return n;
    }

    /**
     * Slices this tensor's raw bytes from a captured debug buffer (obtained via {@link
     * org.measly.executorch.engine.EtModel#etDumpDebugBuffer()} or read from a debug file).
     *
     * @param debugBuffer the debug data sink bytes
     * @return a fresh copy of this tensor's raw bytes, or an empty array if no data was written
     * @throws IllegalArgumentException if the tensor's offset/length falls outside {@code debugBuffer}
     */
    public byte[] sliceBytes(byte[] debugBuffer) {
        if (debugDataOffset < 0 || debugBuffer == null) {
            return new byte[0];
        }
        int elemSize = scalarTypeByteSize(scalarType);
        if (elemSize <= 0) {
            throw new IllegalArgumentException(
                    "unsupported ExecuTorch ScalarType code for slicing: " + scalarType);
        }
        long count = elementCount();
        if (count < 0) {
            throw new IllegalArgumentException("tensor has negative dimension");
        }
        long byteLen = Math.multiplyExact(count, elemSize);
        if (debugDataOffset > debugBuffer.length || byteLen > debugBuffer.length - debugDataOffset) {
            throw new IllegalArgumentException(
                    "tensor debug slice ["
                            + debugDataOffset
                            + ", "
                            + (debugDataOffset + byteLen)
                            + ") exceeds debug buffer length "
                            + debugBuffer.length);
        }
        int start = (int) debugDataOffset;
        int len = (int) byteLen;
        return Arrays.copyOfRange(debugBuffer, start, start + len);
    }

    private static int scalarTypeByteSize(byte code) {
        switch (code) {
            case 0: // Byte (uint8)
            case 1: // Char (int8)
            case 11: // Bool
                return 1;
            case 2: // Short (int16)
            case 5: // Half (float16)
            case 15: // BFloat16
                return 2;
            case 3: // Int (int32)
            case 6: // Float (float32)
                return 4;
            case 4: // Long (int64)
            case 7: // Double (float64)
                return 8;
            default:
                return 0;
        }
    }
}
