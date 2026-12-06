package org.measly.executorch.profiling;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;

/**
 * Zero-dependency, strictly bounds-checked FlatBuffers binary reader.
 *
 * <p>All offsets, vtable slots, strings, and vectors are validated against {@code [base, limit)}
 * before reading so truncated, corrupt, or adversarial ETDump bytes always fail with {@link
 * IllegalArgumentException} rather than {@link IndexOutOfBoundsException} or {@link
 * OutOfMemoryError}.
 */
final class FlatBufferReader {

    private final byte[] bytes;
    private final ByteBuffer buf;
    private final int base;
    private final int limit;

    FlatBufferReader(byte[] bytes, int base, int limit) {
        if (bytes == null || base < 0 || limit < base || limit > bytes.length) {
            throw new IllegalArgumentException("invalid FlatBuffer bounds");
        }
        this.bytes = bytes;
        this.buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        this.base = base;
        this.limit = limit;
    }

    int base() {
        return base;
    }

    int limit() {
        return limit;
    }

    private void checkRange(int pos, int len) {
        if (len < 0 || pos < base || pos > limit - len) {
            throw new IllegalArgumentException(
                    "FlatBuffer read out of bounds: pos="
                            + pos
                            + " len="
                            + len
                            + " range=["
                            + base
                            + ", "
                            + limit
                            + ")");
        }
    }

    byte i8(int pos) {
        checkRange(pos, 1);
        return buf.get(pos);
    }

    int u16(int pos) {
        checkRange(pos, 2);
        return buf.getShort(pos) & 0xFFFF;
    }

    int i32(int pos) {
        checkRange(pos, 4);
        return buf.getInt(pos);
    }

    long u32(int pos) {
        checkRange(pos, 4);
        return buf.getInt(pos) & 0xFFFF_FFFFL;
    }

    long i64(int pos) {
        checkRange(pos, 8);
        return buf.getLong(pos);
    }

    float f32(int pos) {
        checkRange(pos, 4);
        return buf.getFloat(pos);
    }

    double f64(int pos) {
        checkRange(pos, 8);
        return buf.getDouble(pos);
    }

    /** Resolves an unsigned 32-bit relative offset ({@code uoffset_t}) stored at {@code pos}. */
    int indirect(int pos) {
        long rel = u32(pos);
        long target = (long) pos + rel;
        if (target < base || target > limit) {
            throw new IllegalArgumentException(
                    "FlatBuffer indirect offset out of bounds: pos=" + pos + " rel=" + rel);
        }
        return (int) target;
    }

    /**
     * Returns the absolute byte position of field {@code fieldId} (0-based) within the table at
     * {@code tablePos}, or {@code -1} if the field is absent.
     */
    int fieldPos(int tablePos, int fieldId) {
        if (fieldId < 0) {
            throw new IllegalArgumentException("negative fieldId: " + fieldId);
        }
        int soffset = i32(tablePos);
        long vtableLong = (long) tablePos - (long) soffset;
        if (vtableLong < base || vtableLong > limit - 4) {
            throw new IllegalArgumentException(
                    "FlatBuffer vtable out of bounds: tablePos=" + tablePos + " soffset=" + soffset);
        }
        int vtablePos = (int) vtableLong;
        int vtableSize = u16(vtablePos);
        if (vtableSize < 4 || (vtableSize & 1) != 0 || vtablePos > limit - vtableSize) {
            throw new IllegalArgumentException("FlatBuffer invalid vtableSize: " + vtableSize);
        }
        int slot = 4 + fieldId * 2;
        if (slot + 2 > vtableSize) {
            return -1;
        }
        int fieldOff = u16(vtablePos + slot);
        if (fieldOff == 0) {
            return -1;
        }
        long abs = (long) tablePos + (long) fieldOff;
        if (abs < base || abs >= limit) {
            throw new IllegalArgumentException(
                    "FlatBuffer field offset out of bounds: tablePos="
                            + tablePos
                            + " fieldOff="
                            + fieldOff);
        }
        return (int) abs;
    }

    byte getByte(int tablePos, int fieldId, byte defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : i8(p);
    }

    boolean getBool(int tablePos, int fieldId, boolean defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : i8(p) != 0;
    }

    int getInt(int tablePos, int fieldId, int defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : i32(p);
    }

    long getUint32(int tablePos, int fieldId, long defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : u32(p);
    }

    long getLong(int tablePos, int fieldId, long defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : i64(p);
    }

    float getFloat(int tablePos, int fieldId, float defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : f32(p);
    }

    double getDouble(int tablePos, int fieldId, double defaultVal) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? defaultVal : f64(p);
    }

    /** Returns the absolute position of a nested table field, or {@code -1} if absent. */
    int getTable(int tablePos, int fieldId) {
        int p = fieldPos(tablePos, fieldId);
        return p < 0 ? -1 : indirect(p);
    }

    /** Returns the UTF-8 string for a string field, or {@code null} if absent. */
    String getString(int tablePos, int fieldId) {
        int p = fieldPos(tablePos, fieldId);
        if (p < 0) {
            return null;
        }
        int strPos = indirect(p);
        long len = u32(strPos);
        if (len > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("FlatBuffer string length exceeds int: " + len);
        }
        int ilen = (int) len;
        checkRange(strPos + 4, ilen);
        return new String(bytes, strPos + 4, ilen, StandardCharsets.UTF_8);
    }

    /** Returns a copy of a {@code [ubyte]} vector field, or {@code null} if absent. */
    byte[] getByteVector(int tablePos, int fieldId) {
        int p = fieldPos(tablePos, fieldId);
        if (p < 0) {
            return null;
        }
        int vecPos = indirect(p);
        long len = u32(vecPos);
        if (len > limit - (vecPos + 4L)) {
            throw new IllegalArgumentException("FlatBuffer byte vector out of bounds: len=" + len);
        }
        int ilen = (int) len;
        byte[] out = new byte[ilen];
        System.arraycopy(bytes, vecPos + 4, out, 0, ilen);
        return out;
    }

    /** Returns a copy of an {@code [int64]} vector field, or empty array if absent. */
    long[] getLongVector(int tablePos, int fieldId) {
        int p = fieldPos(tablePos, fieldId);
        if (p < 0) {
            return new long[0];
        }
        int vecPos = indirect(p);
        long len = u32(vecPos);
        if (len > (limit - (vecPos + 4L)) / 8L) {
            throw new IllegalArgumentException("FlatBuffer long vector out of bounds: len=" + len);
        }
        int ilen = (int) len;
        long[] out = new long[ilen];
        int dataPos = vecPos + 4;
        for (int i = 0; i < ilen; i++) {
            out[i] = i64(dataPos + i * 8);
        }
        return out;
    }

    /**
     * Resolves a vector-of-tables field into an array of absolute table positions (empty if
     * absent).
     */
    int[] getTableVector(int tablePos, int fieldId) {
        int p = fieldPos(tablePos, fieldId);
        if (p < 0) {
            return new int[0];
        }
        int vecPos = indirect(p);
        long len = u32(vecPos);
        if (len > (limit - (vecPos + 4L)) / 4L) {
            throw new IllegalArgumentException("FlatBuffer table vector out of bounds: len=" + len);
        }
        int ilen = (int) len;
        int[] out = new int[ilen];
        int dataPos = vecPos + 4;
        for (int i = 0; i < ilen; i++) {
            out[i] = indirect(dataPos + i * 4);
        }
        return out;
    }
}
