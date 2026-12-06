package org.measly.executorch.profiling;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import org.junit.jupiter.api.Test;

class EtDumpParserTest {

    @Test
    void emptyAndNullReturnEmptyReport() {
        EtDumpReport empty = EtDumpParser.parse(new byte[0]);
        assertTrue(empty.isEmpty());
        assertEquals(0, empty.rawBytes().length);
        assertEquals("(empty ETDump report)", empty.formatTable());
        assertTrue(empty.toChromeTraceJson().contains("\"traceEvents\":[]"));
        assertTrue(EtDumpParser.parse((byte[]) null).isEmpty());
    }

    @Test
    void rejectsMalformedTruncatedAndHostileBuffers() {
        // Too short
        assertThrows(IllegalArgumentException.class, () -> EtDumpParser.parse(new byte[4]));

        // Wrong file identifier
        byte[] badMagic = new byte[32];
        ByteBuffer.wrap(badMagic).order(ByteOrder.LITTLE_ENDIAN).putInt(0, 28).putInt(4, 12);
        badMagic[8] = 'X';
        badMagic[9] = 'Y';
        badMagic[10] = 'Z';
        badMagic[11] = '0';
        assertThrows(IllegalArgumentException.class, () -> EtDumpParser.parse(badMagic));

        // Size prefix larger than backing array
        byte[] badLen = new byte[24];
        ByteBuffer.wrap(badLen).order(ByteOrder.LITTLE_ENDIAN).putInt(0, 9999).putInt(4, 8);
        badLen[8] = 'E';
        badLen[9] = 'D';
        badLen[10] = '0';
        badLen[11] = '0';
        assertThrows(IllegalArgumentException.class, () -> EtDumpParser.parse(badLen));

        // Root offset out of bounds
        byte[] badRoot = new byte[24];
        ByteBuffer.wrap(badRoot).order(ByteOrder.LITTLE_ENDIAN).putInt(0, 20).putInt(4, 1000);
        badRoot[8] = 'E';
        badRoot[9] = 'D';
        badRoot[10] = '0';
        badRoot[11] = '0';
        assertThrows(IllegalArgumentException.class, () -> EtDumpParser.parse(badRoot));

        // Non-positive tick ratios
        assertThrows(
                IllegalArgumentException.class, () -> EtDumpParser.parse(new byte[0], 0L, 1L));
        assertThrows(
                IllegalArgumentException.class, () -> EtDumpParser.parse(new byte[0], 1L, -1L));
    }

    @Test
    void ticksToNanosHandlesPlatformRatiosWithoutOverflow() {
        assertEquals(0L, EtDumpParser.ticksToNanos(0L, 125L, 3L));
        assertEquals(12345L, EtDumpParser.ticksToNanos(12345L, 1L, 1L));
        // Apple silicon mach_timebase_info (125 / 3)
        assertEquals(41_666L, EtDumpParser.ticksToNanos(1000L, 125L, 3L));
        // Windows QPC (10MHz -> 1e9 / 1e7 = 100 ns/tick)
        assertEquals(500_000L, EtDumpParser.ticksToNanos(5000L, 1_000_000_000L, 10_000_000L));
        // Large tick delta that would overflow naive (delta * num) in signed 64-bit math
        long bigTicks = 100_000_000_000L;
        assertEquals(
                10_000_000_000_000L,
                EtDumpParser.ticksToNanos(bigTicks, 1_000_000_000L, 10_000_000L));
    }

    @Test
    void tensorDebugInfoSlicesBytesAndChecksBounds() {
        byte[] debugBuf = new byte[128];
        ByteBuffer.wrap(debugBuf, 64, 4).order(ByteOrder.LITTLE_ENDIAN).putFloat(5.0f);
        EtTensorDebugInfo info =
                new EtTensorDebugInfo((byte) 6, new long[] {1}, new long[] {1}, 64L);
        assertEquals(1L, info.elementCount());
        byte[] slice = info.sliceBytes(debugBuf);
        assertEquals(4, slice.length);
        assertEquals(5.0f, ByteBuffer.wrap(slice).order(ByteOrder.LITTLE_ENDIAN).getFloat(), 1e-6f);

        // Out-of-bounds offset rejected cleanly
        EtTensorDebugInfo oob =
                new EtTensorDebugInfo((byte) 6, new long[] {10}, new long[] {1}, 120L);
        assertThrows(IllegalArgumentException.class, () -> oob.sliceBytes(debugBuf));

        // Negative offset yields empty array
        EtTensorDebugInfo absent =
                new EtTensorDebugInfo((byte) 6, new long[] {1}, new long[] {1}, -1L);
        assertArrayEquals(new byte[0], absent.sliceBytes(debugBuf));
    }
}
