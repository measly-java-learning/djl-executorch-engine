package org.measly.executorch.profiling;

import java.io.IOException;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Zero-dependency parser for ExecuTorch size-prefixed ETDump FlatBuffers ({@code "ED00"}).
 *
 * <p>Schema layout verified against ExecuTorch {@code v1.6.0-1} ({@code ETDUMP_VERSION == 0},
 * upstream commit {@code 4776f71b6f0daa5dfc7d758d5836fc1cc0d40154},
 * {@code devtools/etdump/etdump_schema_flatcc.fbs}):
 *
 * <ul>
 *   <li>{@code ETDump}: 0=version(uint32), 1=run_data([RunData])
 *   <li>{@code RunData}: 0=name(string), 1=bundled_input_index(int32), 2=allocators([Allocator]),
 *       3=events([Event])
 *   <li>{@code Allocator}: 0=name(string)
 *   <li>{@code Event}: 0=profile_event(ProfileEvent), 1=allocation_event(AllocationEvent),
 *       2=debug_event(DebugEvent)
 *   <li>{@code ProfileEvent}: 0=name(string), 1=chain_index(int32), 2=instruction_id(int32),
 *       3=delegate_debug_id_int(int32), 4=delegate_debug_id_str(string),
 *       5=delegate_debug_metadata([ubyte]), 6=start_time(uint64), 7=end_time(uint64)
 *   <li>{@code AllocationEvent}: 0=allocator_id(uint32), 1=allocation_size(uint64)
 *   <li>{@code DebugEvent}: 0=chain_index(int64), 1=instruction_id(int32), 2=debug_entry(Value),
 *       3=delegate_debug_id_int(int32), 4=delegate_debug_id_str(string), 5=name(string)
 *   <li>{@code Value}: 0=val(uint8), 1=tensor(Tensor), 2=tensor_list(TensorList), 3=int_value(Int),
 *       4=float_value(Float), 5=double_value(Double), 6=bool_value(Bool), 7=output(Bool)
 *   <li>{@code Tensor}: 0=scalar_type(int8), 1=sizes([int64]), 2=strides([int64]), 3=offset(int64)
 * </ul>
 */
public final class EtDumpParser {

    /** Supported ETDump schema version ({@code ETDUMP_VERSION} in {@code etdump_flatcc.h}). */
    public static final int SUPPORTED_VERSION = 0;

    private EtDumpParser() {}

    /**
     * Parses an ETDump byte array assuming 1:1 tick-to-nanosecond scaling (standard on Linux).
     *
     * <p>When parsing dumps captured live on macOS or Windows, prefer {@link
     * org.measly.executorch.engine.EtModel#profileReport()} or pass the platform tick ratio from
     * {@code EtNative.ticksToNsRatio()} to {@link #parse(byte[], long, long)}.
     *
     * @param bytes ETDump bytes (empty array returns {@link EtDumpReport#empty()})
     * @return immutable parsed report
     * @throws IllegalArgumentException if the bytes are truncated, malformed, or unsupported
     */
    public static EtDumpReport parse(byte[] bytes) {
        return parse(bytes, 1L, 1L);
    }

    /**
     * Parses an ETDump file from disk assuming 1:1 tick-to-nanosecond scaling.
     *
     * @param etdumpFile path to an {@code .etdump} file
     * @return immutable parsed report
     * @throws IOException if the file cannot be read
     * @throws IllegalArgumentException if the file contents are malformed or unsupported
     */
    public static EtDumpReport parse(Path etdumpFile) throws IOException {
        return parse(Files.readAllBytes(etdumpFile), 1L, 1L);
    }

    /**
     * Parses an ETDump byte array using the supplied platform tick-to-nanosecond conversion factor
     * ({@code nanos = deltaTicks * tickNumerator / tickDenominator}).
     *
     * @param bytes ETDump bytes; null or empty returns {@link EtDumpReport#empty()}
     * @param tickNumerator positive numerator from {@code et_pal_ticks_to_ns_multiplier()}
     * @param tickDenominator positive denominator from {@code et_pal_ticks_to_ns_multiplier()}
     * @return immutable parsed report
     * @throws IllegalArgumentException if the buffer is malformed or the schema version is unsupported
     */
    public static EtDumpReport parse(byte[] bytes, long tickNumerator, long tickDenominator) {
        if (tickNumerator <= 0 || tickDenominator <= 0) {
            throw new IllegalArgumentException(
                    "tick ratio must be positive, got " + tickNumerator + "/" + tickDenominator);
        }
        if (bytes == null || bytes.length == 0) {
            return EtDumpReport.empty();
        }
        if (bytes.length < 12) {
            throw new IllegalArgumentException(
                    "ETDump too short (" + bytes.length + " bytes; minimum header is 12 bytes)");
        }
        ByteBuffer header = ByteBuffer.wrap(bytes, 0, 12).order(ByteOrder.LITTLE_ENDIAN);
        long payloadSize = header.getInt(0) & 0xFFFF_FFFFL;
        if (payloadSize < 8 || payloadSize > bytes.length - 4L) {
            throw new IllegalArgumentException(
                    "ETDump size prefix out of bounds: payloadSize="
                            + payloadSize
                            + " totalBytes="
                            + bytes.length);
        }
        if (bytes[8] != 'E' || bytes[9] != 'D' || bytes[10] != '0' || bytes[11] != '0') {
            throw new IllegalArgumentException(
                    "ETDump missing 'ED00' file identifier at bytes [8..11]");
        }

        int limit = 4 + (int) payloadSize;
        FlatBufferReader r = new FlatBufferReader(bytes, 4, limit);
        int rootPos = r.indirect(4);

        long versionLong = r.getUint32(rootPos, 0, 0L);
        if (versionLong != SUPPORTED_VERSION) {
            throw new IllegalArgumentException(
                    "Unsupported ETDump schema version: "
                            + versionLong
                            + " (supported: "
                            + SUPPORTED_VERSION
                            + ")");
        }

        int[] runDataTables = r.getTableVector(rootPos, 1);
        List<EtEventBlock> blocks = new ArrayList<>(runDataTables.length);
        for (int rdPos : runDataTables) {
            blocks.add(parseRunData(r, rdPos, tickNumerator, tickDenominator));
        }
        return new EtDumpReport((int) versionLong, blocks, bytes);
    }

    private static EtEventBlock parseRunData(
            FlatBufferReader r, int rdPos, long tickNum, long tickDen) {
        String name = r.getString(rdPos, 0);
        int bundledInputIndex = r.getInt(rdPos, 1, -1);

        int[] allocTables = r.getTableVector(rdPos, 2);
        List<String> allocators = new ArrayList<>(allocTables.length);
        for (int aPos : allocTables) {
            String allocName = r.getString(aPos, 0);
            allocators.add(allocName == null ? "" : allocName);
        }

        int[] eventTables = r.getTableVector(rdPos, 3);
        List<EtProfileEvent> profileEvents = new ArrayList<>();
        List<EtAllocationEvent> allocationEvents = new ArrayList<>();
        List<EtDebugEvent> debugEvents = new ArrayList<>();

        for (int evPos : eventTables) {
            int profPos = r.getTable(evPos, 0);
            if (profPos >= 0) {
                profileEvents.add(parseProfileEvent(r, profPos, tickNum, tickDen));
            }
            int allocPos = r.getTable(evPos, 1);
            if (allocPos >= 0) {
                allocationEvents.add(parseAllocationEvent(r, allocPos, allocators));
            }
            int dbgPos = r.getTable(evPos, 2);
            if (dbgPos >= 0) {
                debugEvents.add(parseDebugEvent(r, dbgPos));
            }
        }

        return new EtEventBlock(
                name == null ? "" : name,
                bundledInputIndex,
                allocators,
                profileEvents,
                allocationEvents,
                debugEvents);
    }

    private static EtProfileEvent parseProfileEvent(
            FlatBufferReader r, int pos, long tickNum, long tickDen) {
        String name = r.getString(pos, 0);
        int chainIndex = r.getInt(pos, 1, -1);
        int instructionId = r.getInt(pos, 2, -1);
        int delegateDebugIdInt = r.getInt(pos, 3, -1);
        String delegateDebugIdStr = r.getString(pos, 4);
        byte[] delegateMetadata = r.getByteVector(pos, 5);
        long startTicks = r.getLong(pos, 6, 0L);
        long endTicks = r.getLong(pos, 7, 0L);
        long deltaTicks = Long.compareUnsigned(endTicks, startTicks) >= 0 ? (endTicks - startTicks) : 0L;
        long durationNanos = ticksToNanos(deltaTicks, tickNum, tickDen);
        return new EtProfileEvent(
                name,
                chainIndex,
                instructionId,
                delegateDebugIdInt,
                delegateDebugIdStr,
                delegateMetadata,
                startTicks,
                endTicks,
                durationNanos);
    }

    private static EtAllocationEvent parseAllocationEvent(
            FlatBufferReader r, int pos, List<String> allocators) {
        long allocatorId = r.getUint32(pos, 0, 0L);
        long size = r.getLong(pos, 1, 0L);
        String allocName = "";
        if (allocatorId >= 1 && allocatorId <= allocators.size()) {
            allocName = allocators.get((int) (allocatorId - 1));
        }
        return new EtAllocationEvent(allocatorId, allocName, size);
    }

    private static EtDebugEvent parseDebugEvent(FlatBufferReader r, int pos) {
        long chainIndex = r.getLong(pos, 0, -1L);
        int instructionId = r.getInt(pos, 1, -1);
        int valuePos = r.getTable(pos, 2);
        int delegateDebugIdInt = r.getInt(pos, 3, -1);
        String delegateDebugIdStr = r.getString(pos, 4);
        String name = r.getString(pos, 5);

        boolean programOutput = false;
        List<EtTensorDebugInfo> tensors = new ArrayList<>();
        Long intValue = null;
        Double doubleValue = null;
        Boolean boolValue = null;

        if (valuePos >= 0) {
            int tensorPos = r.getTable(valuePos, 1);
            if (tensorPos >= 0) {
                tensors.add(parseTensor(r, tensorPos));
            }
            int tensorListPos = r.getTable(valuePos, 2);
            if (tensorListPos >= 0) {
                int[] listItems = r.getTableVector(tensorListPos, 0);
                for (int tp : listItems) {
                    tensors.add(parseTensor(r, tp));
                }
            }
            int intPos = r.getTable(valuePos, 3);
            if (intPos >= 0) {
                intValue = r.getLong(intPos, 0, 0L);
            }
            int floatPos = r.getTable(valuePos, 4);
            if (floatPos >= 0) {
                doubleValue = (double) r.getFloat(floatPos, 0, 0.0f);
            }
            int doublePos = r.getTable(valuePos, 5);
            if (doublePos >= 0) {
                doubleValue = r.getDouble(doublePos, 0, 0.0d);
            }
            int boolPos = r.getTable(valuePos, 6);
            if (boolPos >= 0) {
                boolValue = r.getBool(boolPos, 0, false);
            }
            int outputPos = r.getTable(valuePos, 7);
            if (outputPos >= 0) {
                programOutput = r.getBool(outputPos, 0, false);
            }
        }

        return new EtDebugEvent(
                name,
                chainIndex,
                instructionId,
                delegateDebugIdInt,
                delegateDebugIdStr,
                programOutput,
                tensors,
                intValue,
                doubleValue,
                boolValue);
    }

    private static EtTensorDebugInfo parseTensor(FlatBufferReader r, int pos) {
        // FlatBuffers omits fields equal to their schema default (0), so offset==0 (the first
        // tensor in a DataSink) and scalar_type==0 (Byte) are omitted on the wire; absent sink
        // offsets are explicitly serialized as -1.
        byte scalarType = r.getByte(pos, 0, (byte) 0);
        long[] sizes = r.getLongVector(pos, 1);
        long[] strides = r.getLongVector(pos, 2);
        long offset = r.getLong(pos, 3, 0L);
        return new EtTensorDebugInfo(scalarType, sizes, strides, offset);
    }

    /**
     * Overflow-safe unsigned-tick to nanosecond conversion: {@code deltaTicks * num / den}.
     */
    static long ticksToNanos(long deltaTicks, long num, long den) {
        if (deltaTicks == 0L || num == 0L || den == 0L) {
            return 0L;
        }
        if (num == den) {
            return deltaTicks;
        }
        if (deltaTicks > 0 && deltaTicks <= Long.MAX_VALUE / num) {
            return (deltaTicks * num) / den;
        }
        BigInteger unsignedTicks =
                deltaTicks >= 0
                        ? BigInteger.valueOf(deltaTicks)
                        : BigInteger.valueOf(deltaTicks & Long.MAX_VALUE).setBit(63);
        return unsignedTicks
                .multiply(BigInteger.valueOf(num))
                .divide(BigInteger.valueOf(den))
                .longValue();
    }
}
