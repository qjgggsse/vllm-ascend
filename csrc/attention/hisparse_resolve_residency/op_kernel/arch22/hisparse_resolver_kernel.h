// SPDX-License-Identifier: Apache-2.0
// arch22 implementation of the Core HiSparse request-union ABI. Like the A5
// resolver, one request leader owns all state mutations for its query group.
// Use UB hash/tag storage and explicit scalar/MTE ordering, not A5 SIMT APIs.
//
// Migrated from the former standalone csrc/hisparse directory: the kernels are
// now compiled as standard aclnn ops (op_host + op_kernel). The entry points
// live in the op_kernel .cpp files; this header only carries the shared
// Resolver implementation. The adapter accumulates per-request counts
// using INT64 tensor operations to preserve carry between counter words.
#pragma once

#include "kernel_operator.h"
#include <cstdint>

struct HiSparseArch22Descriptor {
    uint64_t pointers[20];
    uint64_t geometry[26];
};

namespace {
using namespace AscendC;
constexpr int32_t kHit = int32_t(0x80000000U);
constexpr int32_t kMiss = 0x40000000;
constexpr int32_t kSlotMask = 0xFFFF;
constexpr int32_t kTile = 256;
constexpr int32_t kMaxResidentColumns = 1024;

template <typename T>
__aicore__ inline T Read(uint64_t address, int64_t index = 0)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    return tensor.GetValue(index);
}

template <HardEvent event>
__aicore__ inline void Sync()
{
    event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
    SetFlag<event>(id);
    WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Store(uint64_t address, int64_t offset, LocalTensor<T> data, uint32_t count)
{
    if (!address || !count) return;
    GlobalTensor<T> destination;
    destination.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(address));
    Sync<HardEvent::S_MTE3>();
    DataCopyPad(destination[offset], data, DataCopyExtParams{1, count * uint32_t(sizeof(T)), 0, 0, 0});
    // Scratch is reused immediately, including for sub-32-byte count writes.
    Sync<HardEvent::MTE3_S>();
}

class Resolver {
public:
    __aicore__ inline Resolver(const HiSparseArch22Descriptor &descriptor, TPipe &pipe) : d(descriptor)
    {
        rows = d.geometry[0];
        topk = d.geometry[1];
        hot = d.geometry[2];
        hashSize = d.geometry[22];
        pipe.InitBuffer(keysBuffer, hashSize * sizeof(int32_t));
        pipe.InitBuffer(valuesBuffer, hashSize * sizeof(int32_t));
        pipe.InitBuffer(tagsBuffer, hot * sizeof(int32_t));
        pipe.InitBuffer(orderBuffer, hot * sizeof(int32_t));
        pipe.InitBuffer(ioBuffer, 2 * kTile * sizeof(int32_t));
        keys = keysBuffer.Get<int32_t>();
        values = valuesBuffer.Get<int32_t>();
        tags = tagsBuffer.Get<int32_t>();
        order = orderBuffer.Get<int32_t>();
        io = ioBuffer.Get<int32_t>();
    }

    __aicore__ inline int32_t Request(int32_t row) const
    {
        return d.pointers[1] ? Read<int32_t>(d.pointers[1], row) : row;
    }

    // Page tables repeat one entry across geometry[10]/[14] consecutive
    // tokens and the block table across geometry[16] slots, so the last
    // valid entry is cached to drop the dependent GM scalar loads that
    // dominate the fallback path. No in-kernel writer mutates these tables,
    // and request/state stay fixed for the whole group, so the cache is
    // stable between resets at construction time.
    __aicore__ inline void Translate(int32_t token, int32_t &host, int32_t &device)
    {
        host = token;
        device = -1;
        if (d.pointers[3]) {
            const uint64_t reqTable = d.pointers[3];
            const uint64_t stateTable = d.pointers[4];
            const int64_t reqStride = d.geometry[9];
            const int64_t stateStride = d.geometry[13];
            const int32_t tokenSpan = d.geometry[10];
            const int32_t residentSpan = d.geometry[14];
            int32_t col = token >= 0 ? token / tokenSpan : -1;
            bool valid = token >= 0 && request >= 0 && request < d.geometry[7] && col < d.geometry[8];
            if (valid) {
                int32_t page;
                if (col == reqCol) {
                    page = reqPage;
                } else {
                    page = Read<int32_t>(reqTable, int64_t(request) * reqStride + col);
                    reqCol = col;
                    reqPage = page;
                }
                host = page > 0 ? page * tokenSpan + token % tokenSpan : -1;
            } else {
                host = -1;
            }
            if (stateTable) {
                col = token >= 0 ? token / residentSpan : -1;
                valid = token >= 0 && state >= 0 && state < d.geometry[11] && col < d.geometry[12];
                if (valid) {
                    int32_t resident;
                    if (col == stCol) {
                        resident = stPage;
                    } else {
                        resident = Read<int32_t>(stateTable, int64_t(state) * stateStride + col);
                        stCol = col;
                        stPage = resident;
                    }
                    device = resident >= 0 && resident != d.geometry[15]
                        ? resident * residentSpan + token % residentSpan : -1;
                }
            }
        }
        if (host < 0 || host >= d.geometry[3]) host = -1;
    }

    __aicore__ inline int32_t Lookup(int32_t host, bool insert = false, int32_t position = 0)
    {
        const int32_t size = hashSize;
        uint32_t mixed = uint32_t(host) * 2654435761U;
        int32_t h = uint64_t(mixed) * uint32_t(size) >> 32;
        for (int32_t probe = 0; probe < size; ++probe) {
            int32_t key = keys.GetValue(h);
            if (key == host) return h;
            if (key == -1) {
                if (!insert) return -1;
                keys.SetValue(h, host);
                values.SetValue(h, position);
                ++misses;
                return h;
            }
            if (++h == size) h = 0;
        }
        return -1;
    }

    __aicore__ inline int32_t Physical(int32_t slot)
    {
        const int32_t blockSpan = d.geometry[16];
        const int32_t col = slot / blockSpan;
        int32_t block;
        if (col == blkCol) {
            block = blkPage;
        } else {
            block = Read<int32_t>(d.pointers[5], int64_t(request) * d.geometry[17] + col);
            blkCol = col;
            blkPage = block;
        }
        return block * blockSpan + slot % blockSpan;
    }

    __aicore__ inline void Scalar(uint64_t address, int64_t index, int32_t value)
    {
        io.SetValue(0, value);
        Store(address, index, io, 1);
    }

    __aicore__ inline bool PublishResident(bool allowMixed = false, bool translateOnly = false)
    {
        // Reuse the union scratch before constructing any hash/LRU state.
        // Restrict geometry so all vector integer/fp32 conversions are exact;
        // the general union path retains the full ABI outside this fast path.
        const int32_t cols = d.geometry[8];
        if (!d.pointers[3] || !d.pointers[4] || request < 0 || request >= d.geometry[7] ||
            state >= d.geometry[11] || cols <= 0 || cols > kMaxResidentColumns || cols != d.geometry[12] ||
            cols > hashSize || hot < 3072 || topk < kTile || topk > 2048 || topk % kTile ||
            d.geometry[10] != 128 || d.geometry[14] != 128 || d.geometry[16] != 128) return false;
        GlobalTensor<int32_t> source, resident, logical;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        DataCopyPad(keys, source[int64_t(request) * d.geometry[9]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(values, resident[int64_t(state) * d.geometry[13]],
                    DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        bool hasCold = false;
        auto coldPages = tags[kMaxResidentColumns].ReinterpretCast<float>();
        for (int32_t col = 0; col < cols; ++col) {
            int32_t hostPage = keys.GetValue(col), devicePage = values.GetValue(col);
            int64_t host = int64_t(hostPage) * 128;
            if (hostPage <= 0 || host >= int64_t(d.geometry[3])) host = -128;
            else if (host + 127 >= int64_t(d.geometry[3])) return false;
            int64_t device = devicePage >= 0 && devicePage != int64_t(d.geometry[15])
                ? int64_t(devicePage) * 128 : -128;
            const bool cold = host >= 0 && device < 0;
            if (cold && !allowMixed) return false;
            hasCold |= cold;
            if (allowMixed) coldPages.SetValue(col, cold ? 1.0f : 0.0f);
            int64_t mapped = device < 0 ? -128 : int64_t(devicePage) * d.geometry[19];
            if (device > INT32_MAX - 127 || mapped > INT32_MAX - 127) return false;
            if (d.geometry[23] && mapped >= 0) {
                if (mapped >= int64_t(d.geometry[23])) mapped = -128;
                else if (mapped + 127 >= int64_t(d.geometry[23])) return false;
            }
            keys.SetValue(col, int32_t(host));
            values.SetValue(col, int32_t(device));
            tags.SetValue(col, int32_t(mapped));
        }
        auto token = order;
        auto safe = order[kTile];
        auto column = order[2 * kTile];
        auto offset = order[3 * kTile];
        auto result = order[4 * kTile];
        auto floats = order[5 * kTile].ReinterpretCast<float>();
        auto lower = order[6 * kTile];
        auto upper = order[7 * kTile];
        auto zeros = order[8 * kTile];
        auto mask = order[9 * kTile].ReinterpretCast<uint8_t>();
        auto tokenMask = order[9 * kTile + kTile / 4].ReinterpretCast<uint8_t>();
        Sync<HardEvent::S_V>();
        Duplicate(lower, int32_t(-1), kTile);
        Duplicate(upper, cols * 128 - 1, kTile);
        Duplicate(zeros, int32_t(0), kTile);
        PipeBarrier<PIPE_V>();
        const bool compact = d.geometry[23] != 0;
        if (hasCold && !translateOnly) {
            // Only the request leader enters this path. Prove every live row
            // before publishing anything: a later row may require Hot/LRU
            // mutation and the fallback then owns the entire request output.
            for (int32_t row = first; row < end; ++row) {
                for (int32_t base = 0; base < topk; base += kTile) {
                    DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                                DataCopyExtParams{1, uint32_t(kTile * 4), 0, 0, 0},
                                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                    Sync<HardEvent::MTE2_V>();
                    Max(safe, token, zeros, kTile);
                    PipeBarrier<PIPE_V>();
                    Min(safe, safe, upper, kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), kTile);
                    PipeBarrier<PIPE_V>();
                    ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
                    PipeBarrier<PIPE_V>();
                    Cast(floats, token, RoundMode::CAST_NONE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GE, kTile);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                        mask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Gather(floats, coldPages, column.ReinterpretCast<uint32_t>(), 0, uint32_t(kTile));
                    PipeBarrier<PIPE_V>();
                    CompareScalar(mask, floats, 0.0f, CMPMODE::GT, kTile);
                    PipeBarrier<PIPE_V>();
                    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                        tokenMask.ReinterpretCast<uint16_t>(), kTile / 16);
                    PipeBarrier<PIPE_V>();
                    Sync<HardEvent::V_S>();
                    auto words = mask.ReinterpretCast<uint32_t>();
                    for (int32_t word = 0; word < kTile / 32; ++word) {
                        if (words.GetValue(word)) return false;
                    }
                    Sync<HardEvent::V_MTE2>();
                }
            }
        }
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                            DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                // Clamp the Gather address before accessing UB. Original
                // int32 tokens are used only for validity, never as offsets.
                Max(safe, token, zeros, n);
                PipeBarrier<PIPE_V>();
                Min(safe, safe, upper, n);
                PipeBarrier<PIPE_V>();
                ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                Sub(offset, safe, offset, n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), n);
                PipeBarrier<PIPE_V>();
                // Casting the original token can round large int32 values,
                // but preserves both comparisons against [0, cols*128).
                Cast(floats, token, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
                    mask.ReinterpretCast<uint16_t>(), n / 16);
                PipeBarrier<PIPE_V>();
                for (int32_t kind = 0; kind < (translateOnly ? 2 : 3); ++kind) {
                    if (kind == 2 && !d.pointers[9]) continue;
                    auto table = kind == 0 ? keys : (kind == 1 ? values : tags);
                    Gather(result, table, column.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
                    PipeBarrier<PIPE_V>();
                    Add(result, result, offset, n);
                    PipeBarrier<PIPE_V>();
                    Max(result, result, lower, n);
                    PipeBarrier<PIPE_V>();
                    Select(result.ReinterpretCast<float>(), tokenMask, result.ReinterpretCast<float>(),
                           lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                    PipeBarrier<PIPE_V>();
                    int32_t kept = n;
                    bool packed = false;
                    if (!translateOnly && ((kind == 1 && !compact) || (kind == 2 && compact))) {
                        // Only the sign is tested in fp32. GatherMask copies
                        // the original integer payload without rounding IDs.
                        Cast(floats, result, RoundMode::CAST_NONE, n);
                        PipeBarrier<PIPE_V>();
                        CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
                        PipeBarrier<PIPE_V>();
                        Sync<HardEvent::V_S>();
                        auto words = mask.ReinterpretCast<uint32_t>();
                        for (int32_t word = 0; word < n / 32; ++word) {
                            packed |= words.GetValue(word) != UINT32_MAX;
                        }
                        if (packed) {
                            GatherMaskParams params;
                            params.repeatTimes = 1;
                            params.src0BlockStride = 1;
                            params.src0RepeatStride = 8;
                            params.src1RepeatStride = 8;
                            uint64_t reserved = 0;
                            Sync<HardEvent::S_V>();
                            GatherMask(io.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(),
                                       words, true, uint32_t(n), params, reserved);
                            PipeBarrier<PIPE_V>();
                            Sync<HardEvent::V_S>();
                            kept = int32_t(reserved);
                        }
                    }
                    Sync<HardEvent::V_S>();
                    if (kind == 0) {
                        Store(d.pointers[10], int64_t(row) * topk + base, result, n);
                    } else if (kind == 1) {
                        if (!compact) count += kept;
                        Store(d.pointers[8], int64_t(row) * topk + base, result, n);
                    } else if (compact) {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + compactCount,
                              packed ? io : result, kept);
                        compactCount += kept;
                    } else {
                        Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, result, n);
                    }
                    Sync<HardEvent::S_V>();
                }
                if (d.pointers[15] && !translateOnly) {
                    Sync<HardEvent::V_S>();
                    Store(d.pointers[15], (int64_t(row) * topk + base) * (d.geometry[24] ? 1 : 4),
                          zeros.ReinterpretCast<uint8_t>(), n * (d.geometry[24] ? 1 : 4));
                }
                Sync<HardEvent::V_MTE2>();
            }
            Sync<HardEvent::V_S>();
            if (translateOnly) continue;
            if (compact) {
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, lower,
                          topk - base < kTile ? topk - base : kTile);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            Scalar(d.pointers[14], row, 0);
            Store(d.pointers[17], int64_t(row) * 8, zeros, 8);
        }
        return true;
    }

    // Union scratch lives in order[] before the LRU permutation. Publication
    // reuses it only after LRU writeback, leaving the UB budget unchanged.
    static constexpr int32_t kVecBase = 0;                       // 14 tiles
    static constexpr int32_t kMaskBase = 14 * kTile;             // 4 bit masks
    static constexpr int32_t kPageBase = 16 * kTile;             // two page rows

    __aicore__ inline void LoadUnionPages(int32_t windowOffset, int32_t windowColumns)
    {
        GlobalTensor<int32_t> source, resident;
        source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[3]));
        resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[4]));
        auto srcPages = order[kPageBase];
        auto resPages = order[kPageBase + windowColumns];
        const int32_t available = int32_t(d.geometry[8]) - windowOffset;
        const int32_t count = available < windowColumns ? available : windowColumns;
        DataCopyPad(srcPages, source[int64_t(request) * d.geometry[9] + windowOffset],
                    DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(resPages, resident[int64_t(state) * d.geometry[13] + windowOffset],
                    DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
    }

    // Everything about a token tile that does not depend on the page window: the
    // clamped token, its page column and offset, and the token-range mask. The
    // window loop reuses all of it, so a wide table only repeats the gathers.
    __aicore__ inline void LoadTile(int32_t row, int32_t base, int32_t n)
    {
        const int32_t cols = d.geometry[8];
        auto token = order[kVecBase + 0 * kTile];
        auto safe = order[kVecBase + 1 * kTile];
        auto column = order[kVecBase + 2 * kTile];
        auto offset = order[kVecBase + 3 * kTile];
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        auto lower = order[kVecBase + 7 * kTile];
        auto upper = order[kVecBase + 8 * kTile];
        auto zeros = order[kVecBase + 9 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vHostMask = order[kMaskBase + 3 * kTile / 4].ReinterpretCast<uint8_t>();
        GlobalTensor<int32_t> logical;
        logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[0]));
        DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                    DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
        Duplicate(lower, int32_t(-1), n);
        Duplicate(upper, cols * 128 - 1, n);
        Duplicate(zeros, int32_t(0), n);
        PipeBarrier<PIPE_V>();
        // Clamp, then derive column/offset with shifts only: no division.
        Max(safe, token, zeros, n);
        PipeBarrier<PIPE_V>();
        Min(safe, safe, upper, n);
        PipeBarrier<PIPE_V>();
        ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Sub(offset, safe, offset, n);
        PipeBarrier<PIPE_V>();
        // token validity: 0 <= token < cols * 128.
        Cast(floats, token, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vHostMask, floats, float(cols * 128), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        And(vHostMask.ReinterpretCast<uint16_t>(), vHostMask.ReinterpretCast<uint16_t>(),
            vMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
    }

    // Vectorized page translation of one tile inside one page window: token ->
    // host/device. The window owns the columns [windowOffset, +windowColumns), so
    // a table wider than the scratch above the union tiles just takes another
    // pass with the same tiles. With `accumulate` the result is merged into
    // hostV/devV, which the caller initialised to -1; without it, it is the
    // whole answer and the tiles are handed back directly.
    __aicore__ inline void TranslateTileWindow(int32_t n, int32_t windowOffset, int32_t windowColumns,
                                               bool accumulate, LocalTensor<int32_t> srcPages,
                                               LocalTensor<int32_t> resPages,
                                               LocalTensor<int32_t> &hostV, LocalTensor<int32_t> &devV)
    {
        auto column = order[kVecBase + 2 * kTile];
        auto offset = order[kVecBase + 3 * kTile];
        auto colByte = order[kVecBase + 12 * kTile];
        // safe is dead after LoadTile derived column/offset, so the window pass
        // reuses it as the window offset tile.
        auto safe = order[kVecBase + 1 * kTile];
        // A single window writes straight into the caller's tiles, so the only
        // thing a window pass needs is a place to stage its own gather.
        LocalTensor<int32_t> hostW = accumulate ? order[kVecBase + 10 * kTile] : hostV;
        LocalTensor<int32_t> devW = accumulate ? order[kVecBase + 11 * kTile] : devV;
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        auto lower = order[kVecBase + 7 * kTile];
        auto upper = order[kVecBase + 8 * kTile];
        auto zeros = order[kVecBase + 9 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vWin = order[kMaskBase + kTile / 4].ReinterpretCast<uint8_t>();
        auto vPageMask = order[kMaskBase + 2 * kTile / 4].ReinterpretCast<uint8_t>();
        auto vHostMask = order[kMaskBase + 3 * kTile / 4].ReinterpretCast<uint8_t>();
        if (accumulate) {
            // Window membership is decided against the absolute page index, so
            // every comparison is against a non-negative bound.
            Cast(floats, column, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vWin, floats, float(windowOffset), CMPMODE::GE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(vMask, floats, float(windowOffset + windowColumns), CMPMODE::LT, n);
            PipeBarrier<PIPE_V>();
            And(vWin.ReinterpretCast<uint16_t>(), vWin.ReinterpretCast<uint16_t>(),
                vMask.ReinterpretCast<uint16_t>(), n / 16);
            PipeBarrier<PIPE_V>();
            // The gather index is relative to the window; clamp it so the
            // references of another window read a legal slot. The mask above
            // already rejected them, and column stays absolute for the next pass.
            Duplicate(safe, windowOffset, n);
            PipeBarrier<PIPE_V>();
            Duplicate(upper, windowColumns - 1, n);
            PipeBarrier<PIPE_V>();
            Sub(colByte, column, safe, n);
            PipeBarrier<PIPE_V>();
            Max(colByte, colByte, zeros, n);
            PipeBarrier<PIPE_V>();
            Min(colByte, colByte, upper, n);
            PipeBarrier<PIPE_V>();
            ShiftLeft(colByte.ReinterpretCast<uint32_t>(), colByte.ReinterpretCast<uint32_t>(),
                      uint32_t(2), n);
        } else {
            ShiftLeft(colByte.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(),
                      uint32_t(2), n);
        }
        PipeBarrier<PIPE_V>();
        // host = page * 128 + offset, gated by page > 0, token range and hostRows.
        Gather(hostW, srcPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(floats, hostW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GT, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, float(int32_t((d.geometry[3] + 127) / 128)), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vPageMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        ShiftLeft(hostW.ReinterpretCast<uint32_t>(), hostW.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(hostW, hostW, offset, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vHostMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Cast(floats, hostW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, float(int32_t(d.geometry[3])), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        Select(hostW.ReinterpretCast<float>(), vPageMask, hostW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        // device = resident * 128 + offset, gated by resident >= 0, non-null
        // block and the same token range.
        Gather(devW, resPages, colByte.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
        PipeBarrier<PIPE_V>();
        Cast(floats, devW, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, float(int32_t(d.geometry[15])), CMPMODE::NE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vPageMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        ShiftLeft(devW.ReinterpretCast<uint32_t>(), devW.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Add(devW, devW, offset, n);
        PipeBarrier<PIPE_V>();
        Select(devW.ReinterpretCast<float>(), vMask, devW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Select(devW.ReinterpretCast<float>(), vHostMask, devW.ReinterpretCast<float>(),
               lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        if (accumulate) {
            Select(hostV.ReinterpretCast<float>(), vWin, hostW.ReinterpretCast<float>(),
                   hostV.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
            Select(devV.ReinterpretCast<float>(), vWin, devW.ReinterpretCast<float>(),
                   devV.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void UnionTile(int32_t row, int32_t base, int32_t n,
                                     int32_t windowColumns, int32_t windows, bool pagesLoaded)
    {
        auto host = order[kVecBase + 4 * kTile];
        auto device = order[kVecBase + 5 * kTile];
        auto floats = order[kVecBase + 6 * kTile].ReinterpretCast<float>();
        // The compaction below runs after the window loop, so it reuses the
        // window tiles (10, 11) and the spare tile (12, 13).
        auto pos = order[kVecBase + 10 * kTile];
        auto keptPos = order[kVecBase + 12 * kTile];
        auto keptHost = order[kVecBase + 13 * kTile];
        auto vMask = order[kMaskBase].ReinterpretCast<uint8_t>();
        auto vPageMask = order[kMaskBase + 2 * kTile / 4].ReinterpretCast<uint8_t>();
        LoadTile(row, base, n);
        if (windows > 1) {
            Duplicate(host, int32_t(-1), n);
            Duplicate(device, int32_t(-1), n);
            PipeBarrier<PIPE_V>();
        }
        for (int32_t window = 0; window < windows; ++window) {
            if (!pagesLoaded) {
                // The previous window's gathers read these rows, so the reload
                // has to wait for the vector pipe.
                Sync<HardEvent::V_MTE2>();
                LoadUnionPages(window * windowColumns, windowColumns);
            }
            TranslateTileWindow(n, window * windowColumns, windowColumns, windows > 1,
                                order[kPageBase], order[kPageBase + windowColumns], host, device);
        }
        Sync<HardEvent::V_S>();
        Store(d.pointers[10], int64_t(row) * topk + base, host, n);
        // cold = device < 0 && host >= 0.
        Cast(floats, device, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vMask, floats, 0.0f, CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        Cast(floats, host, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(vPageMask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        And(vMask.ReinterpretCast<uint16_t>(), vMask.ReinterpretCast<uint16_t>(),
            vPageMask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        // Compact the cold positions/hosts and record every first reference.
        CreateVecIndex(pos, int32_t(int64_t(row - first) * topk + base), uint32_t(n));
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        GatherMaskParams params;
        params.repeatTimes = 1;
        params.src0BlockStride = 1;
        params.src0RepeatStride = 8;
        params.src1RepeatStride = 8;
        uint64_t posCount = 0;
        uint64_t hostCount = 0;
        GatherMask(keptPos.ReinterpretCast<uint32_t>(), pos.ReinterpretCast<uint32_t>(),
                   vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, posCount);
        PipeBarrier<PIPE_V>();
        GatherMask(keptHost.ReinterpretCast<uint32_t>(), host.ReinterpretCast<uint32_t>(),
                   vMask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, hostCount);
        PipeBarrier<PIPE_V>();
        Sync<HardEvent::V_S>();
        if (posCount != hostCount) {
            error = -1;
            return;
        }
        for (int32_t i = 0; i < int32_t(hostCount); ++i) {
            ++references;
            const int32_t position = int32_t(keptPos.GetValue(i));
            const int32_t h = Lookup(int32_t(keptHost.GetValue(i)), true, position);
            if (h < 0) error = -1;
            device.SetValue(position - ((row - first) * topk + base), h < 0 ? -1 : -h - 2);
        }
        Store(d.pointers[8], int64_t(row) * topk + base, device, n);
    }

    __aicore__ inline void PublishCached()
    {
        // Allocation and LRU are complete. Reuse order[] for vector publication;
        // cached hash slots let every cold reference gather its final hot slot.
        auto device = order;
        auto offsets = order[kTile];
        auto high = order[2 * kTile];
        auto lower = order[3 * kTile];
        auto result = order[4 * kTile];
        auto scratch = order[5 * kTile];
        auto pages = order[6 * kTile];
        auto zeros = order[7 * kTile];
        auto rowOut = order[8 * kTile];
        auto mask = order[9 * kTile].ReinterpretCast<uint8_t>();
        auto capacityMask = order[9 * kTile + kTile / 4].ReinterpretCast<uint8_t>();
        const int64_t capacity = d.geometry[23];
        const int64_t gap = d.geometry[19];
        // gap >= block size: this physical-row bound is equivalent to testing
        // mapped < capacity, without overflowing or rounding the mapped value.
        const int32_t deviceLimit = int32_t(capacity / gap * 128 +
            (capacity % gap < 128 ? capacity % gap : 128));
        GlobalTensor<int32_t> cached, table;
        cached.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[5]));
        Sync<HardEvent::S_V>();
        Duplicate(lower, int32_t(-1), kTile);
        Duplicate(zeros, int32_t(0), kTile);
        DataCopyPad(pages, table[int64_t(request) * d.geometry[17]],
                    DataCopyExtParams{1, uint32_t((hot + 127) / 128 * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
        GatherMaskParams params{1, 1, 8, 8};
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t n = topk - base < kTile ? topk - base : kTile;
                Sync<HardEvent::V_MTE2>();
                DataCopyPad(device, cached[int64_t(row) * topk + base],
                            DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                            DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_V>();
                Cast(scratch.ReinterpretCast<float>(), device, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, scratch.ReinterpretCast<float>(), -1.0f, CMPMODE::LT, n);
                PipeBarrier<PIPE_V>();
                // device = -hash_slot-2 for cold references. All other lanes
                // gather index zero and are masked before indexing hot pages.
                Muls(offsets, device, int32_t(-4), n);
                PipeBarrier<PIPE_V>();
                Adds(offsets, offsets, int32_t(-8), n);
                PipeBarrier<PIPE_V>();
                Select(offsets.ReinterpretCast<float>(), mask, offsets.ReinterpretCast<float>(),
                       zeros.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                Gather(result, values, offsets.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
                PipeBarrier<PIPE_V>();
                ShiftLeft(result.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(), uint32_t(16), n);
                PipeBarrier<PIPE_V>();
                ShiftRight(result.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(), uint32_t(16), n);
                PipeBarrier<PIPE_V>();
                Select(result.ReinterpretCast<float>(), mask, result.ReinterpretCast<float>(),
                       zeros.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                ShiftRight(high.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                ShiftLeft(offsets.ReinterpretCast<uint32_t>(), high.ReinterpretCast<uint32_t>(), uint32_t(2), n);
                PipeBarrier<PIPE_V>();
                Gather(scratch, pages, offsets.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
                PipeBarrier<PIPE_V>();
                ShiftLeft(scratch.ReinterpretCast<uint32_t>(), scratch.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                ShiftLeft(high.ReinterpretCast<uint32_t>(), high.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                Sub(result, result, high, n);
                PipeBarrier<PIPE_V>();
                Add(result, result, scratch, n);
                PipeBarrier<PIPE_V>();
                Select(device.ReinterpretCast<float>(), mask, result.ReinterpretCast<float>(),
                       device.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                Cast(scratch.ReinterpretCast<float>(), device, RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
                CompareScalar(mask, scratch.ReinterpretCast<float>(), 0.0f, CMPMODE::GE, n);
                PipeBarrier<PIPE_V>();
                if (capacity) {
                    CompareScalar(capacityMask, scratch.ReinterpretCast<float>(), float(deviceLimit), CMPMODE::LT, n);
                    PipeBarrier<PIPE_V>();
                    And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(),
                        capacityMask.ReinterpretCast<uint16_t>(), n / 16);
                    PipeBarrier<PIPE_V>();
                }
                ShiftRight(high.ReinterpretCast<uint32_t>(), device.ReinterpretCast<uint32_t>(), uint32_t(7), n);
                PipeBarrier<PIPE_V>();
                Muls(high, high, int32_t(d.geometry[19]) - 128, n);
                PipeBarrier<PIPE_V>();
                Add(result, device, high, n);
                PipeBarrier<PIPE_V>();
                Select(result.ReinterpretCast<float>(), mask, result.ReinterpretCast<float>(),
                       lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
                PipeBarrier<PIPE_V>();
                uint64_t valid = 0;
                GatherMask(scratch, result, mask.ReinterpretCast<uint32_t>(), true, uint32_t(n), params, valid);
                PipeBarrier<PIPE_V>();
                Sync<HardEvent::V_S>();
                Store(d.pointers[8], int64_t(row) * topk + base, device, n);
                Store(d.pointers[9], int64_t(row) * d.geometry[18] + (capacity ? count : base),
                      capacity ? scratch : result, capacity ? uint32_t(valid) : uint32_t(n));
                count += int32_t(valid);
            }
            if (capacity) {
                for (int32_t base = count; base < topk; base += kTile) {
                    Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, lower,
                          topk - base < kTile ? topk - base : kTile);
                }
            }
            rowOut.SetValue(0, count);
            Store(d.pointers[11], int64_t(row) * d.geometry[20], rowOut, 1);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            rowOut.SetValue(0, swaps);
            Store(d.pointers[14], row, rowOut, 1);
            for (int32_t i = 0; i < 8; ++i) rowOut.SetValue(i, 0);
            if (row == first) {
                rowOut.SetValue(1, references - misses);
                rowOut.SetValue(2, misses);
            }
            Store(d.pointers[17], int64_t(row) * 8, rowOut, 8);
        }
    }

    // Resolve each group with one writer for its union and LRU state.
    __aicore__ inline void ProcessGroup(int32_t groupStart, int32_t groupEnd, int32_t validRows)
    {
        first = groupStart;
        end = groupEnd;
        request = first < validRows ? Request(first) : -1;
        state = request;
        if (d.pointers[2]) {
            state = request >= 0 && request < d.geometry[5] ? Read<int32_t>(d.pointers[2], request) : -1;
        }
        // Reusing a core for a new request must invalidate all page caches.
        blkCol = -1;
        blkPage = 0;
        reqCol = -1;
        stCol = -1;
        references = 0;
        misses = 0;
        error = 0;
        bool valid = state >= 0 && state < d.geometry[6] && first < validRows;
        // Every row uses the same immutable request-table proof. A successful
        // proof only publishes this row and never mutates Hot/LRU state.
        if (valid && PublishResident()) return;
        if (!valid) {
            Publish(false);
            return;
        }
        if (PublishResident(true)) return;
        // Reuse the bounded vector page-table path for mixed groups too.
        // Vector output feeds the same union/publication path;
        // geometries outside its exact integer bounds keep the scalar path.
        const int32_t pageBudget = (hot - kPageBase) / 16 * 8;
        const int32_t cols = d.geometry[8];
        const int32_t windowColumns = pageBudget > 0 ?
            ((cols + 7) / 8 * 8 < pageBudget ? (cols + 7) / 8 * 8 : pageBudget) : 0;
        const int32_t windows = windowColumns > 0 ? (cols + windowColumns - 1) / windowColumns : 0;
        const bool vecUnion = d.pointers[3] && d.pointers[4] && cols > 0 && cols <= (1 << 17) &&
            cols == d.geometry[12] && d.geometry[10] == 128 && d.geometry[14] == 128 &&
            windowColumns > 0 && topk >= 64 && topk % 64 == 0 &&
            request >= 0 && request < d.geometry[7] && state >= 0 && state < d.geometry[11] &&
            d.geometry[3] <= (1 << 24);
        const bool translated = !vecUnion && PublishResident(true, true);
        if (translated) Sync<HardEvent::MTE3_MTE2>();
        Sync<HardEvent::S_V>();
        Duplicate(keys, int32_t(-1), hashSize);
        Sync<HardEvent::V_S>();
        if (vecUnion && windows == 1) LoadUnionPages(0, windowColumns);
        // Construct the entire cold union before inspecting or evicting Hot.
        // Descriptor fields are hoisted into locals: the compiler cannot
        // prove the opaque UB tensor ops do not alias the descriptor, so
        // every d.* access would otherwise re-load UB inside the hot loop.
        const uint64_t logicalBase = d.pointers[0];
        const int64_t logicalStride = d.geometry[4];
        int32_t position = 0;
        for (int32_t row = first; row < end; ++row) {
            for (int32_t base = 0; base < topk; base += kTile) {
                const int32_t count = topk - base < kTile ? topk - base : kTile;
                if (vecUnion) {
                    UnionTile(row, base, count, windowColumns, windows, windows == 1);
                    position += count;
                    continue;
                }
                if (translated) LoadTranslations(row, base, count);
                for (int32_t i = 0; i < count; ++i) {
                    int32_t host, device;
                    if (translated) {
                        device = io.GetValue(i);
                        host = io.GetValue(kTile + i);
                    } else {
                        Translate(Read<int32_t>(logicalBase, int64_t(row) * logicalStride + base + i), host, device);
                        io.SetValue(i, device);
                        io.SetValue(kTile + i, host);
                    }
                    if (device < 0 && host >= 0) {
                        ++references;
                        const int32_t h = Lookup(host, true, position);
                        if (h < 0) error = -1;
                        // Hash entries never move during this group. Keep the
                        // slot in the private intermediate device output so
                        // allocation/publication do not repeat the lookup.
                        io.SetValue(i, h < 0 ? -1 : -h - 2);
                    }
                    ++position;
                }
                // Host rows stay immutable; device rows carry residency or cached
                // hash slots until Publish restores the public output.
                // Later phases read them through MTE2, never the scalar GM cache.
                Store(d.pointers[8], int64_t(row) * topk + base, io, count);
                if (!translated) Store(d.pointers[10], int64_t(row) * topk + base, io[kTile], count);
            }
        }
        Sync<HardEvent::MTE3_MTE2>();
        if (!references || error) {
            Publish(true);
            return;
        }
        GlobalTensor<int32_t> globalTags;
        globalTags.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[6]));
        DataCopyPad(tags, globalTags[int64_t(state) * hot],
                    DataCopyExtParams{1, uint32_t(hot * sizeof(int32_t)), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
        // LRU is oldest-first and always a permutation of the hot slots (the
        // resolver itself rebuilds it every launch, and Core keeps the same
        // invariant). One pass over the LRU list therefore both marks the
        // smallest hit slot per union entry and builds the reversed
        // evictable/hit partition, halving the hash probes per slot.
        int32_t hits = 0, evictable = 0;
        GlobalTensor<int16_t> globalLru;
        globalLru.SetGlobalBuffer(reinterpret_cast<__gm__ int16_t *>(d.pointers[7]));
        auto lruInput = io.ReinterpretCast<int16_t>();
        for (int32_t p = 0; p < hot; ++p) {
            if (p % kTile == 0) {
                const int32_t count = hot - p < kTile ? hot - p : kTile;
                Sync<HardEvent::S_MTE2>();
                DataCopyPad(lruInput, globalLru[int64_t(state) * hot + p],
                            DataCopyExtParams{1, uint32_t(count * sizeof(int16_t)), 0, 0, 0},
                            DataCopyPadExtParams<int16_t>{false, 0, 0, 0});
                Sync<HardEvent::MTE2_S>();
            }
            int32_t slot = lruInput.GetValue(p % kTile);
            if (slot < 0 || slot >= hot) { error = -1; break; }
            int32_t host = tags.GetValue(slot);
            bool hit = false;
            if (host >= 0) {
                int32_t h = Lookup(host);
                if (h >= 0) {
                    hit = true;
                    if (values.GetValue(h) >= 0) --misses;
                    int32_t value = kHit | slot;
                    if (values.GetValue(h) > value) values.SetValue(h, value);
                }
            }
            order.SetValue(hit ? hits++ : hot - 1 - evictable++, slot);
        }
        if (hits + misses > d.geometry[21] || hits + misses > hot) error = hits + misses;
        if (error) { Publish(true); return; }

        const bool vectorPublish = !d.pointers[15] && d.pointers[9] && d.geometry[23] <= (1 << 24) &&
            d.geometry[16] == 128 && d.geometry[19] <= INT32_MAX &&
            topk >= 64 && topk % 64 == 0 && hot >= 9 * kTile + kTile / 2 && hot <= 128 * kTile;
        int32_t rank = 0, buffered = 0;
        const int64_t swapBase = int64_t(first) * topk;
        // Hit entries already have slots; stop once every miss is assigned.
        position = 0;
        for (int32_t row = first; row < end && rank < misses; ++row) {
            for (int32_t base = 0; base < topk && rank < misses; base += kTile) {
                const int32_t count = topk - base < kTile ? topk - base : kTile;
                LoadTranslations(row, base, count);
                buffered = 0;
                for (int32_t i = 0; i < count; ++i) {
                    const int32_t device = io.GetValue(i), host = io.GetValue(kTile + i);
                    int32_t h = device < -1 ? -device - 2 : -1;
                    if (h >= 0 && values.GetValue(h) == position) {
                        int32_t slot = order.GetValue(hot - 1 - rank);
                        values.SetValue(h, kMiss | slot);
                        tags.SetValue(slot, host);
                        // buffered never exceeds i, so only consumed inputs are reused.
                        io.SetValue(buffered, host);
                        io.SetValue(kTile + buffered, Physical(slot));
                        ++rank;
                        ++buffered;
                    }
                    ++position;
                }
                Store(d.pointers[12], swapBase + rank - buffered, io, buffered);
                Store(d.pointers[13], swapBase + rank - buffered, io[kTile], buffered);
            }
        }
        Store(d.pointers[6], int64_t(state) * hot, tags, hot);
        int32_t remaining = hot - hits - misses;
        // Preserve the stable evictable/miss/hit partition. Each segment is
        // contiguous in order, so generate byte offsets and gather in tiles.
        Sync<HardEvent::S_V>();
        for (int32_t segment = 0; segment < 3; ++segment) {
            const int32_t length = segment == 0 ? remaining : (segment == 1 ? misses : hits);
            const int32_t source = segment == 0 ? hot - 1 - misses : (segment == 1 ? hot - 1 : 0);
            const int32_t destination = segment == 0 ? 0 : (segment == 1 ? remaining : remaining + misses);
            const int32_t step = segment == 2 ? 1 : -1;
            for (int32_t base = 0; base < length; base += kTile) {
                const int32_t count = length - base < kTile ? length - base : kTile;
                ArithProgression<int32_t>(io, (source + step * base) * 4, step * 4, count);
                PipeBarrier<PIPE_V>();
                Gather(io[kTile], order, io.ReinterpretCast<uint32_t>(), 0, uint32_t(count));
                PipeBarrier<PIPE_V>();
                Cast(io.ReinterpretCast<int16_t>(), io[kTile], RoundMode::CAST_NONE, count);
                Sync<HardEvent::V_S>();
                Store(d.pointers[7], int64_t(state) * hot + destination + base,
                      io.ReinterpretCast<int16_t>(), count);
            }
        }
        if (vectorPublish) PublishCached();
        else Publish(true);
    }

    // Schedule independent request groups round-robin over the available
    // AIV cores. Each group retains one writer for its Hot/LRU cache state.
    __aicore__ inline void Process()
    {
        int32_t validRows = rows;
        if (d.pointers[18]) {
            validRows = Read<int32_t>(d.pointers[18]);
            validRows = validRows < 0 ? 0 : (validRows > rows ? rows : validRows);
        }
        const int32_t blockIdx = GetBlockIdx();
        const int32_t coreNum = int32_t(d.geometry[25]);
        const bool parallel = coreNum > 1;
        int32_t groupIdx = 0;
        int32_t row = 0;
        while (row < rows) {
            int32_t groupStart = row;
            int32_t groupEnd = row + 1;
            while (d.pointers[1] && groupEnd < validRows && Request(groupEnd) == Request(groupStart)) ++groupEnd;
            if (!parallel || groupIdx % coreNum == blockIdx) {
                ProcessGroup(groupStart, groupEnd, validRows);
            }
            row = groupEnd;
            ++groupIdx;
        }
    }

    __aicore__ inline void LoadTranslations(int32_t row, int32_t base, int32_t count)
    {
        GlobalTensor<int32_t> device, host;
        device.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[8]));
        host.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(d.pointers[10]));
        const int64_t offset = int64_t(row) * topk + base;
        Sync<HardEvent::S_MTE2>();
        DataCopyPad(io, device[offset], DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        DataCopyPad(io[kTile], host[offset], DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_S>();
    }

    __aicore__ inline void Publish(bool valid)
    {
        // Only the request leader reads its cached plan inputs, through MTE2.
        // Invalid requests retain the original fill path. Descriptor
        // fields are hoisted into locals: the compiler cannot prove the
        // opaque UB tensor ops do not alias the descriptor, so every d.*
        // access would otherwise re-load UB inside the hot loop.
        const bool compact = d.geometry[23] != 0;
        const uint64_t deviceOut = d.pointers[8];
        const uint64_t hostOut = d.pointers[10];
        const uint64_t attentionOut = d.pointers[9];
        const int64_t attentionStride = d.geometry[18];
        const int32_t blockSpan = d.geometry[16];
        const int64_t attentionGap = d.geometry[19];
        const int64_t attentionCapacity = d.geometry[23];
        const uint64_t maskOut = d.pointers[15];
        const bool byteMask = d.geometry[24] != 0;
        for (int32_t row = first; row < end; ++row) {
            int32_t count = 0, compactCount = 0;
            for (int32_t base = 0; base < topk; base += kTile) {
                int32_t extent = topk - base < kTile ? topk - base : kTile;
                if (valid) LoadTranslations(row, base, extent);
                for (int32_t i = 0; i < extent; ++i) {
                    int32_t device = valid ? io.GetValue(i) : -1;
                    const int32_t h = valid && !error && device < -1 ? -device - 2 : -1;
                    // Resident aliases do not consume a cold miss mask.
                    io.SetValue(kTile + i, h);
                    if (h >= 0) device = Physical(values.GetValue(h) & kSlotMask);
                    if (error) device = -1;
                    io.SetValue(i, device);
                    count += device >= 0;
                }
                Store(deviceOut, int64_t(row) * topk + base, io, extent);
                // Valid requests already published these immutable Host rows.
                if (!valid) Store(hostOut, int64_t(row) * topk + base, io[kTile], extent);
                if (attentionOut) {
                    int32_t kept = 0;
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t device = io.GetValue(i);
                        int64_t mapped = device < 0 ? -1 :
                            int64_t(device / blockSpan) * attentionGap + device % blockSpan;
                        if (!compact) io.SetValue(i, mapped);
                        else if (mapped >= 0 && mapped < attentionCapacity) io.SetValue(kept++, mapped);
                    }
                    if (compact) {
                        // Keep order and duplicates; only Attention is compacted.
                        // Virtual indices and the refill plan retain their ABI.
                        Store(attentionOut, int64_t(row) * attentionStride + compactCount, io, kept);
                        compactCount += kept;
                    } else {
                        Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                    }
                }
                // The Core compact plan is the primary interface. Optional
                // masks identify only the first occurrence of each miss.
                if (maskOut) {
                    for (int32_t i = 0; i < extent; ++i) {
                        int32_t h = io.GetValue(kTile + i);
                        bool miss = h >= 0 && (values.GetValue(h) & kMiss) && values.GetValue(h) >= 0;
                        // Publication follows stable row/column order. Consume
                        // the miss bit once while preserving the assigned slot
                        // for subsequent references, including later tiles.
                        if (miss) values.SetValue(h, values.GetValue(h) & ~kMiss);
                        if (byteMask) io.ReinterpretCast<uint8_t>().SetValue(i, uint8_t(miss));
                        else io.SetValue(i, int32_t(miss));
                    }
                    if (byteMask) Store(maskOut, int64_t(row) * topk + base, io.ReinterpretCast<uint8_t>(), extent);
                    else Store(maskOut, int64_t(row) * topk + base, io, extent);
                }
            }
            if (compact) {
                for (int32_t i = 0; i < kTile; ++i) io.SetValue(i, -1);
                for (int32_t base = compactCount; base < topk; base += kTile) {
                    int32_t extent = topk - base < kTile ? topk - base : kTile;
                    Store(attentionOut, int64_t(row) * attentionStride + base, io, extent);
                }
                count = compactCount;
            }
            Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
            int32_t swaps = misses - (row - first) * topk;
            swaps = swaps < 0 ? 0 : (swaps > topk ? topk : swaps);
            Scalar(d.pointers[14], row, error ? 0 : swaps);
            for (int32_t i = 0; i < 8; ++i) io.SetValue(i, 0);
            if (row == first) {
                io.SetValue(0, error);
                io.SetValue(1, error ? 0 : references - misses);
                io.SetValue(2, error ? 0 : misses);
            }
            Store(d.pointers[17], int64_t(row) * 8, io, 8);
        }
    }

private:
    const HiSparseArch22Descriptor &d;
    int32_t rows, topk, hot, hashSize;
    int32_t first = 0, end = 0, request = -1, state = -1;
    int32_t references = 0, misses = 0, error = 0;
    int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
    TBuf<TPosition::VECCALC> keysBuffer, valuesBuffer, tagsBuffer, orderBuffer, ioBuffer;
    LocalTensor<int32_t> keys, values, tags, order, io;
};

}  // namespace
