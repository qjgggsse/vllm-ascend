// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vllm_ascend::hisparse::cpu {
constexpr int32_t kHit = int32_t(0x80000000U);
constexpr int32_t kMiss = 0x40000000;
constexpr int32_t kSlotMask = 0xffff;

struct Inputs {
    const int32_t *logical, *table, *requests, *states, *source, *resident, *live;
    int32_t *tags, *physical, *resolved, *errors, *attention, *counts, *swapHost, *swapDevice, *swaps;
    int16_t *lru;
    void *mask;
    int64_t *stats;
    int64_t rows, topk, hot, stateRows, requestRows, tableRows, sourceRows, sourceCols, residentRows, residentCols;
    int64_t hostRows, hotBlock, sourceBlock, residentBlock, nullBlock, attentionGap, unionRows, capacity;
    int64_t logicalStride, sourceStride, residentStride, tableStride, attentionStride, countsStride, byteMask;

};

// Match the power-of-two page fast path used by other sparse operators.
// Keep arbitrary positive block sizes on the exact integer-division path.
inline int32_t BlockShift(int64_t block)
{
    return block > 0 && !(block & (block - 1)) ? __builtin_ctzll(uint64_t(block)) : -1;
}

inline int64_t BlockNumber(int64_t value, int64_t block, int32_t shift)
{
    return shift >= 0 ? value >> shift : value / block;
}

inline int64_t AttentionIndex(int64_t device, const Inputs &in, int32_t shift)
{
    return device < 0 ? -1 : device + BlockNumber(device, in.hotBlock, shift) * (in.attentionGap - in.hotBlock);
}

struct Group {
    int32_t first, end, request, state;
    int32_t references = 0, next = -1;
};

// Each row owns its outputs. Publish resident rows during translation so
// an all-resident invocation needs just one parallel pass and no group scratch.
inline void TranslateRow(const Inputs &in, int32_t row, int32_t state)
{
    const int32_t request = in.requests ? in.requests[row] : row;
    const int32_t sourceShift = BlockShift(in.sourceBlock);
    const int32_t residentShift = BlockShift(in.residentBlock);
    const int32_t hotShift = BlockShift(in.hotBlock);
    int32_t references = 0, count = 0, packed = 0;
    for (int32_t col = 0; col < in.topk; ++col) {
        const int64_t index = int64_t(row) * in.topk + col;
        int64_t host = -1, device = -1;
        if (state >= 0) {
            const int32_t token = in.logical[int64_t(row) * in.logicalStride + col];
            host = token;
            if (in.source) {
                host = -1;
                if (token >= 0 && request < in.sourceRows) {
                    const int64_t block = BlockNumber(token, in.sourceBlock, sourceShift);
                    if (block < in.sourceCols) {
                        const int32_t page = in.source[int64_t(request) * in.sourceStride + block];
                        if (page > 0) host = int64_t(page) * in.sourceBlock + token - block * in.sourceBlock;
                    }
                }
                if (in.resident && token >= 0 && state < in.residentRows) {
                    const int64_t block = BlockNumber(token, in.residentBlock, residentShift);
                    if (block < in.residentCols) {
                        const int32_t page = in.resident[int64_t(state) * in.residentStride + block];
                        if (page >= 0 && page != in.nullBlock) device = int64_t(page) * in.residentBlock + token - block * in.residentBlock;
                    }
                }
            }
        }
        host = host >= 0 && host < in.hostRows ? host : -1;
        in.resolved[index] = int32_t(host);
        in.physical[index] = int32_t(device);
        references += device < 0 && host >= 0;
        count += device >= 0;
        if (in.attention) {
            const int64_t mapped = AttentionIndex(device, in, hotShift);
            if (!in.capacity) in.attention[int64_t(row) * in.attentionStride + col] = int32_t(mapped);
            else if (mapped >= 0 && mapped < in.capacity) in.attention[int64_t(row) * in.attentionStride + packed++] = int32_t(mapped);
        }
    }
    if (in.capacity) {
        if (in.attention) std::fill_n(in.attention + int64_t(row) * in.attentionStride + packed, in.topk - packed, -1);
        count = packed;
    }
    if (in.counts) in.counts[int64_t(row) * in.countsStride] = count;
    if (in.swaps) in.swaps[row] = 0;
    if (in.mask) {
        const int64_t base = int64_t(row) * in.topk;
        if (in.byteMask) std::fill_n(static_cast<uint8_t *>(in.mask) + base, in.topk, uint8_t(0));
        else std::fill_n(static_cast<int32_t *>(in.mask) + base, in.topk, 0);
    }
    std::fill_n(in.errors + int64_t(row) * 8, 8, 0);
    // Invocation-local count, consumed after ParallelFor joins. The public
    // error field is restored before returning, including graph replay.
    in.errors[int64_t(row) * 8] = references;
}

// Consecutive query rows of one request can select identical TopK IDs.
// Reuse their translation only after exact comparison; all output rows stay
// distinct and cache/LRU updates still happen once for the complete group.
inline void TranslateGroup(const Inputs &in, Group &group)
{
    const int32_t first = group.first;
    for (int32_t row = first; row < group.end; ++row) {
        const int64_t offset = int64_t(row) * in.topk;
        const int64_t firstOffset = int64_t(first) * in.topk;
        const size_t bytes = size_t(in.topk) * sizeof(int32_t);
        if (row == first || std::memcmp(in.logical + int64_t(row) * in.logicalStride,
                in.logical + int64_t(first) * in.logicalStride, bytes)) {
            TranslateRow(in, row, group.state);
        } else {
            std::memcpy(in.physical + offset, in.physical + firstOffset, bytes);
            std::memcpy(in.resolved + offset, in.resolved + firstOffset, bytes);
            std::memcpy(in.errors + int64_t(row) * 8, in.errors + int64_t(first) * 8, 8 * sizeof(int32_t));
            if (in.attention) std::memcpy(in.attention + int64_t(row) * in.attentionStride,
                in.attention + int64_t(first) * in.attentionStride, bytes);
            if (in.counts) in.counts[int64_t(row) * in.countsStride] = in.counts[int64_t(first) * in.countsStride];
            if (in.swaps) in.swaps[row] = 0;
            if (in.mask) {
                if (in.byteMask) std::fill_n(static_cast<uint8_t *>(in.mask) + offset, in.topk, uint8_t(0));
                else std::fill_n(static_cast<int32_t *>(in.mask) + offset, in.topk, 0);
            }
        }
        group.references += in.errors[int64_t(row) * 8];
    }
    for (int32_t row = first; row < group.end; ++row) in.errors[int64_t(row) * 8] = 0;
}

struct Resolver {
    const Inputs &in;
    Group group;
    int32_t *hosts = nullptr, *devices = nullptr;
    std::vector<int32_t> keys, values, order;
    int32_t references = 0, misses = 0, error = 0;
    const int32_t hotShift;

    explicit Resolver(const Inputs &inputs) : in(inputs), hotShift(BlockShift(inputs.hotBlock)) {}

    int32_t Lookup(int32_t host, int32_t position = -1)
    {
        const uint32_t mask = uint32_t(keys.size() - 1);
        uint32_t slot = (uint32_t(host) * 2654435761U) & mask;
        while (keys[slot] != -1 && keys[slot] != host) slot = (slot + 1) & mask;
        if (keys[slot] == -1) {
            if (position < 0) return -1;
            keys[slot] = host;
            values[slot] = position;
        }
        return int32_t(slot);
    }

    int32_t Physical(int32_t slot) const
    {
        const int64_t block = BlockNumber(slot, in.hotBlock, hotShift);
        return in.table[int64_t(group.request) * in.tableStride + block] * in.hotBlock + slot - block * in.hotBlock;
    }

    void Resolve(Group requestGroup)
    {
        group = requestGroup;
        hosts = in.resolved + int64_t(group.first) * in.topk;
        devices = in.physical + int64_t(group.first) * in.topk;
        references = group.references;
        misses = error = 0;
        const int32_t size = (group.end - group.first) * in.topk;
        if (references) {
            size_t hashSize = 1;
            while (hashSize <= size_t(references)) hashSize <<= 1;
            keys.assign(hashSize, -1);
            values.assign(hashSize, 0);
            for (int32_t row = group.first; row < group.end; ++row) {
                const int32_t base = (row - group.first) * in.topk;
                const size_t bytes = size_t(in.topk) * sizeof(int32_t);
                if (row != group.first && !std::memcmp(in.logical + int64_t(row) * in.logicalStride,
                        in.logical + int64_t(group.first) * in.logicalStride, bytes)) {
                    // Preserve the original first occurrence of each union
                    // entry while reusing its already computed hash slot.
                    std::memcpy(devices + base, devices, bytes);
                    continue;
                }
                for (int32_t col = 0; col < in.topk; ++col) {
                    const int32_t p = base + col;
                    if (devices[p] < 0 && hosts[p] >= 0) devices[p] = -Lookup(hosts[p], p) - 2;
                }
            }
            order.resize(in.hot);
            int32_t hits = 0, evictable = 0;
            bool hitSeen = false, reorder = false;
            const int64_t stateBase = int64_t(group.state) * in.hot;
            for (int32_t p = 0; p < in.hot; ++p) {
                const int32_t slot = in.lru[stateBase + p];
                if (slot < 0 || slot >= in.hot) { error = -1; break; }
                const int32_t tag = in.tags[stateBase + slot];
                const int32_t h = tag >= 0 ? Lookup(tag) : -1;
                if (h >= 0) {
                    values[h] = std::min(values[h], kHit | slot);
                    hitSeen = true;
                } else {
                    reorder |= hitSeen;
                }
                order[h >= 0 ? hits++ : in.hot - 1 - evictable++] = slot;
            }
            for (size_t h = 0; h < keys.size(); ++h) misses += keys[h] >= 0 && values[h] >= 0;
            if (hits + misses > in.unionRows || hits + misses > in.hot) error = hits + misses;
            if (!error) {
                int32_t rank = 0;
                for (int32_t p = 0; p < size; ++p) {
                    const int32_t h = devices[p] < -1 ? -devices[p] - 2 : -1;
                    if (h < 0 || values[h] != p) continue;
                    const int32_t slot = order[in.hot - 1 - rank];
                    values[h] = kMiss | slot;
                    in.tags[stateBase + slot] = hosts[p];
                    const int64_t index = int64_t(group.first) * in.topk + rank++;
                    if (in.swapHost) in.swapHost[index] = hosts[p];
                    if (in.swapDevice) in.swapDevice[index] = Physical(slot);
                }
                const int32_t remaining = in.hot - hits - misses;
                // If hits already form the newest suffix and no entries
                // were inserted, the stable LRU partition is unchanged.
                for (int32_t p = 0; (reorder || misses) && p < in.hot; ++p) {
                    const int32_t source = p < remaining ? in.hot - 1 - misses - p :
                        (p < remaining + misses ? in.hot - 1 - (p - remaining) : p - remaining - misses);
                    in.lru[stateBase + p] = int16_t(order[source]);
                }
            }
        }
        Publish();
    }

    void Publish()
    {
        for (int32_t row = group.first; row < group.end; ++row) {
            const int32_t first = group.first;
            const size_t bytes = size_t(in.topk) * sizeof(int32_t);
            if (row != first && !std::memcmp(in.logical + int64_t(row) * in.logicalStride,
                    in.logical + int64_t(first) * in.logicalStride, bytes)) {
                // The first query has already published every possible miss
                // in an identical row. Reuse its indices, not its miss bits.
                std::memcpy(in.physical + int64_t(row) * in.topk,
                    in.physical + int64_t(first) * in.topk, bytes);
                if (in.attention) std::memcpy(in.attention + int64_t(row) * in.attentionStride,
                    in.attention + int64_t(first) * in.attentionStride, bytes);
                if (in.counts) in.counts[int64_t(row) * in.countsStride] = in.counts[int64_t(first) * in.countsStride];
                if (in.swaps) in.swaps[row] = error ? 0 : std::max<int32_t>(0,
                    std::min<int32_t>(in.topk, misses - (row - first) * in.topk));
                if (in.mask) {
                    const int64_t base = int64_t(row) * in.topk;
                    if (in.byteMask) std::fill_n(static_cast<uint8_t *>(in.mask) + base, in.topk, uint8_t(0));
                    else std::fill_n(static_cast<int32_t *>(in.mask) + base, in.topk, 0);
                }
                std::fill_n(in.errors + int64_t(row) * 8, 8, 0);
                continue;
            }
            int32_t count = 0, packed = 0;
            for (int32_t col = 0; col < in.topk; ++col) {
                const int32_t p = (row - group.first) * in.topk + col;
                const int64_t index = int64_t(row) * in.topk + col;
                int32_t device = devices[p], h = -1;
                if (!error && device < -1) {
                    h = -device - 2;
                    device = h >= 0 ? Physical(values[h] & kSlotMask) : -1;
                }
                if (error) device = -1;
                in.physical[index] = device;
                count += device >= 0;
                if (in.attention) {
                    const int64_t mapped = AttentionIndex(device, in, hotShift);
                    if (!in.capacity) in.attention[int64_t(row) * in.attentionStride + col] = int32_t(mapped);
                    else if (mapped >= 0 && mapped < in.capacity) in.attention[int64_t(row) * in.attentionStride + packed++] = int32_t(mapped);
                }
                if (in.mask) {
                    // Visit query positions in stable order, consuming each
                    // miss bit once. Resident aliases never consume that bit.
                    const bool miss = h >= 0 && values[h] >= 0 && (values[h] & kMiss);
                    if (in.byteMask) static_cast<uint8_t *>(in.mask)[index] = uint8_t(miss);
                    else static_cast<int32_t *>(in.mask)[index] = int32_t(miss);
                    if (miss) values[h] &= kSlotMask;
                }
            }
            if (in.capacity) {
                if (in.attention) std::fill_n(in.attention + int64_t(row) * in.attentionStride + packed, in.topk - packed, -1);
                count = packed;
            }
            if (in.counts) in.counts[int64_t(row) * in.countsStride] = count;
            if (in.swaps) in.swaps[row] = error ? 0 : std::max<int32_t>(0, std::min<int32_t>(in.topk, misses - (row - group.first) * in.topk));
            std::fill_n(in.errors + int64_t(row) * 8, 8, 0);
            if (row == group.first) {
                in.errors[int64_t(row) * 8] = error;
                in.errors[int64_t(row) * 8 + 1] = error ? 0 : references - misses;
                in.errors[int64_t(row) * 8 + 2] = error ? 0 : misses;
            }
        }
    }
};
}  // namespace vllm_ascend::hisparse::cpu
