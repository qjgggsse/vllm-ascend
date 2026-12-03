// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

namespace vllm_ascend::hisparse {
// SIMT kernels must reserve DCache space out of the UB capacity reported by
// GetCoreMemSize before declaring local memory via SetLocalMemorySize (the
// same pattern as k2q_csr / scatter_nd_update_sk on this target).
inline constexpr uint64_t kResolverDcacheReserveBytes = 32 * 1024;
// Host-side static upper bound: A5 reports 256 KiB of UB per AIV, minus the
// DCache reservation. Used only where the platform API is unavailable.
inline constexpr uint64_t kResolverMaxSimtUbBytes = 256 * 1024 - kResolverDcacheReserveBytes;
inline constexpr uint64_t kResolverDescriptorBytes = 512;

inline constexpr uint64_t resolver_simt_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverDcacheReserveBytes ?
        platform_ub_bytes - kResolverDcacheReserveBytes : 0;
}

constexpr uint64_t resolver_scratch_words(uint64_t hot, uint64_t hash_size) {
    const uint64_t tiles = (hot + 31) / 32;
    return (2 * hash_size + hot + 2 * tiles + 64 + 15) / 16 * 16;
}

constexpr uint64_t resolver_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return resolver_scratch_words(hot, hash_size) * sizeof(int32_t) + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t tiles = (hot + 31) / 32;
    const uint64_t fixed_words = hot + 2 * tiles + 64;
    const uint64_t available_words = (ub_budget - kResolverDescriptorBytes) / 64 * 16;
    const uint64_t max_hash_size = (available_words - fixed_words) / 2;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}

// arch22 kernels use scalar UB storage without the SIMT DCache reservation; the
// runtime reserve is 16 KiB and the complete hot-tag row stays resident across
// the union walk (see the migrated arch22 resolver header).
inline constexpr uint64_t kResolverArch22ReserveBytes = 16 * 1024;

inline constexpr uint64_t resolver_arch22_ub_budget(uint64_t platform_ub_bytes) {
    return platform_ub_bytes > kResolverArch22ReserveBytes ?
        platform_ub_bytes - kResolverArch22ReserveBytes : 0;
}

constexpr uint64_t resolver_arch22_scratch_words(uint64_t hot, uint64_t hash_size) {
    return 2 * hash_size + 2 * hot + 512;
}

constexpr uint64_t resolver_arch22_scratch_bytes(uint64_t hot, uint64_t hash_size) {
    return (resolver_arch22_scratch_words(hot, hash_size) + 15) / 16 * 64 + kResolverDescriptorBytes;
}

constexpr uint64_t resolver_arch22_hash_capacity(uint64_t hot, uint64_t union_rows, uint64_t ub_budget) {
    uint64_t hash_size = 1;
    while (hash_size <= union_rows) hash_size <<= 1;
    const uint64_t available_words = (ub_budget - kResolverDescriptorBytes) / 64 * 16;
    const uint64_t fixed_words = 2 * hot + 512;
    const uint64_t max_hash_size = (available_words - fixed_words) / 2;
    return hash_size < max_hash_size ? hash_size : max_hash_size;
}
// Bounded dense-map path: page dictionary, token values, compact tags,
// LRU/vector staging, and IO tiles. Keep the descriptor reserve in the bound.
constexpr uint64_t resolver_arch22_dense_scratch_bytes(uint64_t hot, uint64_t source_columns) {
    constexpr uint64_t dictionary_words = 1280;
    constexpr uint64_t minimum_order_bytes = 18432;
    constexpr uint64_t page_rows = 128;
    const uint64_t order_bytes = hot * sizeof(int16_t) > minimum_order_bytes
                                    ? hot * sizeof(int16_t) : minimum_order_bytes;
    return dictionary_words * sizeof(int32_t) + source_columns * page_rows * sizeof(int32_t) +
           hot * sizeof(int16_t) + order_bytes + 512 * sizeof(int32_t) + kResolverDescriptorBytes;
}

}  // namespace vllm_ascend::hisparse
