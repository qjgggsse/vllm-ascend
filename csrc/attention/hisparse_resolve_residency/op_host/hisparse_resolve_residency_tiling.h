// SPDX-License-Identifier: Apache-2.0
#ifndef HISPARSE_RESOLVE_RESIDENCY_TILING_H
#define HISPARSE_RESOLVE_RESIDENCY_TILING_H

#include <cstdint>

#include "register/tilingdata_base.h"

namespace optiling {

// One resolve-only launch serves the HiSparse native kernel on every SoC
// (invalidation runs as a shared Triton kernel).

BEGIN_TILING_DATA_DEF(HisparseResolveResidencyTilingData)
TILING_DATA_FIELD_DEF(uint64_t, rows);
TILING_DATA_FIELD_DEF(uint64_t, topk);
TILING_DATA_FIELD_DEF(uint64_t, hotSlots);
TILING_DATA_FIELD_DEF(uint64_t, hostRows);
TILING_DATA_FIELD_DEF(uint64_t, logicalStride);
TILING_DATA_FIELD_DEF(uint64_t, stateIndexCount);
TILING_DATA_FIELD_DEF(uint64_t, tagRows);
TILING_DATA_FIELD_DEF(uint64_t, sourceRows);
TILING_DATA_FIELD_DEF(uint64_t, sourceColumns);
TILING_DATA_FIELD_DEF(uint64_t, sourceStride);
TILING_DATA_FIELD_DEF(uint64_t, sourceBlockSize);
TILING_DATA_FIELD_DEF(uint64_t, residentRows);
TILING_DATA_FIELD_DEF(uint64_t, residentColumns);
TILING_DATA_FIELD_DEF(uint64_t, residentStride);
TILING_DATA_FIELD_DEF(uint64_t, residentBlockSize);
TILING_DATA_FIELD_DEF(uint64_t, residentNullBlock);
TILING_DATA_FIELD_DEF(uint64_t, hotBlockSize);
TILING_DATA_FIELD_DEF(uint64_t, hotTableStride);
TILING_DATA_FIELD_DEF(uint64_t, attentionStride);
TILING_DATA_FIELD_DEF(uint64_t, attentionBlockStride);
TILING_DATA_FIELD_DEF(uint64_t, countsStride);
TILING_DATA_FIELD_DEF(uint64_t, maxUnionRows);
TILING_DATA_FIELD_DEF(uint64_t, hashSize);
TILING_DATA_FIELD_DEF(uint64_t, attentionCapacity);
TILING_DATA_FIELD_DEF(uint64_t, byteMissMask);
TILING_DATA_FIELD_DEF(uint32_t, ubBytes);
// FSAO-style row-group parallelism: the number of AIV cores that
// cooperatively resolve request groups. Each core processes the groups
// whose index % coreNum == GetBlockIdx(), so SetBlockDim(coreNum)
// replaces SetBlockDim(rows) and the per-group resolve time no longer
// grows with concurrency. 0/1 preserves the legacy one-block-per-group
// behavior.
TILING_DATA_FIELD_DEF(uint32_t, coreNum);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(HisparseResolveResidency, HisparseResolveResidencyTilingData)

struct HisparseResolveResidencyCompileInfo {};
}  // namespace optiling

#endif  // HISPARSE_RESOLVE_RESIDENCY_TILING_H
