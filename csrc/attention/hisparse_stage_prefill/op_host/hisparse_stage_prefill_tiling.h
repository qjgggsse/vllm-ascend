// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(HisparseStagePrefillTilingData)
TILING_DATA_FIELD_DEF(uint64_t, hostAddress);
TILING_DATA_FIELD_DEF(uint64_t, hostRows);
TILING_DATA_FIELD_DEF(uint64_t, residentRows);
TILING_DATA_FIELD_DEF(uint64_t, residentStride);
TILING_DATA_FIELD_DEF(uint32_t, blockSize);
TILING_DATA_FIELD_DEF(uint32_t, rowBytes);
TILING_DATA_FIELD_DEF(uint64_t, rows);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(HisparseStagePrefill, HisparseStagePrefillTilingData)
}  // namespace optiling
