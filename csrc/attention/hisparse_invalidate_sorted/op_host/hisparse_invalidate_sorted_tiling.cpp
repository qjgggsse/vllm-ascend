// SPDX-License-Identifier: Apache-2.0
#include "hisparse_invalidate_sorted_tiling.h"
#include <climits>
#include "log/ops_log.h"
#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus TileHisparseInvalidateSorted(gert::TilingContext* context) {
  OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
  const auto* attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAiv();
  OP_CHECK_IF(cores == 0, OP_LOGE(context, "No AIV cores available"), return ge::GRAPH_FAILED);
  HisparseInvalidateSortedTilingData data;
  const auto* stateRows = attrs->GetInt(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, stateRows);
  const auto* regionStride = attrs->GetInt(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, regionStride);
  const auto* tables = context->GetInputShape(0);
  const auto* keys = context->GetInputShape(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, tables);
  OP_CHECK_NULL_WITH_CONTEXT(context, keys);
  const auto groups = tables->GetOriginShape().GetShapeSize();
  const auto rows = keys->GetOriginShape().GetShapeSize();
  constexpr int64_t maxKeys = 8192;
  constexpr int64_t maxStates = 1 << 20;
  constexpr int64_t maxRegion = 32768;
  constexpr uint64_t tile = 1024;
  constexpr uint64_t reserveBytes = 16 * 1024;
  OP_CHECK_IF(groups <= 0 || rows <= 0 || rows > maxKeys || *stateRows <= 0 || *stateRows >= maxStates ||
                  *regionStride <= 0 || *regionStride > maxRegion ||
                  groups > INT32_MAX / *stateRows / ((*regionStride + tile - 1) / tile),
              OP_LOGE(context, "Invalid sorted invalidation geometry"), return ge::GRAPH_FAILED);
  uint64_t ub = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
  const uint64_t required = ((rows + 1) * 8 + 31) / 32 * 32 + 16 * tile * 4 + reserveBytes;
  OP_CHECK_IF(required > ub, OP_LOGE(context, "Insufficient UB for sorted keys"), return ge::GRAPH_FAILED);
  data.set_groups(groups);
  data.set_rows(rows);
  data.set_states(*stateRows);
  data.set_region(*regionStride);
  data.set_cores(cores);
  auto* raw = context->GetRawTilingData();
  auto* workspace = context->GetWorkspaceSizes(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, raw);
  OP_CHECK_NULL_WITH_CONTEXT(context, workspace);
  OP_CHECK_IF(raw->GetCapacity() < data.GetDataSize(), OP_LOGE(context, "Insufficient tiling capacity"),
              return ge::GRAPH_FAILED);
  data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
  raw->SetDataSize(data.GetDataSize());
  context->SetBlockDim(cores);
  context->SetTilingKey(0);
  workspace[0] = 0;
  return ge::GRAPH_SUCCESS;
}
}  // namespace
IMPL_OP_OPTILING(HisparseInvalidateSorted).Tiling(TileHisparseInvalidateSorted);
}  // namespace optiling
