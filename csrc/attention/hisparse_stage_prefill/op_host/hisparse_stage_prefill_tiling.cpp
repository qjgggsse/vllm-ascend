// SPDX-License-Identifier: Apache-2.0
#include "hisparse_stage_prefill_tiling.h"
#include <climits>
#include "log/ops_log.h"
#include "register/op_impl_registry.h"
#include "tiling_base/error_log.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace {
ge::graphStatus TileHisparseStagePrefill(gert::TilingContext* context) {
  OP_CHECK_NULL_WITH_CONTEXT(context, context->GetPlatformInfo());
  const auto* attrs = context->GetAttrs();
  OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
  auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
  const uint32_t cores = platform.GetCoreNumAiv();
  OP_CHECK_IF(cores == 0, OP_LOGE(context, "No AIV cores available"), return ge::GRAPH_FAILED);
  HisparseStagePrefillTilingData data;
  const auto* hostAddress = attrs->GetInt(0);
  OP_CHECK_NULL_WITH_CONTEXT(context, hostAddress);
  const auto* hostRows = attrs->GetInt(1);
  OP_CHECK_NULL_WITH_CONTEXT(context, hostRows);
  const auto* residentRows = attrs->GetInt(2);
  OP_CHECK_NULL_WITH_CONTEXT(context, residentRows);
  const auto* residentStride = attrs->GetInt(3);
  OP_CHECK_NULL_WITH_CONTEXT(context, residentStride);
  const auto* blockSize = attrs->GetInt(4);
  OP_CHECK_NULL_WITH_CONTEXT(context, blockSize);
  const auto* rowBytes = attrs->GetInt(5);
  OP_CHECK_NULL_WITH_CONTEXT(context, rowBytes);
  const auto* ids = context->GetInputShape(1);
  const auto* deviceIds = context->GetInputShape(2);
  OP_CHECK_NULL_WITH_CONTEXT(context, ids);
  OP_CHECK_NULL_WITH_CONTEXT(context, deviceIds);
  const auto rows = ids->GetOriginShape().GetShapeSize();
  OP_CHECK_IF(rows <= 0 || deviceIds->GetOriginShape().GetShapeSize() != rows || *hostAddress == 0 || *hostRows <= 0 ||
                  *hostRows > INT32_MAX || *residentRows <= 0 || *residentRows > INT32_MAX || *rowBytes != 656 ||
                  *blockSize <= 0 || *blockSize > INT32_MAX || rows % *blockSize ||
                  *residentStride < *blockSize * *rowBytes,
              OP_LOGE(context, "Invalid dense INT8 staging geometry"), return ge::GRAPH_FAILED);
  uint64_t ub = 0;
  platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
  constexpr uint64_t tileRows = 32;
  constexpr uint64_t reserveBytes = 16 * 1024;
  OP_CHECK_IF(tileRows * *rowBytes + tileRows * 8 + reserveBytes > ub, OP_LOGE(context, "Insufficient UB for staging"),
              return ge::GRAPH_FAILED);
  data.set_rows(rows);
  data.set_hostAddress(*hostAddress);
  data.set_hostRows(*hostRows);
  data.set_residentRows(*residentRows);
  data.set_residentStride(*residentStride);
  data.set_blockSize(*blockSize);
  data.set_rowBytes(*rowBytes);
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
IMPL_OP_OPTILING(HisparseStagePrefill).Tiling(TileHisparseStagePrefill);
}  // namespace optiling
