/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "hisparse_resolve_residency_aicpu.h"
#include "opdev/aicpu/aicpu_task.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"

using namespace op;
namespace l0op {
OP_TYPE_REGISTER(HisparseResolveResidencyAicpu);

const aclTensor *HisparseResolveResidencyAicpu(
    const aclTensor *logical, const aclTensor *hotTable, const aclTensor *requests, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *validRows, const aclTensor *tags,
    const aclTensor *lru, const aclTensor *physical, const aclTensor *resolved, const aclTensor *errors,
    const aclTensor *attention, const aclTensor *counts, const aclTensor *swapHost, const aclTensor *swapDevice,
    const aclTensor *swapCounts, const aclTensor *missMask, const aclTensor *stats, int64_t hostRows,
    int64_t hotBlockSize, int64_t sourceBlockSize, int64_t residentBlockSize, int64_t residentNullBlock,
    int64_t attentionBlockStride, int64_t maxUnionRows, int64_t attentionCapacity, int64_t logicalStride,
    int64_t sourceStride, int64_t residentStride, int64_t hotTableStride, int64_t attentionStride,
    int64_t countsStride, int64_t byteMissMask, aclOpExecutor *executor)
{
    L0_DFX(HisparseResolveResidencyAicpu, logical, hotTable, requests, states, source, resident, validRows, tags, lru,
           physical, resolved, errors, attention, counts, swapHost, swapDevice, swapCounts, missMask, stats, hostRows,
           hotBlockSize, sourceBlockSize, residentBlockSize, residentNullBlock, attentionBlockStride, maxUnionRows,
           attentionCapacity, logicalStride, sourceStride, residentStride, hotTableStride, attentionStride, countsStride,
           byteMissMask);

    static internal::AicpuTaskSpace space("HisparseResolveResidencyAicpu");

    auto ret = ADD_TO_LAUNCHER_LIST_AICPU(
        HisparseResolveResidencyAicpu,
        OP_ATTR_NAMES({"hostRows", "hotBlockSize", "sourceBlockSize", "residentBlockSize", "residentNullBlock",
                       "attentionBlockStride", "maxUnionRows", "attentionCapacity", "logicalStride", "sourceStride",
                       "residentStride", "hotTableStride", "attentionStride", "countsStride", "byteMissMask"}),
        OP_INPUT(logical, hotTable, requests, states, source, resident, validRows),
        OP_OUTPUT(tags, lru, physical, resolved, errors, attention, counts, swapHost, swapDevice, swapCounts, missMask,
                  stats),
        OP_ATTR(hostRows, hotBlockSize, sourceBlockSize, residentBlockSize, residentNullBlock, attentionBlockStride,
                maxUnionRows, attentionCapacity, logicalStride, sourceStride, residentStride, hotTableStride,
                attentionStride, countsStride, byteMissMask));
    OP_CHECK(ret == ACL_SUCCESS,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "HisparseResolveResidencyAicpu ADD_TO_LAUNCHER_LIST_AICPU failed."),
             return nullptr);
    return tags;
}

} // namespace l0op
