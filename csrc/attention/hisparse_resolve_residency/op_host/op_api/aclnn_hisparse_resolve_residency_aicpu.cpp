/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_hisparse_resolve_residency_aicpu.h"
#include "hisparse_resolve_residency_aicpu.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/make_op_executor.h"
#include "acl/acl_rt.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnHisparseResolveResidencyAicpuGetWorkspaceSize(
    const aclTensor *logical, const aclTensor *hotTable, const aclTensor *requests, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *validRows, const aclTensor *tags,
    const aclTensor *lru, const aclTensor *physical, const aclTensor *resolved, const aclTensor *errors,
    const aclTensor *attention, const aclTensor *counts, const aclTensor *swapHost, const aclTensor *swapDevice,
    const aclTensor *swapCounts, const aclTensor *missMask, const aclTensor *stats, int64_t hostRows,
    int64_t hotBlockSize, int64_t sourceBlockSize, int64_t residentBlockSize, int64_t residentNullBlock,
    int64_t attentionBlockStride, int64_t maxUnionRows, int64_t attentionCapacity, int64_t logicalStride,
    int64_t sourceStride, int64_t residentStride, int64_t hotTableStride, int64_t attentionStride,
    int64_t countsStride, int64_t byteMissMask, uint64_t *workspaceSize, aclOpExecutor **executor)
{
    if (workspaceSize == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "workspaceSize is nullptr");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (executor == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "executor is nullptr");
        return ACLNN_ERR_INNER_NULLPTR;
    }
    L2_DFX_PHASE_1(aclnnHisparseResolveResidencyAicpu,
                   DFX_IN(logical, hotTable, requests, states, source, resident, validRows, hostRows, hotBlockSize,
                          sourceBlockSize, residentBlockSize, residentNullBlock, attentionBlockStride, maxUnionRows,
                          attentionCapacity, logicalStride, sourceStride, residentStride, hotTableStride,
                          attentionStride, countsStride, byteMissMask),
                   DFX_OUT(tags, lru, physical, resolved, errors, attention, counts, swapHost, swapDevice, swapCounts,
                           missMask, stats));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    for (const aclTensor *tensor : {logical, hotTable, tags, lru, physical, resolved, errors}) {
        CHECK_RET(tensor != nullptr, ACLNN_ERR_PARAM_NULLPTR);
    }
    const aclTensor *tensors[] = {logical, hotTable, requests, states, source, resident, validRows, tags,
        lru, physical, resolved, errors, attention, counts, swapHost, swapDevice, swapCounts, missMask, stats};
    for (uint32_t i = 0; i < 19; ++i) {
        if (!tensors[i]) {
            const auto dtype = i == 18 ? op::DataType::DT_INT64 :
                (i == 17 && byteMissMask ? op::DataType::DT_UINT8 : op::DataType::DT_INT32);
            tensors[i] = uniqueExecutor->AllocTensor(op::Shape{0}, dtype);
        }
        CHECK_RET(tensors[i] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // AICPU consumes logical dimensions; preserve the caller's strided
        // storage view and keep the explicit stride attributes unchanged.
        tensors[i]->SetOriginalShape(tensors[i]->GetViewShape());
    }

    auto output = l0op::HisparseResolveResidencyAicpu(
        tensors[0], tensors[1], tensors[2], tensors[3], tensors[4], tensors[5], tensors[6], tensors[7],
        tensors[8], tensors[9], tensors[10], tensors[11], tensors[12], tensors[13], tensors[14], tensors[15],
        tensors[16], tensors[17], tensors[18], hostRows, hotBlockSize, sourceBlockSize,
        residentBlockSize, residentNullBlock, attentionBlockStride, maxUnionRows, attentionCapacity, logicalStride,
        sourceStride, residentStride, hotTableStride, attentionStride, countsStride, byteMissMask,
        uniqueExecutor.get());
    CHECK_RET(output != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

__attribute__((visibility("default"))) aclnnStatus aclnnHisparseResolveResidencyAicpu(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnHisparseResolveResidencyAicpu);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
