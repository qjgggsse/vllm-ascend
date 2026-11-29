/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ACLNN_HISPARSE_RESOLVE_RESIDENCY_AICPU_H
#define ACLNN_HISPARSE_RESOLVE_RESIDENCY_AICPU_H

#include "aclnn/aclnn_base.h"

#ifdef __cplusplus
extern "C" {
#endif

__attribute__((visibility("default"))) aclnnStatus aclnnHisparseResolveResidencyAicpuGetWorkspaceSize(
    const aclTensor *logical, const aclTensor *hotTable, const aclTensor *requests, const aclTensor *states,
    const aclTensor *source, const aclTensor *resident, const aclTensor *validRows, const aclTensor *tags,
    const aclTensor *lru, const aclTensor *physical, const aclTensor *resolved, const aclTensor *errors,
    const aclTensor *attention, const aclTensor *counts, const aclTensor *swapHost, const aclTensor *swapDevice,
    const aclTensor *swapCounts, const aclTensor *missMask, const aclTensor *stats, int64_t hostRows,
    int64_t hotBlockSize, int64_t sourceBlockSize, int64_t residentBlockSize, int64_t residentNullBlock,
    int64_t attentionBlockStride, int64_t maxUnionRows, int64_t attentionCapacity, int64_t logicalStride,
    int64_t sourceStride, int64_t residentStride, int64_t hotTableStride, int64_t attentionStride,
    int64_t countsStride, int64_t byteMissMask, uint64_t *workspaceSize, aclOpExecutor **executor);

__attribute__((visibility("default"))) aclnnStatus aclnnHisparseResolveResidencyAicpu(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif // ACLNN_HISPARSE_RESOLVE_RESIDENCY_AICPU_H
