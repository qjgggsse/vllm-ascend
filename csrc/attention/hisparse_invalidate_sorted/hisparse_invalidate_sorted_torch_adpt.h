// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include <climits>
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::hisparse {
inline void invalidate_sorted(const at::Tensor& groups, const at::Tensor& keys, int64_t states, int64_t region) {
  constexpr int64_t max_keys = 8192, max_states = 1 << 20, max_region = 32768;
  TORCH_CHECK(groups.scalar_type() == at::kLong && keys.scalar_type() == at::kLong && groups.dim() == 1 &&
                  keys.dim() == 1 && groups.is_contiguous() && keys.is_contiguous(),
              "HiSparse sorted invalidation requires contiguous int64 vectors");
  TORCH_CHECK(groups.device() == keys.device() && keys.numel() <= max_keys && states >= 0 && states < max_states &&
                  region >= 0 && region <= max_region,
              "Invalid HiSparse sorted invalidation geometry");
  if (!groups.numel() || !keys.numel() || !states || !region) return;
  // Tables point at runtime-owned tag rows. Keep the group table as the
  // in-place ACLNN output; its pointer values themselves remain unchanged.
  EXEC_NPU_CMD(aclnnHisparseInvalidateSorted, groups, keys, states, region, groups);
}
}  // namespace vllm_ascend::hisparse
