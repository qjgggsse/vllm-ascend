// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <ATen/ATen.h>
#include <climits>
#include "../../aclnn_torch_adapter/op_api_common.h"

namespace vllm_ascend::hisparse {
inline void stage_prefill(const at::Tensor& resident, const at::Tensor& host_ids, const at::Tensor& resident_ids,
                          const at::Tensor& destination, int64_t host_address, int64_t host_rows) {
  constexpr int64_t row_bytes = 656;
  TORCH_CHECK(resident.dim() == 3 && resident.scalar_type() == at::kChar && resident.size(2) == row_bytes &&
                  resident.stride(2) == 1 && resident.stride(1) == row_bytes,
              "HiSparse staging requires dense INT8 C8 rows");
  const int64_t block = resident.size(1), rows = host_ids.numel();
  const int64_t resident_rows = resident.size(0) * block, resident_stride = resident.stride(0);
  TORCH_CHECK(block > 0 && resident_stride >= block * row_bytes && resident_rows > 0 && resident_rows <= INT32_MAX &&
                  host_rows > 0 && host_rows <= INT32_MAX && host_address != 0 && rows % block == 0,
              "Invalid HiSparse staging row capacities");
  TORCH_CHECK(host_ids.scalar_type() == at::kInt && resident_ids.scalar_type() == at::kInt &&
                  host_ids.is_contiguous() && resident_ids.is_contiguous() && host_ids.sizes() == resident_ids.sizes(),
              "HiSparse staging indices must match");
  TORCH_CHECK(
      destination.scalar_type() == at::kChar && destination.is_contiguous() && destination.numel() == rows * row_bytes,
      "HiSparse staging output size mismatch");
  TORCH_CHECK(host_ids.device() == resident.device() && resident_ids.device() == resident.device() &&
                  destination.device() == resident.device(),
              "HiSparse staging requires one NPU");
  if (rows == 0) return;
  EXEC_NPU_CMD(aclnnHisparseStagePrefill, resident, host_ids, resident_ids, host_address, host_rows, resident_rows,
               resident_stride, block, row_bytes, destination);
}
}  // namespace vllm_ascend::hisparse
