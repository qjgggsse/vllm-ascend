// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "cpu_kernel.h"

namespace aicpu {
// Resolve metadata on AICPU; payload refill still consumes the completed plan.
class HisparseResolveResidencyAicpuCpuKernel : public CpuKernel {
public:
    uint32_t Compute(CpuKernelContext &ctx) override;
};
}  // namespace aicpu
