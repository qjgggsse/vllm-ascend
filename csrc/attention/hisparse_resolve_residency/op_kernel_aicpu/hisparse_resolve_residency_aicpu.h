// SPDX-License-Identifier: Apache-2.0
// AICPU implementation of the Core HiSparse request-union resolver.
// Runs on the AICPU compute unit, physically parallel to the AIV that executes
// the Galther KV gather. This overlap is the P1 masking mechanism: while the
// AICPU resolves residency (Translate + hash union + LRU eviction), the AIV
// can already pull miss rows into the Hot cache, so the total decode step
// time becomes max(Resolver, Galther) instead of their sum.
//
// The CpuKernel reads GM tensors directly via their data pointers. There is
// no UB scratch, no MTE2/V barrier, and no SetBlockDim: the AICPU executes
// the same scalar request-union algorithm as the arch22 AIV path, but on a
// general-purpose core where per-token GM scalar loads are cheap and no
// vector pipeline must be synchronized.
#pragma once

#include <cstdint>
#include <vector>
#include "cpu_context.h"
#include "cpu_kernel.h"
#include "cpu_tensor.h"
#include "../../common/op_kernel/aicpu_common.h"

namespace aicpu {

// Geometry mirrors HiSparseArch22Descriptor (pointers + geometry) so the
// host-side aclnn adapter can fill it from the registered op arguments.
struct HisparseResolverDesc {
    int64_t pointers[19];
    int64_t geometry[25];
};

class HisparseResolveResidencyAicpuCpuKernel : public CpuKernel {
public:
    HisparseResolveResidencyAicpuCpuKernel() = default;
    ~HisparseResolveResidencyAicpuCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext &ctx) override;

private:
    bool Prepare(CpuKernelContext &ctx);
    int32_t ReadI32(const Tensor *t, int64_t index) const;
    int16_t ReadI16(const Tensor *t, int64_t index) const;
    void WriteI32(Tensor *t, int64_t index, int32_t value) const;
    int32_t HashSlot(int32_t key, int32_t size) const;
    int32_t Lookup(const std::vector<int32_t> &keys, int32_t key, int32_t size) const;
    void Translate(int32_t token, int32_t &host, int32_t &device);
    int32_t Physical(int32_t slot);
    void Process();

    HisparseResolverDesc d_;
    const Tensor *logical_ = nullptr;
    const Tensor *hotTable_ = nullptr;
    const Tensor *requests_ = nullptr;
    const Tensor *states_ = nullptr;
    const Tensor *source_ = nullptr;
    const Tensor *resident_ = nullptr;
    const Tensor *validRows_ = nullptr;
    Tensor *tags_ = nullptr;
    Tensor *lru_ = nullptr;
    Tensor *physical_ = nullptr;
    Tensor *resolved_ = nullptr;
    Tensor *errors_ = nullptr;
    Tensor *attention_ = nullptr;
    Tensor *counts_ = nullptr;
    Tensor *swapHost_ = nullptr;
    Tensor *swapDevice_ = nullptr;
    Tensor *swapCounts_ = nullptr;
    Tensor *missMask_ = nullptr;
    Tensor *stats_ = nullptr;

    int32_t rows_ = 0;
    int32_t topk_ = 0;
    int32_t hot_ = 0;
    int32_t hashSize_ = 0;
    int32_t first_ = 0;
    int32_t end_ = 0;
    int32_t request_ = -1;
    int32_t state_ = -1;
    int32_t references_ = 0;
    int32_t misses_ = 0;
    int32_t error_ = 0;
    // Single-entry page/block caches (same pattern as the arch22 AIV path).
    int32_t reqCol_ = -1;
    int32_t reqPage_ = 0;
    int32_t stCol_ = -1;
    int32_t stPage_ = 0;
    int32_t blkCol_ = -1;
    int32_t blkPage_ = 0;
};

} // namespace aicpu
