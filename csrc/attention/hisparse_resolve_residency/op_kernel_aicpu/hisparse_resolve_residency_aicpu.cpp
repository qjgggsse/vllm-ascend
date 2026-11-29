// SPDX-License-Identifier: Apache-2.0
#include "hisparse_resolve_residency_aicpu.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <unordered_map>
#include <vector>

#include "cpu_kernel_utils.h"
#include "status.h"
#include "../op_kernel/resolver_cpu.h"
#include "../../common/op_kernel/aicpu_common.h"

namespace aicpu {
namespace {
using namespace vllm_ascend::hisparse::cpu;
constexpr char kHisparseResolveResidencyAicpu[] = "HisparseResolveResidencyAicpu";

template <typename T>
T *Data(Tensor *tensor)
{
    return tensor && tensor->NumElements() ? static_cast<T *>(tensor->GetData()) : nullptr;
}

int64_t Dim(Tensor *tensor, int32_t axis)
{
    if (!tensor || !tensor->GetTensorShape()) return 0;
    return tensor->GetTensorShape()->GetDimSize(axis);
}

struct AicpuInputs : Inputs {
    bool Init(CpuKernelContext &ctx)
    {
        logical = Data<int32_t>(ctx.Input(0));
        table = Data<int32_t>(ctx.Input(1));
        requests = Data<int32_t>(ctx.Input(2));
        states = Data<int32_t>(ctx.Input(3));
        source = Data<int32_t>(ctx.Input(4));
        resident = Data<int32_t>(ctx.Input(5));
        live = Data<int32_t>(ctx.Input(6));
        tags = Data<int32_t>(ctx.Output(0));
        lru = Data<int16_t>(ctx.Output(1));
        physical = Data<int32_t>(ctx.Output(2));
        resolved = Data<int32_t>(ctx.Output(3));
        errors = Data<int32_t>(ctx.Output(4));
        attention = Data<int32_t>(ctx.Output(5));
        counts = Data<int32_t>(ctx.Output(6));
        swapHost = Data<int32_t>(ctx.Output(7));
        swapDevice = Data<int32_t>(ctx.Output(8));
        swaps = Data<int32_t>(ctx.Output(9));
        mask = Data<uint8_t>(ctx.Output(10));
        stats = Data<int64_t>(ctx.Output(11));
        rows = Dim(ctx.Input(0), 0);
        topk = Dim(ctx.Input(0), 1);
        hot = Dim(ctx.Output(0), 1);
        stateRows = Dim(ctx.Output(0), 0);
        requestRows = ctx.Input(3) ? ctx.Input(3)->NumElements() : 0;
        tableRows = Dim(ctx.Input(1), 0);
        sourceRows = source ? Dim(ctx.Input(4), 0) : 0;
        sourceCols = source ? Dim(ctx.Input(4), 1) : 0;
        residentRows = resident ? Dim(ctx.Input(5), 0) : 0;
        residentCols = resident ? Dim(ctx.Input(5), 1) : 0;
        bool attrs = GetAttrValue(ctx, "hostRows", hostRows) && GetAttrValue(ctx, "hotBlockSize", hotBlock) &&
            GetAttrValue(ctx, "sourceBlockSize", sourceBlock) && GetAttrValue(ctx, "residentBlockSize", residentBlock) &&
            GetAttrValue(ctx, "residentNullBlock", nullBlock) && GetAttrValue(ctx, "attentionBlockStride", attentionGap) &&
            GetAttrValue(ctx, "maxUnionRows", unionRows) && GetAttrValue(ctx, "attentionCapacity", capacity) &&
            GetAttrValue(ctx, "logicalStride", logicalStride) && GetAttrValue(ctx, "sourceStride", sourceStride) &&
            GetAttrValue(ctx, "residentStride", residentStride) && GetAttrValue(ctx, "hotTableStride", tableStride) &&
            GetAttrValue(ctx, "attentionStride", attentionStride) && GetAttrValue(ctx, "countsStride", countsStride) &&
            GetAttrValue(ctx, "byteMissMask", byteMask);
        return attrs && logical && physical && resolved && errors && rows > 0 && topk > 0 &&
            rows <= INT32_MAX / topk && hot >= topk && hot <= 32768 && hotBlock > 0 &&
            (!source || sourceBlock > 0) && (!resident || residentBlock > 0) &&
            (!stateRows || (tags && lru)) && hostRows > 0 && hostRows <= INT32_MAX &&
            logicalStride >= topk && unionRows > 0 && unionRows <= hot;
    }
};

}  // namespace

uint32_t HisparseResolveResidencyAicpuCpuKernel::Compute(CpuKernelContext &ctx)
{
    AicpuInputs inputs{};
    if (!inputs.Init(ctx)) {
        KERNEL_LOG_ERROR("HiSparse AICPU invalid input geometry or attributes");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int32_t valid = inputs.live ? std::max<int64_t>(0, std::min<int64_t>(inputs.rows, *inputs.live)) : inputs.rows;
    std::vector<Group> groups;
    std::vector<int32_t> rowStates(inputs.rows, -1);
    for (int32_t row = 0; row < inputs.rows;) {
        const int32_t request = row < valid ? (inputs.requests ? inputs.requests[row] : row) : -1;
        int32_t end = row + 1;
        while (inputs.requests && end < valid && inputs.requests[end] == request) ++end;
        int32_t state = request;
        if (inputs.states) state = request >= 0 && request < inputs.requestRows ? inputs.states[request] : -1;
        if (state < 0 || state >= inputs.stateRows || request < 0 || request >= inputs.tableRows) state = -1;
        std::fill(rowStates.begin() + row, rowStates.begin() + end, state);
        groups.push_back({row, end, request, state});
        row = end;
    }
    const uint32_t cpuCount = CpuKernelUtils::GetCPUNum(ctx);
    std::unordered_map<int32_t, int32_t> tails;
    std::vector<int32_t> chains;
    for (int32_t i = 0; i < int32_t(groups.size()); ++i) {
        auto previous = tails.find(groups[i].state);
        if (previous == tails.end()) chains.push_back(i);
        else groups[previous->second].next = i;
        tails[groups[i].state] = i;
    }
    // Fuse independent state chains to avoid a separate translation join.
    // A single state keeps row-level translation to expose more parallel work.
    const bool fused = cpuCount > 1 && chains.size() >= 2;
    if (!fused) {
        auto translate = [&](int64_t start, int64_t end) {
            for (int64_t row = start; row < end; ++row) TranslateRow(inputs, int32_t(row), rowStates[row]);
        };
        if (inputs.rows < 2 || cpuCount < 2) translate(0, inputs.rows);
        else {
            const auto status = CpuKernelUtils::ParallelFor(ctx, inputs.rows, 1, translate);
            if (status != KERNEL_STATUS_OK) return status;
        }
        for (auto &group : groups) {
            for (int32_t row = group.first; row < group.end; ++row) {
                group.references += inputs.errors[int64_t(row) * 8];
                inputs.errors[int64_t(row) * 8] = 0;
            }
        }
    }
    std::atomic<int64_t> nextChain{0};
    auto resolve = [&](int64_t, int64_t) {
        // Scratch is worker-local and invocation-scoped. The dynamic queue
        // balances unrelated states while aliases retain their original order.
        Resolver resolver{inputs};
        for (int64_t chain = nextChain.fetch_add(1, std::memory_order_relaxed);
             chain < int64_t(chains.size()); chain = nextChain.fetch_add(1, std::memory_order_relaxed)) {
            for (int32_t i = chains[chain]; i >= 0; i = groups[i].next) {
                auto &group = groups[i];
                if (fused) TranslateGroup(inputs, group);
                if (group.references) resolver.Resolve(group);
            }
        }
    };
    if (chains.size() < 2 || cpuCount < 2) resolve(0, chains.size());
    else {
        const auto workers = std::min<int64_t>(cpuCount, chains.size());
        const auto status = CpuKernelUtils::ParallelFor(ctx, workers, 1, resolve);
        if (status != KERNEL_STATUS_OK) return status;
    }
    // Parallel tasks only write disjoint error rows. Accumulate once with
    // int64 arithmetic after joining, preserving carry and graph replay.
    if (inputs.stats) {
        int64_t hits = 0, misses = 0;
        for (const auto &group : groups) {
            hits += inputs.errors[int64_t(group.first) * 8 + 1];
            misses += inputs.errors[int64_t(group.first) * 8 + 2];
        }
        inputs.stats[0] += hits;
        inputs.stats[1] += misses;
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kHisparseResolveResidencyAicpu, HisparseResolveResidencyAicpuCpuKernel);
}  // namespace aicpu
