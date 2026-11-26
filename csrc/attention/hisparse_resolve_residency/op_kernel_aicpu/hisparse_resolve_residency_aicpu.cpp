// SPDX-License-Identifier: Apache-2.0
// AICPU CpuKernel implementation of the HiSparse request-union resolver.
// Mirrors the arch22 AIV algorithm (arch22/hisparse_resolver_kernel.h) but
// runs on the AICPU: GM tensors are read directly via CpuKernelContext,
// there is no UB scratch, no MTE2/V pipeline barriers, and no SetBlockDim.
// The AICPU and AIV are physically parallel compute units, so this kernel
// overlaps with the AIV Galther gather (P1 masking).
#include "hisparse_resolve_residency_aicpu.h"

#include <algorithm>
#include "log.h"

namespace aicpu {

namespace {
constexpr int32_t kHit = int32_t(0x80000000U);
constexpr int32_t kMiss = 0x40000000;
constexpr int32_t kSlotMask = 0xFFFF;

int32_t Min32(int32_t a, int32_t b) { return a < b ? a : b; }
int32_t Max32(int32_t a, int32_t b) { return a > b ? a : b; }
} // namespace

int32_t HisparseResolveResidencyAicpuCpuKernel::ReadI32(const Tensor *t, int64_t index) const
{
    if (t == nullptr || t->GetData() == nullptr) return 0;
    auto *p = static_cast<const int32_t *>(t->GetData());
    return p[index];
}

int16_t HisparseResolveResidencyAicpuCpuKernel::ReadI16(const Tensor *t, int64_t index) const
{
    if (t == nullptr || t->GetData() == nullptr) return 0;
    auto *p = static_cast<const int16_t *>(t->GetData());
    return p[index];
}

void HisparseResolveResidencyAicpuCpuKernel::WriteI32(Tensor *t, int64_t index, int32_t value) const
{
    if (t == nullptr || t->GetData() == nullptr) return;
    auto *p = static_cast<int32_t *>(t->GetData());
    p[index] = value;
}

int32_t HisparseResolveResidencyAicpuCpuKernel::HashSlot(int32_t key, int32_t size) const
{
    const uint32_t mixed = uint32_t(key) * 2654435761U;
    return (size & (size - 1)) == 0 ? int32_t(mixed & (size - 1))
                                    : int32_t((uint64_t(mixed) * uint32_t(size)) >> 32);
}

int32_t HisparseResolveResidencyAicpuCpuKernel::Lookup(const std::vector<int32_t> &keys, int32_t key,
                                                       int32_t size) const
{
    int32_t h = HashSlot(key, size);
    for (int32_t probe = 0; probe < size; ++probe) {
        int32_t old = keys[h];
        if (old == key) return h;
        if (old == -1) return -1;
        h = h + 1 == size ? 0 : h + 1;
    }
    return -1;
}

void HisparseResolveResidencyAicpuCpuKernel::Translate(int32_t token, int32_t &host, int32_t &device)
{
    host = token;
    device = -1;
    if (source_ == nullptr || source_->GetData() == nullptr) return;
    const int64_t reqStride = d_.geometry[9];
    const int64_t stateStride = d_.geometry[13];
    const int32_t tokenSpan = int32_t(d_.geometry[10]);
    const int32_t residentSpan = int32_t(d_.geometry[14]);
    int32_t col = token >= 0 ? token / tokenSpan : -1;
    bool valid = token >= 0 && request_ >= 0 && request_ < d_.geometry[7] && col < d_.geometry[8];
    if (valid) {
        int32_t page;
        if (col == reqCol_) {
            page = reqPage_;
        } else {
            page = ReadI32(source_, int64_t(request_) * reqStride + col);
            reqCol_ = col;
            reqPage_ = page;
        }
        host = page > 0 ? page * tokenSpan + token % tokenSpan : -1;
    } else {
        host = -1;
    }
    if (resident_ != nullptr && resident_->GetData() != nullptr) {
        col = token >= 0 ? token / residentSpan : -1;
        valid = token >= 0 && state_ >= 0 && state_ < d_.geometry[11] && col < d_.geometry[12];
        if (valid) {
            int32_t resident;
            if (col == stCol_) {
                resident = stPage_;
            } else {
                resident = ReadI32(resident_, int64_t(state_) * stateStride + col);
                stCol_ = col;
                stPage_ = resident;
            }
            device = resident >= 0 && resident != d_.geometry[15]
                         ? resident * residentSpan + token % residentSpan : -1;
        }
    }
    if (host < 0 || host >= d_.geometry[3]) host = -1;
}

int32_t HisparseResolveResidencyAicpuCpuKernel::Physical(int32_t slot)
{
    const int32_t blockSpan = int32_t(d_.geometry[16]);
    const int32_t col = slot / blockSpan;
    int32_t block;
    if (col == blkCol_) {
        block = blkPage_;
    } else {
        block = ReadI32(hotTable_, int64_t(request_) * d_.geometry[17] + col);
        blkCol_ = col;
        blkPage_ = block;
    }
    return block * blockSpan + slot % blockSpan;
}

bool HisparseResolveResidencyAicpuCpuKernel::Prepare(CpuKernelContext &ctx)
{
    logical_ = ctx.Input(0);
    hotTable_ = ctx.Input(1);
    requests_ = ctx.Input(2);
    states_ = ctx.Input(3);
    source_ = ctx.Input(4);
    resident_ = ctx.Input(5);
    validRows_ = ctx.Input(6);
    tags_ = ctx.Output(0);
    lru_ = ctx.Output(1);
    physical_ = ctx.Output(2);
    resolved_ = ctx.Output(3);
    errors_ = ctx.Output(4);
    attention_ = ctx.Output(5);
    counts_ = ctx.Output(6);
    swapHost_ = ctx.Output(7);
    swapDevice_ = ctx.Output(8);
    swapCounts_ = ctx.Output(9);
    missMask_ = ctx.Output(10);
    stats_ = ctx.Output(11);

    auto *logicalTensor = logical_;
    if (logicalTensor == nullptr || logicalTensor->GetData() == nullptr) {
        KERNEL_LOG_ERROR("HisparseResolveResidencyAicpu: logical input is null");
        return false;
    }
    auto logicalShape = logicalTensor->GetTensorShape();
    if (logicalShape == nullptr) {
        KERNEL_LOG_ERROR("HisparseResolveResidencyAicpu: logical shape is null");
        return false;
    }
    rows_ = int32_t(logicalShape->GetDimSize(0));
    topk_ = int32_t(logicalShape->GetDimSize(1));
    auto *tagTensor = tags_;
    if (tagTensor == nullptr || tagTensor->GetData() == nullptr) {
        KERNEL_LOG_ERROR("HisparseResolveResidencyAicpu: tag output is null");
        return false;
    }
    auto tagShape = tagTensor->GetTensorShape();
    if (tagShape == nullptr) {
        KERNEL_LOG_ERROR("HisparseResolveResidencyAicpu: tag shape is null");
        return false;
    }
    hot_ = int32_t(tagShape->GetDimSize(1));
    hashSize_ = int32_t(d_.geometry[22]);
    return rows_ > 0 && topk_ > 0 && hot_ > 0 && hashSize_ > 0;
}

void HisparseResolveResidencyAicpuCpuKernel::Process()
{
    first_ = 0;
    int32_t validRows = rows_;
    if (validRows_ != nullptr && validRows_->GetData() != nullptr) {
        int32_t v = ReadI32(validRows_, 0);
        validRows = v < 0 ? 0 : (v > rows_ ? rows_ : v);
    }
    request_ = 0 < validRows ? (requests_ != nullptr ? ReadI32(requests_, 0) : 0) : -1;
    end_ = 1;
    state_ = request_;
    if (states_ != nullptr && states_->GetData() != nullptr) {
        state_ = request_ >= 0 && request_ < d_.geometry[5] ? ReadI32(states_, request_) : -1;
    }
    while (requests_ != nullptr && end_ < validRows && ReadI32(requests_, end_) == request_) ++end_;

    const int32_t logicalBase = 0;
    const int64_t logicalStride = d_.geometry[4];
    int32_t position = 0;
    references_ = 0;
    // Build the cold union: collect every (device<0, host>=0) reference.
    std::vector<int32_t> keys(hashSize_, -1);
    std::vector<int32_t> values(hashSize_, 0x7FFFFFFF);
    for (int32_t row = first_; row < end_; ++row) {
        for (int32_t col = 0; col < topk_; ++col) {
            int32_t host, device;
            Translate(ReadI32(logical_, int64_t(row) * logicalStride + col), host, device);
            if (device < 0 && host >= 0) {
                ++references_;
                int32_t h = HashSlot(host, hashSize_);
                bool inserted = false;
                for (int32_t probe = 0; probe < hashSize_; ++probe) {
                    int32_t old = keys[h];
                    if (old == -1) {
                        keys[h] = host;
                        values[h] = position;
                        inserted = true;
                        break;
                    }
                    if (old == host) {
                        if (values[h] > position) values[h] = position;
                        inserted = true;
                        break;
                    }
                    h = h + 1 == hashSize_ ? 0 : h + 1;
                }
                if (!inserted) error_ = -1;
            }
            ++position;
        }
    }
    if (references_ == 0 || error_) {
        // No cold references or hash overflow: publish all -1.
        for (int32_t row = first_; row < end_; ++row) {
            for (int32_t col = 0; col < topk_; ++col) {
                WriteI32(physical_, int64_t(row) * topk_ + col, -1);
                if (attention_ != nullptr) WriteI32(attention_, int64_t(row) * topk_ + col, -1);
            }
            if (counts_ != nullptr) WriteI32(counts_, int64_t(row) * d_.geometry[20], 0);
            if (swapCounts_ != nullptr) WriteI32(swapCounts_, row, 0);
        }
        return;
    }

    // Load the current state's hot tags and LRU order.
    std::vector<int32_t> tags(hot_, -1);
    if (tags_ != nullptr && tags_->GetData() != nullptr) {
        auto *tp = static_cast<const int32_t *>(tags_->GetData());
        for (int32_t s = 0; s < hot_; ++s) tags[s] = tp[int64_t(state_) * hot_ + s];
    }
    std::vector<int16_t> lru(hot_, 0);
    if (lru_ != nullptr && lru_->GetData() != nullptr) {
        auto *lp = static_cast<const int16_t *>(lru_->GetData());
        for (int32_t s = 0; s < hot_; ++s) lru[s] = lp[int64_t(state_) * hot_ + s];
    }

    // Mark hits: for each hot slot, if its host is in the union, record kHit|slot.
    int32_t hits = 0;
    int32_t evictable = 0;
    std::vector<int32_t> order(hot_, 0);
    for (int32_t p = 0; p < hot_; ++p) {
        int32_t slot = lru[p];
        if (slot < 0 || slot >= hot_) {
            error_ = -1;
            break;
        }
        int32_t host = tags[slot];
        bool hit = false;
        if (host >= 0) {
            int32_t h = Lookup(keys, host, hashSize_);
            if (h >= 0) {
                hit = true;
                int32_t value = kHit | slot;
                if (values[h] > value) values[h] = value;
            }
        }
        order[hit ? hits++ : hot_ - 1 - evictable++] = slot;
    }
    int32_t totalMisses = 0;
    for (int32_t h = 0; h < hashSize_; ++h) {
        if (keys[h] >= 0 && values[h] >= 0) ++totalMisses;
    }
    if (hits + totalMisses > d_.geometry[21] || hits + totalMisses > hot_) {
        error_ = hits + totalMisses;
    }
    if (error_) {
        for (int32_t row = first_; row < end_; ++row) {
            for (int32_t col = 0; col < topk_; ++col) {
                WriteI32(physical_, int64_t(row) * topk_ + col, -1);
                if (attention_ != nullptr) WriteI32(attention_, int64_t(row) * topk_ + col, -1);
            }
            if (counts_ != nullptr) WriteI32(counts_, int64_t(row) * d_.geometry[20], 0);
            if (swapCounts_ != nullptr) WriteI32(swapCounts_, row, 0);
        }
        return;
    }

    // Evict: assign each miss to the lowest-ranked evictable slot.
    int32_t rank = 0;
    position = 0;
    const int64_t swapBase = int64_t(first_) * topk_;
    for (int32_t row = first_; row < end_; ++row) {
        for (int32_t col = 0; col < topk_; ++col) {
            int32_t host, device;
            Translate(ReadI32(logical_, int64_t(row) * logicalStride + col), host, device);
            int32_t h = device < 0 && host >= 0 ? Lookup(keys, host, hashSize_) : -1;
            if (h >= 0 && values[h] == position) {
                int32_t slot = order[hot_ - 1 - rank];
                values[h] = kMiss | slot;
                tags[slot] = host;
                if (swapHost_ != nullptr) WriteI32(swapHost_, swapBase + rank, host);
                if (swapDevice_ != nullptr) WriteI32(swapDevice_, swapBase + rank, Physical(slot));
                ++rank;
            }
            ++position;
        }
    }
    // Publish updated tags and LRU back to GM.
    if (tags_ != nullptr && tags_->GetData() != nullptr) {
        auto *tp = static_cast<int32_t *>(tags_->GetData());
        for (int32_t s = 0; s < hot_; ++s) tp[int64_t(state_) * hot_ + s] = tags[s];
    }
    int32_t remaining = hot_ - hits - totalMisses;
    if (lru_ != nullptr && lru_->GetData() != nullptr) {
        auto *lp = static_cast<int16_t *>(lru_->GetData());
        for (int32_t p = 0; p < hot_; ++p) {
            int32_t source = p < remaining ? hot_ - 1 - totalMisses - p
                : (p < remaining + totalMisses ? hot_ - 1 - (p - remaining) : p - remaining - totalMisses);
            lp[int64_t(state_) * hot_ + p] = int16_t(order[source]);
        }
    }

    // Publish physical/resolved/attention/counts for every row.
    const int32_t blockSpan = int32_t(d_.geometry[16]);
    const int64_t attentionStride = d_.geometry[18];
    const int64_t attentionGap = d_.geometry[19];
    const int64_t attentionCapacity = d_.geometry[23];
    const bool compact = attentionCapacity != 0;
    for (int32_t row = first_; row < end_; ++row) {
        int32_t count = 0;
        int32_t compactCount = 0;
        for (int32_t col = 0; col < topk_; ++col) {
            int64_t index = int64_t(row) * topk_ + col;
            int32_t host, device;
            Translate(ReadI32(logical_, int64_t(row) * logicalStride + col), host, device);
            if (device < 0 && host >= 0) {
                int32_t h = Lookup(keys, host, hashSize_);
                device = h >= 0 ? Physical(values[h] & kSlotMask) : -1;
            }
            if (error_) device = -1;
            WriteI32(physical_, index, device);
            if (resolved_ != nullptr) WriteI32(resolved_, index, host);
            if (attention_ != nullptr) {
                int64_t mapped = device < 0 ? -1
                    : int64_t(device / blockSpan) * attentionGap + device % blockSpan;
                if (!compact) {
                    WriteI32(attention_, index, int32_t(mapped));
                } else if (mapped >= 0 && mapped < attentionCapacity) {
                    WriteI32(attention_, int64_t(row) * attentionStride + compactCount, int32_t(mapped));
                    ++compactCount;
                }
            }
            if (device >= 0) ++count;
        }
        if (compact) {
            for (int32_t c = compactCount; c < topk_; ++c) {
                WriteI32(attention_, int64_t(row) * attentionStride + c, -1);
            }
            count = compactCount;
        }
        if (counts_ != nullptr) WriteI32(counts_, int64_t(row) * d_.geometry[20], count);
        int32_t swaps = totalMisses - (row - first_) * topk_;
        swaps = swaps < 0 ? 0 : (swaps > topk_ ? topk_ : swaps);
        if (swapCounts_ != nullptr) WriteI32(swapCounts_, row, error_ ? 0 : swaps);
        if (errors_ != nullptr) {
            for (int32_t i = 0; i < 8; ++i) WriteI32(errors_, int64_t(row) * 8 + i, 0);
            if (row == first_) {
                WriteI32(errors_, int64_t(row) * 8, error_);
                WriteI32(errors_, int64_t(row) * 8 + 1, error_ ? 0 : references_ - totalMisses);
                WriteI32(errors_, int64_t(row) * 8 + 2, error_ ? 0 : totalMisses);
            }
        }
    }
    if (missMask_ != nullptr && missMask_->GetData() != nullptr) {
        const bool byteMask = d_.geometry[24] != 0;
        for (int32_t row = first_; row < end_; ++row) {
            for (int32_t col = 0; col < topk_; ++col) {
                int64_t index = int64_t(row) * topk_ + col;
                int32_t host = resolved_ != nullptr ? ReadI32(resolved_, index) : -1;
                bool miss = false;
                if (!error_ && host >= 0) {
                    int32_t h = Lookup(keys, host, hashSize_);
                    miss = h >= 0 && (values[h] & kMiss) && values[h] >= 0;
                    if (miss) {
                        for (int32_t earlier = first_; earlier <= row && miss; ++earlier) {
                            int32_t limit = earlier == row ? col : topk_;
                            for (int32_t c = 0; c < limit; ++c) {
                                int32_t oh, od;
                                Translate(ReadI32(logical_, int64_t(earlier) * logicalStride + c), oh, od);
                                if (od < 0 && oh == host) {
                                    miss = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (byteMask) {
                    auto *mp = static_cast<uint8_t *>(missMask_->GetData());
                    mp[index] = uint8_t(miss ? 1 : 0);
                } else {
                    WriteI32(missMask_, index, miss ? 1 : 0);
                }
            }
        }
    }
    if (stats_ != nullptr && stats_->GetData() != nullptr) {
        auto *sp = static_cast<int64_t *>(stats_->GetData());
        sp[0] += int64_t(references_ - totalMisses);
        sp[1] += int64_t(totalMisses);
    }
}

uint32_t HisparseResolveResidencyAicpuCpuKernel::Compute(CpuKernelContext &ctx)
{
    if (!Prepare(ctx)) {
        KERNEL_LOG_ERROR("HisparseResolveResidencyAicpu: Prepare failed");
        return 1;
    }
    // Read geometry attributes. The aclnn adapter packs them into the desc.
    // AicpuTaskSpace passes attrs through OP_ATTR_NAMES; here we read them
    // from the context attributes (set by the host launcher).
    for (int32_t i = 0; i < 25; ++i) d_.geometry[i] = 0;
    d_.geometry[0] = rows_;
    d_.geometry[1] = topk_;
    d_.geometry[2] = hot_;
    d_.geometry[22] = hashSize_;
    // Geometry indices 3..21, 23, 24 come from attributes, matching the
    // OP_ATTR_NAMES declared in the l0op adapter. GetAttrValueOpt mirrors
    // the reference AICPU metadata op pattern (sparse_flash_mla_metadata).
    GetAttrValueOpt(ctx, "hostRows", d_.geometry[3]);
    GetAttrValueOpt(ctx, "logicalStride", d_.geometry[4]);
    GetAttrValueOpt(ctx, "stateIndexCount", d_.geometry[5]);
    GetAttrValueOpt(ctx, "tagRows", d_.geometry[6]);
    GetAttrValueOpt(ctx, "sourceRows", d_.geometry[7]);
    GetAttrValueOpt(ctx, "sourceColumns", d_.geometry[8]);
    GetAttrValueOpt(ctx, "sourceStride", d_.geometry[9]);
    GetAttrValueOpt(ctx, "sourceBlockSize", d_.geometry[10]);
    GetAttrValueOpt(ctx, "residentRows", d_.geometry[11]);
    GetAttrValueOpt(ctx, "residentColumns", d_.geometry[12]);
    GetAttrValueOpt(ctx, "residentStride", d_.geometry[13]);
    GetAttrValueOpt(ctx, "residentBlockSize", d_.geometry[14]);
    GetAttrValueOpt(ctx, "residentNullBlock", d_.geometry[15]);
    GetAttrValueOpt(ctx, "hotBlockSize", d_.geometry[16]);
    GetAttrValueOpt(ctx, "hotTableStride", d_.geometry[17]);
    GetAttrValueOpt(ctx, "attentionStride", d_.geometry[18]);
    GetAttrValueOpt(ctx, "attentionBlockStride", d_.geometry[19]);
    GetAttrValueOpt(ctx, "countsStride", d_.geometry[20]);
    GetAttrValueOpt(ctx, "maxUnionRows", d_.geometry[21]);
    GetAttrValueOpt(ctx, "attentionCapacity", d_.geometry[23]);
    GetAttrValueOpt(ctx, "byteMissMask", d_.geometry[24]);

    Process();
    return 0;
}

} // namespace aicpu
