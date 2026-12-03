// SPDX-License-Identifier: Apache-2.0
// Bounded A2/A3 dense token map with canonical source aliases, vector LRU
// partitioning and first-occurrence miss compaction. The generic resolver
// remains the fallback; LRU partition staging reuses the Attention output.
#pragma once

#include "kernel_operator.h"
#include <cstdint>

namespace vllm_ascend::hisparse::dense_resolver {
using namespace AscendC;
constexpr int32_t kHit = int32_t(0x80000000U);
constexpr int32_t kMiss = 0x40000000;
constexpr int32_t kSlotMask = 0xFFFF;
constexpr int32_t kTile = 256;
constexpr int32_t kMaxResidentColumns = 1024;
constexpr int32_t kPageDictionaryWords = 1280;
constexpr int32_t kOrderBufferBytes = 18432;

template <typename T>
__aicore__ inline T Read(uint64_t address, int64_t index = 0) {
  GlobalTensor<T> tensor;
  tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  return tensor.GetValue(index);
}

template <HardEvent event>
__aicore__ inline void Sync() {
  event_t id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
  SetFlag<event>(id);
  WaitFlag<event>(id);
}

template <typename T>
__aicore__ inline void Store(uint64_t address, int64_t offset, LocalTensor<T> data, uint32_t count) {
  if (!address || !count) return;
  GlobalTensor<T> destination;
  destination.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(address));
  Sync<HardEvent::S_MTE3>();
  DataCopyPad(destination[offset], data, DataCopyExtParams{1, count * uint32_t(sizeof(T)), 0, 0, 0});
  // Scratch is reused immediately, including for sub-32-byte count writes.
  Sync<HardEvent::MTE3_S>();
}

class DenseResolver {
 public:
  __aicore__ inline DenseResolver(const HiSparseArch22Descriptor& descriptor, TPipe& pipe) : d(descriptor) {
    rows = d.geometry[0];
    topk = d.geometry[1];
    hot = d.geometry[2];
    hashSize = d.geometry[8] * 128;
    pipe.InitBuffer(keysBuffer, kPageDictionaryWords * sizeof(int32_t));
    pipe.InitBuffer(valuesBuffer, hashSize * sizeof(int32_t));
    pipe.InitBuffer(tagsBuffer, hot * sizeof(int16_t));
    pipe.InitBuffer(orderBuffer, hot * 2 > kOrderBufferBytes ? hot * 2 : kOrderBufferBytes);
    pipe.InitBuffer(ioBuffer, 2 * kTile * sizeof(int32_t));
    keys = keysBuffer.Get<int32_t>();
    values = valuesBuffer.Get<int32_t>();
    tags = tagsBuffer.Get<int16_t>();
    order = orderBuffer.Get<int32_t>();
    io = ioBuffer.Get<int32_t>();
  }

  __aicore__ inline int32_t Request(int32_t row) const {
    return d.pointers[1] ? Read<int32_t>(d.pointers[1], row) : row;
  }

  // Page tables repeat one entry across geometry[10]/[14] consecutive
  // tokens and the block table across geometry[16] slots, so the last
  // valid entry is cached to drop the dependent GM scalar loads that
  // dominate the fallback path. No in-kernel writer mutates these tables,
  // and request/state stay fixed for the whole group, so the cache is
  // stable between resets at construction time.
  __aicore__ inline void Translate(int32_t token, int32_t& host, int32_t& device) {
    host = token;
    device = -1;
    if (d.pointers[3]) {
      const uint64_t reqTable = d.pointers[3];
      const uint64_t stateTable = d.pointers[4];
      const int64_t reqStride = d.geometry[9];
      const int64_t stateStride = d.geometry[13];
      const int32_t tokenSpan = d.geometry[10];
      const int32_t residentSpan = d.geometry[14];
      int32_t col = token >= 0 ? token / tokenSpan : -1;
      bool valid = token >= 0 && request >= 0 && request < d.geometry[7] && col < d.geometry[8];
      if (valid) {
        int32_t page;
        if (col == reqCol) {
          page = reqPage;
        } else {
          page = Read<int32_t>(reqTable, int64_t(request) * reqStride + col);
          reqCol = col;
          reqPage = page;
        }
        host = page > 0 ? page * tokenSpan + token % tokenSpan : -1;
      } else {
        host = -1;
      }
      if (stateTable) {
        col = token >= 0 ? token / residentSpan : -1;
        valid = token >= 0 && state >= 0 && state < d.geometry[11] && col < d.geometry[12];
        if (valid) {
          int32_t resident;
          if (col == stCol) {
            resident = stPage;
          } else {
            resident = Read<int32_t>(stateTable, int64_t(state) * stateStride + col);
            stCol = col;
            stPage = resident;
          }
          device = resident >= 0 && resident != d.geometry[15] ? resident * residentSpan + token % residentSpan : -1;
        }
      }
    }
    if (host < 0 || host >= d.geometry[3]) host = -1;
  }

  // Canonicalize source-page aliases once, then use a local dense token map.
  // Tiling bounds this path to at most 256 pages of 128 rows.
  // Canonical token indices and Hot slots fit signed int16; positions stay int32.
  __aicore__ inline void InitDenseMap() {
    Sync<HardEvent::S_V>();
    Duplicate(keys, int32_t(-1), kPageDictionaryWords);
    for (int32_t start = 0; start < hashSize; start += 8192) {
      Duplicate(values[start], int32_t(-1), hashSize - start < 8192 ? hashSize - start : 8192);
    }
    Sync<HardEvent::V_S>();
    GlobalTensor<int32_t> source;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(d.pointers[3]));
    const int32_t cols = d.geometry[8];
    Sync<HardEvent::S_MTE2>();
    DataCopyPad(io, source[int64_t(request) * d.geometry[9]], DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    Sync<HardEvent::MTE2_S>();
    for (int32_t col = 0; col < cols; ++col) {
      const int32_t page = io.GetValue(col);
      if (page <= 0 || int64_t(page) * 128 >= d.geometry[3]) continue;
      int32_t h = (uint32_t(page) * 2654435761U) & 511;
      while (keys.GetValue(h) != -1 && keys.GetValue(h) != page) h = (h + 1) & 511;
      if (keys.GetValue(h) == -1) {
        keys.SetValue(h, page);
        keys.SetValue(512 + h, col);
      }
      keys.SetValue(1024 + col, keys.GetValue(512 + h));
    }
  }

  __aicore__ inline int32_t Lookup(int32_t host, bool insert = false, int32_t position = 0) {
    const int32_t page = host / 128;
    int32_t h = (uint32_t(page) * 2654435761U) & 511;
    for (int32_t probe = 0; probe < 512; ++probe) {
      const int32_t key = keys.GetValue(h);
      if (key == page) {
        const int32_t index = keys.GetValue(512 + h) * 128 + host % 128;
        if (values.GetValue(index) == -1) {
          if (!insert) return -1;
          values.SetValue(index, position);
          ++misses;
        }
        return index;
      }
      if (key == -1) return -1;
      h = (h + 1) & 511;
    }
    return -1;
  }

  __aicore__ inline int32_t Physical(int32_t slot) {
    const int32_t blockSpan = d.geometry[16];
    const int32_t col = slot / blockSpan;
    int32_t block;
    if (col == blkCol) {
      block = blkPage;
    } else {
      block = Read<int32_t>(d.pointers[5], int64_t(request) * d.geometry[17] + col);
      blkCol = col;
      blkPage = block;
    }
    return block * blockSpan + slot % blockSpan;
  }

  __aicore__ inline void Scalar(uint64_t address, int64_t index, int32_t value) {
    io.SetValue(0, value);
    Store(address, index, io, 1);
  }

  __aicore__ inline bool PublishResident(bool allowMixed = false, bool translateOnly = false) {
    auto tags = tagsBuffer.Get<int32_t>();
    // Reuse the union scratch before constructing any hash/LRU state.
    // Restrict geometry so all vector integer/fp32 conversions are exact;
    // the general union path retains the full ABI outside this fast path.
    const int32_t cols = d.geometry[8];
    if (!d.pointers[3] || !d.pointers[4] || request < 0 || request >= d.geometry[7] || state >= d.geometry[11] ||
        cols <= 0 || cols > kMaxResidentColumns || cols != d.geometry[12] || cols > hashSize || hot < 3072 ||
        topk < kTile || topk > 2048 || topk % kTile || d.geometry[10] != 128 || d.geometry[14] != 128 ||
        d.geometry[16] != 128)
      return false;
    GlobalTensor<int32_t> source, resident, logical;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(d.pointers[3]));
    resident.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(d.pointers[4]));
    logical.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(d.pointers[0]));
    DataCopyPad(keys, source[int64_t(request) * d.geometry[9]], DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    DataCopyPad(values, resident[int64_t(state) * d.geometry[13]], DataCopyExtParams{1, uint32_t(cols * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    Sync<HardEvent::MTE2_S>();
    bool hasCold = false;
    auto coldPages = tags[kMaxResidentColumns].ReinterpretCast<float>();
    for (int32_t col = 0; col < cols; ++col) {
      int32_t hostPage = keys.GetValue(col), devicePage = values.GetValue(col);
      int64_t host = int64_t(hostPage) * 128;
      if (hostPage <= 0 || host >= int64_t(d.geometry[3]))
        host = -128;
      else if (host + 127 >= int64_t(d.geometry[3]))
        return false;
      int64_t device = devicePage >= 0 && devicePage != int64_t(d.geometry[15]) ? int64_t(devicePage) * 128 : -128;
      const bool cold = host >= 0 && device < 0;
      if (cold && !allowMixed) return false;
      hasCold |= cold;
      if (allowMixed) coldPages.SetValue(col, cold ? 1.0f : 0.0f);
      int64_t mapped = device < 0 ? -128 : int64_t(devicePage) * d.geometry[19];
      if (device > INT32_MAX - 127 || mapped > INT32_MAX - 127) return false;
      if (d.geometry[23] && mapped >= 0) {
        if (mapped >= int64_t(d.geometry[23]))
          mapped = -128;
        else if (mapped + 127 >= int64_t(d.geometry[23]))
          return false;
      }
      keys.SetValue(col, int32_t(host));
      values.SetValue(col, int32_t(device));
      tags.SetValue(col, int32_t(mapped));
    }
    auto token = order;
    auto safe = order[kTile];
    auto column = order[2 * kTile];
    auto offset = order[3 * kTile];
    auto result = order[4 * kTile];
    auto floats = order[5 * kTile].ReinterpretCast<float>();
    auto lower = order[6 * kTile];
    auto upper = order[7 * kTile];
    auto zeros = order[8 * kTile];
    auto mask = order[9 * kTile].ReinterpretCast<uint8_t>();
    auto tokenMask = order[9 * kTile + kTile / 4].ReinterpretCast<uint8_t>();
    Sync<HardEvent::S_V>();
    Duplicate(lower, int32_t(-1), kTile);
    Duplicate(upper, cols * 128 - 1, kTile);
    Duplicate(zeros, int32_t(0), kTile);
    PipeBarrier<PIPE_V>();
    const bool compact = d.geometry[23] != 0;
    if (hasCold && !translateOnly) {
      // Only the request leader enters this path. Prove every live row
      // before publishing anything: a later row may require Hot/LRU
      // mutation and the fallback then owns the entire request output.
      for (int32_t row = first; row < end; ++row) {
        for (int32_t base = 0; base < topk; base += kTile) {
          DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base],
                      DataCopyExtParams{1, uint32_t(kTile * 4), 0, 0, 0},
                      DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
          Sync<HardEvent::MTE2_V>();
          Max(safe, token, zeros, kTile);
          PipeBarrier<PIPE_V>();
          Min(safe, safe, upper, kTile);
          PipeBarrier<PIPE_V>();
          ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), kTile);
          PipeBarrier<PIPE_V>();
          ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), kTile);
          PipeBarrier<PIPE_V>();
          Cast(floats, token, RoundMode::CAST_NONE, kTile);
          PipeBarrier<PIPE_V>();
          CompareScalar(mask, floats, 0.0f, CMPMODE::GE, kTile);
          PipeBarrier<PIPE_V>();
          CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, kTile);
          PipeBarrier<PIPE_V>();
          And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
              mask.ReinterpretCast<uint16_t>(), kTile / 16);
          PipeBarrier<PIPE_V>();
          Gather(floats, coldPages, column.ReinterpretCast<uint32_t>(), 0, uint32_t(kTile));
          PipeBarrier<PIPE_V>();
          CompareScalar(mask, floats, 0.0f, CMPMODE::GT, kTile);
          PipeBarrier<PIPE_V>();
          And(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
              kTile / 16);
          PipeBarrier<PIPE_V>();
          Sync<HardEvent::V_S>();
          auto words = mask.ReinterpretCast<uint32_t>();
          for (int32_t word = 0; word < kTile / 32; ++word) {
            if (words.GetValue(word)) return false;
          }
          Sync<HardEvent::V_MTE2>();
        }
      }
    }
    for (int32_t row = first; row < end; ++row) {
      int32_t count = 0, compactCount = 0;
      for (int32_t base = 0; base < topk; base += kTile) {
        const int32_t n = topk - base < kTile ? topk - base : kTile;
        DataCopyPad(token, logical[int64_t(row) * d.geometry[4] + base], DataCopyExtParams{1, uint32_t(n * 4), 0, 0, 0},
                    DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
        Sync<HardEvent::MTE2_V>();
        // Clamp the Gather address before accessing UB. Original
        // int32 tokens are used only for validity, never as offsets.
        Max(safe, token, zeros, n);
        PipeBarrier<PIPE_V>();
        Min(safe, safe, upper, n);
        PipeBarrier<PIPE_V>();
        ShiftRight(column.ReinterpretCast<uint32_t>(), safe.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(offset.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(7), n);
        PipeBarrier<PIPE_V>();
        Sub(offset, safe, offset, n);
        PipeBarrier<PIPE_V>();
        ShiftLeft(column.ReinterpretCast<uint32_t>(), column.ReinterpretCast<uint32_t>(), uint32_t(2), n);
        PipeBarrier<PIPE_V>();
        // Casting the original token can round large int32 values,
        // but preserves both comparisons against [0, cols*128).
        Cast(floats, token, RoundMode::CAST_NONE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
        PipeBarrier<PIPE_V>();
        CompareScalar(tokenMask, floats, float(cols * 128), CMPMODE::LT, n);
        PipeBarrier<PIPE_V>();
        And(tokenMask.ReinterpretCast<uint16_t>(), tokenMask.ReinterpretCast<uint16_t>(),
            mask.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        for (int32_t kind = 0; kind < (translateOnly ? 2 : 3); ++kind) {
          if (kind == 2 && !d.pointers[9]) continue;
          auto table = kind == 0 ? keys : (kind == 1 ? values : tags);
          Gather(result, table, column.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
          PipeBarrier<PIPE_V>();
          Add(result, result, offset, n);
          PipeBarrier<PIPE_V>();
          Max(result, result, lower, n);
          PipeBarrier<PIPE_V>();
          Select(result.ReinterpretCast<float>(), tokenMask, result.ReinterpretCast<float>(),
                 lower.ReinterpretCast<float>(), SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
          PipeBarrier<PIPE_V>();
          int32_t kept = n;
          bool packed = false;
          if (!translateOnly && ((kind == 1 && !compact) || (kind == 2 && compact))) {
            // Only the sign is tested in fp32. GatherMask copies
            // the original integer payload without rounding IDs.
            Cast(floats, result, RoundMode::CAST_NONE, n);
            PipeBarrier<PIPE_V>();
            CompareScalar(mask, floats, 0.0f, CMPMODE::GE, n);
            PipeBarrier<PIPE_V>();
            Sync<HardEvent::V_S>();
            auto words = mask.ReinterpretCast<uint32_t>();
            for (int32_t word = 0; word < n / 32; ++word) {
              packed |= words.GetValue(word) != UINT32_MAX;
            }
            if (packed) {
              GatherMaskParams params;
              params.repeatTimes = 1;
              params.src0BlockStride = 1;
              params.src0RepeatStride = 8;
              params.src1RepeatStride = 8;
              uint64_t reserved = 0;
              Sync<HardEvent::S_V>();
              GatherMask(io.ReinterpretCast<uint32_t>(), result.ReinterpretCast<uint32_t>(), words, true, uint32_t(n),
                         params, reserved);
              PipeBarrier<PIPE_V>();
              Sync<HardEvent::V_S>();
              kept = int32_t(reserved);
            }
          }
          Sync<HardEvent::V_S>();
          if (kind == 0) {
            Store(d.pointers[10], int64_t(row) * topk + base, result, n);
          } else if (kind == 1) {
            if (!compact) count += kept;
            Store(d.pointers[8], int64_t(row) * topk + base, result, n);
          } else if (compact) {
            Store(d.pointers[9], int64_t(row) * d.geometry[18] + compactCount, packed ? io : result, kept);
            compactCount += kept;
          } else {
            Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, result, n);
          }
          Sync<HardEvent::S_V>();
        }
        if (d.pointers[15] && !translateOnly) {
          Sync<HardEvent::V_S>();
          Store(d.pointers[15], (int64_t(row) * topk + base) * (d.geometry[24] ? 1 : 4),
                zeros.ReinterpretCast<uint8_t>(), n * (d.geometry[24] ? 1 : 4));
        }
        Sync<HardEvent::V_MTE2>();
      }
      Sync<HardEvent::V_S>();
      if (translateOnly) continue;
      if (compact) {
        for (int32_t base = compactCount; base < topk; base += kTile) {
          Store(d.pointers[9], int64_t(row) * d.geometry[18] + base, lower, topk - base < kTile ? topk - base : kTile);
        }
        count = compactCount;
      }
      Scalar(d.pointers[11], int64_t(row) * d.geometry[20], count);
      Scalar(d.pointers[14], row, 0);
      Store(d.pointers[17], int64_t(row) * 8, zeros, 8);
    }
    return true;
  }

  // Union scratch lives in order[] before the LRU permutation. Publication
  // reuses it only after LRU writeback, leaving the UB budget unchanged.
  static constexpr int32_t kVecBase = 0;            // 14 tiles
  static constexpr int32_t kMaskBase = 14 * kTile;  // 4 bit masks
  static constexpr int32_t kPageBase = 16 * kTile;  // two page rows

 private:
  const HiSparseArch22Descriptor& d;
  int32_t rows, topk, hot, hashSize;
  int32_t first = 0, end = 0, request = -1, state = -1;
  int32_t references = 0, misses = 0, error = 0;
  int32_t reqCol = -1, reqPage = 0, stCol = -1, stPage = 0, blkCol = -1, blkPage = 0;
  TBuf<TPosition::VECCALC> keysBuffer, valuesBuffer, tagsBuffer, orderBuffer, ioBuffer;
  LocalTensor<int32_t> keys, values, order, io;
  LocalTensor<int16_t> tags;
};

}  // namespace vllm_ascend::hisparse::dense_resolver
