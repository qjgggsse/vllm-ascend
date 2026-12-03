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
