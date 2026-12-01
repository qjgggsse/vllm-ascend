// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#include "kernel_operator.h"
#include "hisparse_host_transfer.h"
using namespace AscendC;
extern "C" __global__ __aicore__ void HiSparseMappedTransfer(HiSparseMetadataTransfer p) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  constexpr uint32_t tile = 4096;
  TPipe pipe;
  TBuf<TPosition::VECCALC> buf;
  pipe.InitBuffer(buf, tile);
  auto data = buf.Get<uint8_t>();
  uint32_t base = 0;
  for (uint32_t i = 0; i < p.count; ++i) {
    GlobalTensor<uint8_t> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.source[i]));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(p.destination[i]));
    uint32_t tiles = (p.bytes[i] + tile - 1) / tile;
    uint32_t first = (GetBlockIdx() + p.cores - base % p.cores) % p.cores;
    for (uint32_t chunk = first; chunk < tiles; chunk += p.cores) {
      uint64_t offset = uint64_t(chunk) * tile;
      uint32_t bytes = p.bytes[i] - offset < tile ? p.bytes[i] - offset : tile;
      DataCopyPad(data, src[offset], DataCopyExtParams{1, bytes, 0, 0, 0},
                  DataCopyPadExtParams<uint8_t>{false, 0, 0, 0});
      SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
      DataCopyPad(dst[offset], data, DataCopyExtParams{1, bytes, 0, 0, 0});
      SetFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
      WaitFlag<HardEvent::MTE3_MTE2>(EVENT_ID0);
    }
    base += tiles;
  }
}
extern "C" void LaunchHiSparseMappedTransfer(HiSparseMetadataTransfer p, void* stream) {
  HiSparseMappedTransfer<<<p.cores, nullptr, stream>>>(p);
}
