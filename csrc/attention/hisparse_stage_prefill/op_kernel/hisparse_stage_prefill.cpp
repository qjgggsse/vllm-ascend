// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
template <HardEvent event>
__aicore__ inline void Fence() {
  const auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(event));
  SetFlag<event>(id);
  WaitFlag<event>(id);
}
// Each staged page has consecutive destination rows. Coalesce only after
// checking every source row; partial resident pages retain the row fallback.
extern "C" __global__ __aicore__ void hisparse_stage_prefill(GM_ADDR resident, GM_ADDR hostIds, GM_ADDR residentIds,
                                                             GM_ADDR destination, GM_ADDR workspace, GM_ADDR tiling) {
  GET_TILING_DATA(data, tiling);
  const uint64_t hostAddress = data.hostAddress;
  const int64_t rows = data.rows, hostRows = data.hostRows, residentRows = data.residentRows;
  const int64_t residentStride = data.residentStride;
  const uint32_t block = data.blockSize, rowBytes = data.rowBytes;
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  TPipe pipe;
  constexpr uint32_t tile = 32;
  TBuf<TPosition::VECCALC> payloadBuffer, indexBuffer;
  pipe.InitBuffer(payloadBuffer, (tile * rowBytes + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE);
  pipe.InitBuffer(indexBuffer, tile * 8);
  auto payload = payloadBuffer.Get<uint8_t>();
  auto ids = indexBuffer.Get<int32_t>();
  GlobalTensor<int32_t> hostIndex, deviceIndex;
  hostIndex.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(hostIds));
  deviceIndex.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(residentIds));
  GlobalTensor<uint8_t> host, device, dst;
  host.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(hostAddress));
  device.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(resident));
  dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(destination));
  for (int64_t start = GetBlockIdx() * tile; start < rows; start += GetBlockNum() * tile) {
    uint32_t count = rows - start < tile ? rows - start : tile;
    Fence<HardEvent::S_MTE2>();
    DataCopyPad(ids, hostIndex[start], {1, count * 4, 0, 0, 0}, {false, 0, 0, 0});
    DataCopyPad(ids[tile], deviceIndex[start], {1, count * 4, 0, 0, 0}, {false, 0, 0, 0});
    Fence<HardEvent::MTE2_S>();
    uint32_t i = 0;
    while (i < count) {
      int32_t gpu = ids.GetValue(tile + i), cpu = ids.GetValue(i);
      bool useDevice = gpu >= 0 && gpu < residentRows;
      int32_t source = useDevice ? gpu : cpu;
      bool valid = useDevice || (cpu >= 0 && cpu < hostRows);
      uint32_t run = 1;
      while (valid && i + run < count) {
        int32_t nextGpu = ids.GetValue(tile + i + run), nextCpu = ids.GetValue(i + run);
        bool nextDevice = nextGpu >= 0 && nextGpu < residentRows;
        if (nextDevice != useDevice) break;
        int32_t next = useDevice ? nextGpu : nextCpu;
        if (next != source + int32_t(run)) break;
        if (useDevice && next / block != source / block) break;
        if (!useDevice && next >= hostRows) break;
        ++run;
      }
      uint32_t bytes = run * rowBytes;
      if (valid) {
        if (useDevice) {
          int64_t offset = int64_t(source / block) * residentStride + source % block * rowBytes;
          DataCopyPad(payload, device[offset], {1, bytes, 0, 0, 0}, {false, 0, 0, 0});
        } else {
          DataCopyPad(payload, host[int64_t(source) * rowBytes], {1, bytes, 0, 0, 0}, {false, 0, 0, 0});
        }
        Fence<HardEvent::MTE2_MTE3>();
        DataCopyPad(dst[(start + i) * rowBytes], payload, {1, bytes, 0, 0, 0});
        Fence<HardEvent::MTE3_MTE2>();
      } else {
        // Staging padding is not addressable by live requests. Clear it
        // explicitly rather than reading the resident null page.
        Fence<HardEvent::MTE2_V>();
        Duplicate(payload.ReinterpretCast<int32_t>(), int32_t(0),
                  (bytes + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * (ONE_BLK_SIZE / sizeof(int32_t)));
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(dst[(start + i) * rowBytes], payload, {1, bytes, 0, 0, 0});
        Fence<HardEvent::MTE3_V>();
        Fence<HardEvent::V_MTE2>();
      }
      i += run;
    }
  }
}
