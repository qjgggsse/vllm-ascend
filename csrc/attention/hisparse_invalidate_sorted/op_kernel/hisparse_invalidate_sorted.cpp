// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
using namespace AscendC;
namespace {
constexpr int32_t kTile = 1024;
template <HardEvent E>
__aicore__ inline void Sync() {
  auto id = static_cast<event_t>(GetTPipePtr()->FetchEventID(E));
  SetFlag<E>(id);
  WaitFlag<E>(id);
}
__aicore__ inline void InvalidateSorted(uint64_t tablesAddress, uint64_t keysAddress, int32_t groups, int32_t rows,
                                        int32_t states, int32_t region, int32_t cores) {
  TPipe pipe;
  TBuf<TPosition::VECCALC> keyBuffer, vectorBuffer;
  pipe.InitBuffer(keyBuffer, ((rows + 1) * sizeof(int64_t) + ONE_BLK_SIZE - 1) / ONE_BLK_SIZE * ONE_BLK_SIZE);
  pipe.InitBuffer(vectorBuffer, 16 * kTile * 4);
  auto keys = keyBuffer.Get<int32_t>();
  auto v = vectorBuffer.Get<int32_t>();
  GlobalTensor<int64_t> gmKeys, gmTables;
  gmKeys.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(keysAddress));
  gmTables.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(tablesAddress));
  DataCopyPad(keys.ReinterpretCast<int64_t>(), gmKeys, DataCopyExtParams{1, uint32_t(rows * 8), 0, 0, 0},
              DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
  Sync<HardEvent::MTE2_S>();
  keys.SetValue(rows * 2, INT32_MAX);
  keys.SetValue(rows * 2 + 1, INT32_MAX);
  Sync<HardEvent::S_V>();
  const int32_t tiles = (region + kTile - 1) / kTile;
  auto tags = v;
  auto low = v[kTile];
  auto high = v[2 * kTile];
  auto mid = v[3 * kTile];
  auto offsets = v[4 * kTile];
  auto word = v[5 * kTile];
  auto upper = v[6 * kTile];
  auto keyState = v[7 * kTile];
  auto diff = v[8 * kTile];
  auto fp = v[9 * kTile].ReinterpretCast<float>();
  auto zero = v[10 * kTile];
  auto next = v[11 * kTile];
  auto temp = v[12 * kTile];
  auto target = v[13 * kTile];
  auto mask = v[14 * kTile].ReinterpretCast<uint8_t>();
  auto equal = mask[kTile / 8];
  auto valueMask = mask[2 * kTile / 8];
  auto valid = mask[3 * kTile / 8];
  Duplicate(zero, int32_t(0), kTile);
  for (int32_t task = GetBlockIdx(); task < groups * states * tiles; task += cores) {
    const int32_t tile = task % tiles, state = (task / tiles) % states, group = task / (tiles * states);
    const int32_t count = region - tile * kTile < kTile ? region - tile * kTile : kTile, n = (count + 63) / 64 * 64;
    GlobalTensor<int32_t> table;
    table.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(uint64_t(gmTables.GetValue(group))));
    Duplicate(tags, int32_t(-1), kTile);
    Sync<HardEvent::V_MTE2>();
    DataCopyPad(tags, table[int64_t(state) * region + tile * kTile], DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0},
                DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
    Sync<HardEvent::MTE2_V>();
    Cast(fp, tags, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    CompareScalar(valid, fp, 0.0f, CMPMODE::GE, n);
    PipeBarrier<PIPE_V>();
    uint64_t alive = 0;
    GatherMask(temp, tags, valid.ReinterpretCast<uint32_t>(), true, uint32_t(n), GatherMaskParams{1, 1, 8, 8}, alive);
    Sync<HardEvent::V_S>();
    if (!alive) continue;
    Sync<HardEvent::S_V>();
    Duplicate(low, int32_t(0), n);
    Duplicate(high, rows, n);
    Duplicate(target, state, n);
    PipeBarrier<PIPE_V>();
    int32_t steps = 0;
    for (int32_t x = rows; x; x >>= 1) ++steps;
    for (int32_t step = 0; step <= steps; ++step) {
      if (step < steps) {
        Add(mid, low, high, n);
        PipeBarrier<PIPE_V>();
        ShiftRight(mid.ReinterpretCast<uint32_t>(), mid.ReinterpretCast<uint32_t>(), uint32_t(1), n);
        PipeBarrier<PIPE_V>();
      } else {
        Adds(mid, low, int32_t(0), n);
        PipeBarrier<PIPE_V>();
      }
      ShiftLeft(offsets.ReinterpretCast<uint32_t>(), mid.ReinterpretCast<uint32_t>(), uint32_t(3), n);
      PipeBarrier<PIPE_V>();
      Gather(word, keys, offsets.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
      PipeBarrier<PIPE_V>();
      Adds(offsets, offsets, int32_t(4), n);
      PipeBarrier<PIPE_V>();
      Gather(upper, keys, offsets.ReinterpretCast<uint32_t>(), 0, uint32_t(n));
      PipeBarrier<PIPE_V>();
      // Packed key is (state<<31)|host_slot. Clamp only invalid high-word
      // sentinels, outside the wrapper's supported state range.
      Mins(upper, upper, int32_t(1 << 20), n);
      PipeBarrier<PIPE_V>();
      ShiftLeft(keyState.ReinterpretCast<uint32_t>(), upper.ReinterpretCast<uint32_t>(), uint32_t(1), n);
      ShiftRight(offsets.ReinterpretCast<uint32_t>(), word.ReinterpretCast<uint32_t>(), uint32_t(31), n);
      PipeBarrier<PIPE_V>();
      Or(keyState.ReinterpretCast<uint16_t>(), keyState.ReinterpretCast<uint16_t>(),
         offsets.ReinterpretCast<uint16_t>(), n * 2);
      ShiftLeft(word.ReinterpretCast<uint32_t>(), word.ReinterpretCast<uint32_t>(), uint32_t(1), n);
      PipeBarrier<PIPE_V>();
      ShiftRight(word.ReinterpretCast<uint32_t>(), word.ReinterpretCast<uint32_t>(), uint32_t(1), n);
      PipeBarrier<PIPE_V>();
      Sub(diff, keyState, target, n);
      PipeBarrier<PIPE_V>();
      Cast(fp, diff, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      CompareScalar(mask, fp, 0.0f, CMPMODE::LT, n);
      CompareScalar(equal, fp, 0.0f, CMPMODE::EQ, n);
      PipeBarrier<PIPE_V>();
      Sub(diff, word, tags, n);
      PipeBarrier<PIPE_V>();
      Cast(fp, diff, RoundMode::CAST_NONE, n);
      PipeBarrier<PIPE_V>();
      CompareScalar(valueMask, fp, 0.0f, step == steps ? CMPMODE::EQ : CMPMODE::LT, n);
      PipeBarrier<PIPE_V>();
      And(valueMask.ReinterpretCast<uint16_t>(), valueMask.ReinterpretCast<uint16_t>(),
          equal.ReinterpretCast<uint16_t>(), n / 16);
      PipeBarrier<PIPE_V>();
      if (step == steps) {
        And(valueMask.ReinterpretCast<uint16_t>(), valueMask.ReinterpretCast<uint16_t>(),
            valid.ReinterpretCast<uint16_t>(), n / 16);
        PipeBarrier<PIPE_V>();
        Duplicate(temp, int32_t(-1), n);
        PipeBarrier<PIPE_V>();
        Select(tags.ReinterpretCast<float>(), valueMask, temp.ReinterpretCast<float>(), tags.ReinterpretCast<float>(),
               SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
      } else {
        Or(mask.ReinterpretCast<uint16_t>(), mask.ReinterpretCast<uint16_t>(), valueMask.ReinterpretCast<uint16_t>(),
           n / 16);
        Adds(next, mid, int32_t(1), n);
        PipeBarrier<PIPE_V>();
        Select(low.ReinterpretCast<float>(), mask, next.ReinterpretCast<float>(), low.ReinterpretCast<float>(),
               SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        Select(high.ReinterpretCast<float>(), mask, high.ReinterpretCast<float>(), mid.ReinterpretCast<float>(),
               SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
      }
    }
    Sync<HardEvent::V_MTE3>();
    DataCopyPad(table[int64_t(state) * region + tile * kTile], tags,
                DataCopyExtParams{1, uint32_t(count * 4), 0, 0, 0});
    Sync<HardEvent::MTE3_V>();
    Sync<HardEvent::MTE3_MTE2>();
  }
}
}  // namespace
extern "C" __global__ __aicore__ void hisparse_invalidate_sorted(GM_ADDR tables, GM_ADDR keys, GM_ADDR tablesOut,
                                                                 GM_ADDR workspace, GM_ADDR tiling) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
  GET_TILING_DATA(data, tiling);
  InvalidateSorted(reinterpret_cast<uintptr_t>(tables), reinterpret_cast<uintptr_t>(keys), data.groups, data.rows,
                   data.states, data.region, data.cores);
}
