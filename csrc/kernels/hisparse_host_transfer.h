// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once
#include <cstdint>

constexpr uint32_t kHiSparseMetadataTensors = 19;
struct HiSparseMetadataTransfer {
  uint64_t source[kHiSparseMetadataTensors];
  uint64_t destination[kHiSparseMetadataTensors];
  uint64_t bytes[kHiSparseMetadataTensors];
  uint32_t count, cores;
};
extern "C" void LaunchHiSparseMappedTransfer(HiSparseMetadataTransfer plan, void* stream);
