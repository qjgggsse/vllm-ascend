// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#ifdef VLLM_ENABLE_ATB_AND_DIRECT_KERNELS
  #include <torch/library.h>
  #include <ATen/ATen.h>
  #include "torch_npu/csrc/core/npu/NPUGuard.h"
  #include "torch_npu/csrc/core/npu/NPUStream.h"
  #include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
  #include "torch_npu/csrc/framework/OpCommand.h"
  #include "acl/acl.h"
  #include "acl/acl_rt.h"
  #include "kernels/hisparse_host_transfer.h"
namespace {
void Transfer(const c10::List<at::Tensor>& device, at::IntArrayRef host_addresses, bool to_host, int64_t cores) {
  TORCH_CHECK(device.size() && device.size() <= kHiSparseMetadataTensors && device.size() == host_addresses.size());
  c10_npu::NPUGuard guard(device.get(0).device());
  auto stream = c10_npu::getCurrentNPUStream();
  int64_t available = 0;
  TORCH_CHECK(aclGetDeviceCapability(device.get(0).device().index(), ACL_DEVICE_INFO_VECTOR_CORE_NUM, &available) ==
                  ACL_SUCCESS,
              "HiSparse metadata transfer could not query vector core count");
  TORCH_CHECK(cores > 0 && cores <= available);
  HiSparseMetadataTransfer p{};
  p.count = device.size();
  p.cores = cores;
  std::vector<at::Tensor> owners;
  for (size_t i = 0; i < device.size(); ++i) {
    auto t = device.get(i);
    TORCH_CHECK(t.device() == device.get(0).device() && t.is_contiguous() && host_addresses[i] > 0);
    p.bytes[i] = t.numel() * t.element_size();
    if (!p.bytes[i]) continue;
    auto ptr = reinterpret_cast<uint64_t>(t.data_ptr());
    p.source[i] = to_host ? ptr : host_addresses[i];
    p.destination[i] = to_host ? host_addresses[i] : ptr;
    owners.push_back(t);
    c10_npu::NPUCachingAllocator::recordStream(t.storage().data_ptr(), stream);
  }
  stream.stream();
  auto run = [p, stream, owners]() -> int {
    LaunchHiSparseMappedTransfer(p, stream.stream(false));
    return 0;
  };
  at_npu::native::OpCommand::RunOpApi("HiSparseMappedTransfer", run);
  c10_npu::getCurrentNPUStream().stream();
}
}  // namespace
TORCH_LIBRARY_FRAGMENT(_C_ascend, m) {
  m.def("hisparse_transfer_metadata(Tensor(a!)[] device, int[] addresses, bool to_host, int cores) -> ()");
}
TORCH_LIBRARY_IMPL(_C_ascend, PrivateUse1, m) { m.impl("hisparse_transfer_metadata", Transfer); }

#endif
