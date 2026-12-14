# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HiSparse gather-plan single-op accuracy tests on the A2/A3 arch22 kernel."""

import ctypes
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.cache_ops import HiSparseNPUOps
from vllm_ascend.hisparse.host_pool import _ACL_HAC_AIV, allocate_mapped_host
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

_ACL_ERROR_RT_FEATURE_NOT_SUPPORT = 207000


pytestmark = pytest.mark.skipif(
    not torch.npu.is_available() or get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3),
    reason="requires the arch22 kernel on an Ascend NPU",
)


@pytest.fixture
def mapped_host_allocator():
    """Prefer native mapping; require working MemFabric when it is unsupported."""
    device = torch.npu.current_device()
    acl = ctypes.CDLL("libascendcl.so")
    query = acl.aclrtHostMemMapCapabilities
    query.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    query.restype = ctypes.c_int
    capability = ctypes.c_int()
    status = query(device, _ACL_HAC_AIV, ctypes.byref(capability))
    if status == _ACL_ERROR_RT_FEATURE_NOT_SUPPORT or (status == 0 and capability.value == 0):
        # Select the existing backend explicitly for these tests. Allocation
        # failures must propagate, including a missing/unusable MemFabric SDK.
        return partial(allocate_mapped_host, memfabric=True)
    if status != 0:
        raise RuntimeError(f"AIV Host mapping capability query failed unexpectedly: status={status}")
    return allocate_mapped_host


def test_hisparse_gather_plan_respects_request_state_padding(mapped_host_allocator):
    host = mapped_host_allocator((32, 16), torch.float32)
    mapping = host._hisparse_registration
    host.copy_(torch.arange(host.numel(), dtype=torch.float32).view_as(host))
    hot = torch.full((8, 4, 16), -17.0, device="npu")
    ops = HiSparseNPUOps(mapping)
    source = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8], [8, 7, 6, 5, 4, 3, 2, 1]], device="npu", dtype=torch.int32)
    destination = source + 4
    mask = torch.ones_like(source, dtype=torch.int32)
    state = torch.tensor([0, -1], device="npu", dtype=torch.int32)
    attention = torch.empty_like(source)
    try:
        ops.hisparse_gather_plan(host, hot, source, destination, mask, state, attention, 8)
        torch.npu.synchronize()
        cache = hot.cpu().view(32, 16)
        torch.testing.assert_close(cache[5:13], host[1:9])
        torch.testing.assert_close(attention[1].cpu(), torch.full((8,), -1, dtype=torch.int32))
    finally:
        torch.npu.synchronize()
        mapping.close()


@pytest.mark.parametrize("resident_block", [32, 64, 128])
@pytest.mark.parametrize("capture", [False, True])
def test_prefill_page_gather_tracks_sources_and_preserves_layer_gaps(resident_block, capture, mapped_host_allocator):
    block, width, host_blocks = 128, 656, 5
    host = mapped_host_allocator((host_blocks * block, width), torch.int8)
    host.copy_((torch.arange(host.numel()).reshape_as(host) % 127).to(torch.int8))
    resident_blocks = host.numel() // width // resident_block
    backing = torch.full((resident_blocks, 2, resident_block, width), -37, dtype=torch.int8, device="npu")
    resident = backing[:, 1]
    resident.copy_(-host.reshape(resident_blocks, resident_block, width).to("npu"))
    selected = torch.tensor([0, 3, -1, 2], dtype=torch.int32)
    host_ids = selected[:, None] * block + torch.arange(block, dtype=torch.int32)
    host_ids[selected < 0] = -1
    host_ids = host_ids.reshape(1, -1)
    gpu_ids = host_ids.clone()
    plan = SimpleNamespace(block_size=block, row_ids=host_ids.to("npu"), gpu_row_ids=gpu_ids.to("npu"))
    ops = HiSparseNPUOps(host._hisparse_registration)
    graph = None
    try:
        actual = ops.gather_prefill_pages(host, resident, plan)
        torch.npu.synchronize()
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                actual = ops.gather_prefill_pages(host, resident, plan)
        for phase in (0, 1, 2, 0):
            gpu_ids = host_ids.clone().reshape(-1, resident_block)
            if phase == 0:
                gpu_ids.fill_(-1)
            elif phase == 1:
                gpu_ids[::2] = -1
            plan.gpu_row_ids.copy_(gpu_ids.reshape_as(host_ids))
            if graph is None:
                actual = ops.gather_prefill_pages(host, resident, plan)
            else:
                graph.replay()
            expected = torch.zeros((host_ids.numel(), width), dtype=torch.int8)
            valid = host_ids.flatten() >= 0
            expected[valid] = host[host_ids.flatten()[valid].long()]
            resident_valid = gpu_ids.flatten() >= 0
            expected[resident_valid] = -host[gpu_ids.flatten()[resident_valid].long()]
            torch.testing.assert_close(actual.flatten(0, 1).cpu(), expected, rtol=0, atol=0)
            assert torch.all(backing[:, 0].cpu() == -37)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        host._hisparse_registration.close()
