# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exact cache payload and tag checks for the bounded A2/A3 operators."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.hisparse.host_pool import allocate_mapped_host
from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type


@pytest.fixture(autouse=True)
def _require_arch22():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        pytest.skip("requires A2/A3 cache operators")
    if not hasattr(torch.ops._C_ascend, "hisparse_stage_prefill"):
        import vllm_ascend.vllm_ascend_C  # type: ignore[import-not-found, import-untyped]  # noqa: F401


@pytest.mark.parametrize("capture", [False, True])
def test_stage_prefill_mixed_rows(capture):
    rows, block, width, stride = 512, 128, 656, 160
    try:
        host = allocate_mapped_host((rows, width), torch.int8)
    except RuntimeError as error:
        if str(error) in (
            "HiSparse requires AIV host-memory mapping: status=207000, capability=0",
            "HiSparse requires AIV host-memory mapping: status=0, capability=0",
        ):
            pytest.skip(str(error))
        raise
    mapping = host._hisparse_registration
    graph = None
    try:
        host.copy_(torch.arange(rows * width).reshape(rows, width).to(torch.int8))
        backing = torch.randint(-127, 128, (4, stride, width), dtype=torch.int8, device="npu")
        resident = backing[:, :block]
        host_ids = torch.arange(rows, dtype=torch.int32).reshape(1, -1)
        resident_ids = host_ids.flip(1).clone()
        resident_ids[:, ::2] = -1
        host_ids[:, -8:] = -1
        resident_ids[:, -8:] = -1
        cpu_ids, device_ids = host_ids.npu(), resident_ids.npu()
        output = torch.empty((4, block, width), dtype=torch.int8, device="npu")

        def run():
            torch.ops._C_ascend.hisparse_stage_prefill(
                resident, cpu_ids, device_ids, output, mapping.address_of(host), rows
            )

        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                run()
        for step in range(2):
            if step:
                host.add_(1)
                resident.add_(1)
                resident_ids.fill_(-1)
                device_ids.copy_(resident_ids)
            if graph is None:
                run()
            else:
                graph.replay()
            torch.npu.synchronize()
            expected = host[host_ids[0].clamp_min(0).long()].clone()
            mask = resident_ids[0] >= 0
            expected[mask] = resident.cpu().reshape(rows, width)[resident_ids[0, mask].long()]
            expected[(host_ids[0] < 0) & ~mask] = 0
            torch.testing.assert_close(output.cpu().reshape(rows, width), expected, rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        mapping.close()


@pytest.mark.parametrize("states,region,writes", [(3, 129, 17), (4, 8192, 4096)])
def test_sorted_invalidation_exact_and_replay(states, region, writes):
    generator = torch.Generator().manual_seed(97)
    state_ids = torch.randint(states, (writes,), generator=generator, dtype=torch.int64)
    values = torch.randint(32768, (writes,), generator=generator, dtype=torch.int64)
    values[::7] = 2**24 + 1
    values[::11] = 2**31 - 1
    keys = ((state_ids << 31) | values).sort().values
    original = torch.randint(-1, 32768, (2, states, region), generator=generator, dtype=torch.int32)
    original[:, :, ::13] = 2**24 + 1
    original[:, :, ::17] = 2**31 - 1
    original[:, :, ::19] = -1
    tags = original.npu()
    tables = torch.tensor([table.data_ptr() for table in tags], device="npu", dtype=torch.int64)
    sorted_keys = keys.npu()
    graph = torch.npu.NPUGraph()
    try:
        with torch.npu.graph(graph):
            torch.ops._C_ascend.hisparse_invalidate_sorted(tables, sorted_keys, states, region)
        for step in range(2):
            if step:
                keys[::2] = 2**63 - 1
                keys = keys.sort().values
            sorted_keys.copy_(keys)
            tags.copy_(original)
            graph.replay()
            torch.npu.synchronize()
            expected = original.clone()
            for state in range(states):
                selected = (keys[(keys >> 31) == state] & (2**31 - 1)).int()
                expected[:, state].masked_fill_(torch.isin(expected[:, state], selected), -1)
            torch.testing.assert_close(tags.cpu(), expected, rtol=0, atol=0)
    finally:
        graph.reset()
