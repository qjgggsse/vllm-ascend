# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host planner stream ordering, state aliasing and graph replay parity."""

import pytest
import torch
import torch_npu  # noqa: F401
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

from vllm_ascend.hisparse.host_resolver import HostResolver

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops._C_ascend, "hisparse_enqueue_residency_host"), reason="Host resolver is not built"
)


def _arguments():
    rows, topk, hot, block = 8, 16, 64, 8
    logical = torch.zeros((rows, topk), dtype=torch.int32, device="npu")
    table = torch.arange(1, 17, dtype=torch.int32, device="npu").reshape(2, hot // block)
    requests = torch.tensor([0, 0, 1, 1, 0, 0, -1, -1], dtype=torch.int32, device="npu")
    states = torch.tensor([0, 1], dtype=torch.int32, device="npu")
    live = torch.tensor([rows], dtype=torch.int32, device="npu")
    tags = torch.full((2, hot), -1, dtype=torch.int32, device="npu")
    lru = torch.arange(hot, dtype=torch.int16).repeat(2, 1).npu()
    physical, resolved, attention, swap_host, swap_device = [torch.full_like(logical, -97) for _ in range(5)]
    errors = torch.zeros((rows, 8), dtype=torch.int32, device="npu")
    counts, swaps = [torch.zeros(rows, dtype=torch.int32, device="npu") for _ in range(2)]
    mask = torch.zeros_like(logical, dtype=torch.uint8)
    stats = torch.full((2,), 2**32 - 2, dtype=torch.int64, device="npu")
    return [
        logical,
        table,
        requests,
        states,
        None,
        None,
        live,
        tags,
        lru,
        physical,
        resolved,
        errors,
        attention,
        counts,
        swap_host,
        swap_device,
        swaps,
        mask,
        stats,
        1024,
        block,
        block,
        block,
        0,
        2 * block,
        hot,
        77,
    ]


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("threads", [1, 4, 8])
@pytest.mark.parametrize("batch_transfers", [False, True])
def test_host_resolver_state_alias_and_live_graph_inputs(capture, threads, batch_transfers):
    """Aliased groups serialize while each replay consumes newly written inputs."""
    reference = _arguments()
    actual = [x.clone() if isinstance(x, torch.Tensor) else x for x in reference]
    resolver = HostResolver(threads, batch_transfers=batch_transfers)
    graph = None
    stream = torch.npu.Stream()
    try:
        if capture:
            stream.wait_stream(torch.npu.current_stream())
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                resolver(*actual)
            torch.npu.current_stream().wait_stream(stream)
        for seed in range(4):
            generator = torch.Generator().manual_seed(seed)
            selections = torch.randint(0, 100, (8, 16), generator=generator, dtype=torch.int32)
            for args in (reference, actual):
                args[0].copy_(selections)
                args[6].fill_(8 - seed % 3)
                # Device-side invalidation must be visible to the Host planner.
                args[7].fill_(-1)
                args[8].copy_(torch.arange(64, dtype=torch.int16).repeat(2, 1))
                args[18].fill_(2**32 - 2)
            # An AIV launch requires independent group states. Serialize the
            # reference launches to define the cache policy for aliased groups.
            for start in range(0, 8, 2):
                group = reference.copy()
                for index in (0, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17):
                    group[index] = reference[index][start : start + 2]
                group[6] = torch.tensor([min(2, max(0, 8 - seed % 3 - start))], dtype=torch.int32, device="npu")
                torch.ops._C_ascend.hisparse_resolve_residency(*group)
            if graph is None:
                resolver(*actual)
            else:
                graph.replay()
            torch.npu.synchronize()
            for index in (7, 8, 9, 10, 11, 12, 13, 16, 17, 18):
                torch.testing.assert_close(actual[index].cpu(), reference[index].cpu(), rtol=0, atol=0)
            for row, count in enumerate(actual[16].cpu().tolist()):
                for index in (14, 15):
                    torch.testing.assert_close(
                        actual[index][row, :count].cpu(), reference[index][row, :count].cpu(), rtol=0, atol=0
                    )
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()


def test_host_resolver_graph_buckets_share_pinned_arena():
    """Different captured shapes reuse storage without consuming stale plans."""
    resolver = HostResolver(4)
    graphs, pairs = [], []
    try:
        for rows in (8, 4):
            actual = _arguments()
            for index in (0, 2, 9, 10, 11, 12, 13, 14, 15, 16, 17):
                actual[index] = actual[index][:rows]
            actual[2].copy_(torch.arange(2, dtype=torch.int32).repeat_interleave(rows // 2))
            actual[6].fill_(rows)
            reference = [x.clone() if isinstance(x, torch.Tensor) else x for x in actual]
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                resolver(*actual)
            graphs.append(graph)
            pairs.append((actual, reference))
        storage = {
            tensor.untyped_storage().data_ptr()
            for buffers in resolver.buffers.values()
            for tensor in buffers
            if tensor.numel()
        }
        assert len(storage) == 1
        for step in range(6):
            actual, reference = pairs[step % 2]
            selected = torch.randint(
                0, 100, actual[0].shape, generator=torch.Generator().manual_seed(step), dtype=torch.int32
            )
            actual[0].copy_(selected)
            reference[0].copy_(selected)
            torch.ops._C_ascend.hisparse_resolve_residency(*reference)
            graphs[step % 2].replay()
            torch.npu.synchronize()
            for index in (7, 8, 9, 10, 11, 12, 13, 16, 17, 18):
                torch.testing.assert_close(actual[index].cpu(), reference[index].cpu(), rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        for graph in graphs:
            graph.reset()
