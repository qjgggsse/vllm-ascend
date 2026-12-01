# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AIV metadata transport preserves the Host planner's graph and state contract."""

import pytest
import torch

from tests.e2e.nightly.single_node.ops.singlecard_ops import test_hisparse_host_resolver as host_tests
from vllm_ascend.hisparse.hybrid_resolver import HybridResolver

pytestmark = pytest.mark.skipif(
    not hasattr(torch.ops._C_ascend, "hisparse_transfer_metadata"), reason="Hybrid metadata transport is not built"
)


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("cores", [8, 16])
@pytest.mark.parametrize("threads", [1, 4])
def test_hybrid_state_alias_and_live_graph_inputs(monkeypatch, capture, cores, threads):
    owners = []

    def factory(threads, **kwargs):
        resolver = HybridResolver(threads, transfer_cores=cores)
        owners.append(resolver)
        return resolver

    monkeypatch.setattr(host_tests, "HostResolver", factory)
    try:
        host_tests.test_host_resolver_state_alias_and_live_graph_inputs(capture, threads, True)
    finally:
        torch.npu.synchronize()
        for owner in owners:
            owner.close()


def test_hybrid_graph_buckets_share_pinned_arena(monkeypatch):
    owners = []

    def factory(threads):
        resolver = HybridResolver(threads)
        owners.append(resolver)
        return resolver

    monkeypatch.setattr(host_tests, "HostResolver", factory)
    try:
        host_tests.test_host_resolver_graph_buckets_share_pinned_arena()
    finally:
        torch.npu.synchronize()
        for owner in owners:
            owner.close()


def test_hybrid_static_small_row_dispatch():
    calls = []
    native = torch.ops._C_ascend.hisparse_resolve_residency

    def small(*args):
        calls.append(args[0].shape[0])
        native(*args)

    resolver = HybridResolver(small_row_resolver=small, small_row_limit=8)
    args = host_tests._arguments()
    args[2].copy_(torch.arange(2, dtype=torch.int32).repeat_interleave(4))
    reference = [value.clone() if isinstance(value, torch.Tensor) else value for value in args]
    try:
        native(*reference)
        resolver(*args)
        torch.npu.synchronize()
        assert calls == [8]
        assert resolver.arena is None
        for index in (7, 8, 9, 10, 11, 12, 13, 16, 17, 18):
            torch.testing.assert_close(args[index], reference[index], rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        resolver.close()
    with pytest.raises(RuntimeError, match="closed"):
        resolver(*args)


@pytest.mark.parametrize("capture", [False, True])
def test_hybrid_strided_metadata_copy(capture):
    """The DMA fallback preserves view gaps and consumes fresh graph inputs."""
    resolver = HybridResolver()
    source = torch.zeros((4, 18), dtype=torch.int32, device="npu")
    target = torch.full_like(source, -97)
    host = resolver._allocate_arena(4 * 9 * 4).view(torch.int32).view(4, 9)
    graph = None

    def copy():
        resolver._copy([(source[:, ::2], host)], 1)
        resolver._copy([(host, target[:, ::2])], 0)

    try:
        if capture:
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                copy()
        for step in range(3):
            source.fill_(step)
            if graph is None:
                copy()
            else:
                graph.replay()
            torch.npu.synchronize()
            torch.testing.assert_close(target[:, ::2], source[:, ::2], rtol=0, atol=0)
            torch.testing.assert_close(target[:, 1::2], torch.full_like(host, -97).npu(), rtol=0, atol=0)
    finally:
        torch.npu.synchronize()
        if graph is not None:
            graph.reset()
        resolver.close()
