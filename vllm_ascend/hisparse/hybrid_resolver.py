# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional AIV transport for the Host CPU planner's small metadata tensors."""

from collections.abc import Callable

import torch

from vllm_ascend.hisparse.host_pool import MappedHostTensor, allocate_mapped_host
from vllm_ascend.hisparse.host_resolver import HostResolver


class HybridResolver(HostResolver):
    """AIV copies metadata; CPU computes the existing request-union/LRU plan.

    The owning cache must retain this object while any stream or captured graph
    uses its workspace. Call close only after draining streams and destroying
    those graphs, as with MappedHostTensor. No destructor unmaps live memory.
    The optional small-row backend is selected from static graph geometry;
    it does not read device counters or claim to detect resident requests.
    """

    def __init__(
        self,
        threads: int = 8,
        *,
        transfer_cores: int = 16,
        small_row_resolver: Callable[..., None] | None = None,
        small_row_limit: int = 0,
    ) -> None:
        super().__init__(threads)
        if transfer_cores <= 0 or small_row_limit < 0:
            raise ValueError("HiSparse hybrid core count must be positive and row limit nonnegative")
        if not hasattr(torch.ops._C_ascend, "hisparse_transfer_metadata"):
            raise RuntimeError("HiSparse hybrid metadata transport requires rebuilding the native extension")
        self.transfer_cores = transfer_cores
        self.small_row_resolver = small_row_resolver
        self.small_row_limit = small_row_limit
        self.mappings: list[MappedHostTensor] = []
        self.closed = False

    def _allocate_arena(self, size: int) -> torch.Tensor:
        arena = allocate_mapped_host((size,), torch.uint8)
        self.mappings.append(arena._hisparse_registration)
        return arena

    def _copy(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], direction: int) -> None:
        if not pairs:
            return
        if any(not source.is_contiguous() or not target.is_contiguous() for source, target in pairs):
            super()._copy(pairs, direction)
            return
        devices, addresses = [], []
        for source, target in pairs:
            device, host = (source, target) if direction else (target, source)
            mapping = next(
                mapping
                for mapping in self.mappings
                if mapping.host_address <= host.data_ptr()
                and host.data_ptr() + host.numel() * host.element_size() <= mapping.host_address + mapping.nbytes
            )
            devices.append(device)
            addresses.append(mapping.address_of(host))
        torch.ops._C_ascend.hisparse_transfer_metadata(devices, addresses, bool(direction), self.transfer_cores)

    def __call__(self, *args) -> None:
        if self.closed:
            raise RuntimeError("HiSparse hybrid workspace is closed")
        if self.small_row_resolver is not None and args[0].shape[0] <= self.small_row_limit:
            self.small_row_resolver(*args)
        else:
            super().__call__(*args)

    def close(self) -> None:
        """Release mappings after the owner has drained work and destroyed graphs."""
        if self.closed:
            return
        for mapping in self.mappings:
            mapping.close()
        self.buffers.clear()
        self.transfers.clear()
        self.arena = None
        self.mappings.clear()
        self.closed = True
