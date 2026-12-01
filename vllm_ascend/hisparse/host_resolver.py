# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional Host CPU planning on the existing ordered HiSparse copy stream."""

import torch

# Physical/Host indices, errors, counts, swap counts and masks are fully written.
_OVERWRITTEN_OUTPUTS = frozenset((9, 10, 11, 13, 16, 17))
_METADATA_ALIGNMENT = 64


class HostResolver:
    """Keep graph-stable pinned metadata; NPU state remains authoritative.

    One instance belongs to one Resolver workspace and its ordered stream.
    Snapshot state on every invocation so resets and invalidation performed by
    other HiSparse operations are visible, including during graph replay.
    """

    def __init__(self, threads: int = 8, *, batch_transfers: bool = True) -> None:
        if threads <= 0:
            raise ValueError("HiSparse Host resolver threads must be positive")
        if not hasattr(torch.ops._C_ascend, "hisparse_enqueue_residency_host"):
            raise RuntimeError("HiSparse Host resolver requires rebuilding the native extension")
        self.threads = threads
        self.batch_transfers = batch_transfers and hasattr(torch.ops._C_ascend, "swap_blocks_batch")
        self.buffers: dict[tuple, list[torch.Tensor]] = {}
        self.arena: torch.Tensor | None = None
        self.transfers: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _allocate_arena(self, size: int) -> torch.Tensor:
        return torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)

    def _copy(self, pairs: list[tuple[torch.Tensor, torch.Tensor]], direction: int) -> None:
        """Reuse the framework's batched DMA with graph-stable pointer arrays."""
        if not pairs:
            return
        if not self.batch_transfers or any(
            not source.is_contiguous() or not target.is_contiguous() for source, target in pairs
        ):
            for source, target in pairs:
                target.copy_(source, non_blocking=True)
            return
        key = tuple(
            (source.data_ptr(), target.data_ptr(), source.numel() * source.element_size()) for source, target in pairs
        )
        plan = self.transfers.get(key)
        if plan is None:
            source_ptrs, target_ptrs, sizes = zip(*key)
            plan = (
                torch.tensor(source_ptrs, dtype=torch.int64),
                torch.tensor(target_ptrs, dtype=torch.int64),
                torch.tensor(sizes, dtype=torch.int64),
            )
            self.transfers[key] = plan
        stream = torch.npu.current_stream()
        for source, target in pairs:
            (target if direction == 0 else source).record_stream(stream)
        torch.ops._C_ascend.swap_blocks_batch(*plan, direction)

    def __call__(self, *args) -> None:
        tensors, attributes = args[:19], args[19:]
        key = tuple(None if t is None else (tuple(t.shape), t.dtype) for t in tensors)
        buffers = self.buffers.get(key)
        if buffers is None:
            offsets, size = [], 0
            for tensor in tensors:
                offsets.append(size)
                if tensor is not None:
                    size += tensor.numel() * tensor.element_size()
                    size = (size + _METADATA_ALIGNMENT - 1) // _METADATA_ALIGNMENT * _METADATA_ALIGNMENT
            if self.arena is None or self.arena.numel() < size:
                self.arena = self._allocate_arena(size)
            # Graph buckets share one ordered-stream arena. Existing views
            # retain an older arena if a later shape requires more capacity.
            buffers = [
                torch.empty(0, dtype=torch.int32)
                if tensor is None
                else self.arena[offset : offset + tensor.numel() * tensor.element_size()]
                .view(tensor.dtype)
                .view(tensor.shape)
                for tensor, offset in zip(tensors, offsets)
            ]
            self.buffers[key] = buffers
        # Transfers and callback are recorded on the same caller-owned stream.
        # Preserve input state and untouched output tails; fully overwritten
        # outputs need no device-to-host snapshot.
        inputs = []
        for index, (device, host) in enumerate(zip(tensors, buffers)):
            if device is None or not device.numel() or index in _OVERWRITTEN_OUTPUTS:
                continue
            if index == 12 and device.numel() == tensors[0].numel():
                continue
            inputs.append((device, host))
        self._copy(inputs, 1)
        torch.ops._C_ascend.hisparse_enqueue_residency_host(buffers, attributes, self.threads)
        outputs = [
            (host, device) for device, host in zip(tensors[7:], buffers[7:]) if device is not None and device.numel()
        ]
        self._copy(outputs, 0)
