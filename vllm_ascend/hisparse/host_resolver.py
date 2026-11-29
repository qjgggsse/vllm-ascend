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

    def __init__(self, threads: int = 8) -> None:
        if threads <= 0:
            raise ValueError("HiSparse Host resolver threads must be positive")
        if not hasattr(torch.ops._C_ascend, "hisparse_enqueue_residency_host"):
            raise RuntimeError("HiSparse Host resolver requires rebuilding the native extension")
        self.threads = threads
        self.buffers: dict[tuple, list[torch.Tensor]] = {}
        self.arena: torch.Tensor | None = None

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
                self.arena = torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True)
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
        for index, (device, host) in enumerate(zip(tensors, buffers)):
            if device is None or not device.numel() or index in _OVERWRITTEN_OUTPUTS:
                continue
            if index == 12 and device.numel() == tensors[0].numel():
                continue
            host.copy_(device, non_blocking=True)
        torch.ops._C_ascend.hisparse_enqueue_residency_host(buffers, attributes, self.threads)
        for device, host in zip(tensors[7:], buffers[7:]):
            if device is not None and device.numel():
                device.copy_(host, non_blocking=True)
