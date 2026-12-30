"""Asynchronous weight prefetch for offloaded models.

When a module's weights live outside the compute device, every forward must
first copy them in. By default the copy and the computation run back-to-back
on one stream, so the compute device idles during each copy.

This module overlaps the two: while the device computes one module, the
weights of upcoming modules are copied in on a dedicated copy stream. When a
module's forward begins, it waits only for its own copy to finish (a device
event) and then computes on the prefetched weights.

Replicas are built on a background worker thread so the main thread never
blocks on weight materialization: a disk read is blocking CPU I/O that no CUDA
stream can overlap, and a copy from non-pinned CPU memory is synchronous too.
The main thread submits the build and only waits when it consumes the replica.

The prefetch order is learned from execution: the first forward pass records
the order in which modules run, and later passes prefetch the next modules in
that order. The order wraps around at the end of a pass, so the first modules
of the next pass are prefetched during the last modules of the current one.

Prefetched weights are temporary device buffers, released as soon as the
module finishes. A prefetch is issued only when free device memory (including
reusable allocator cache) can hold it; if allocation fails, the module falls
back to the normal synchronous copy. Prefetching therefore never changes
results and never requires more memory than is available.

Controlled by two environment variables, read at import time:
DIFFSYNTH_PREFETCH_DEPTH (how many modules to prefetch ahead; default 0, i.e. disabled)
and DIFFSYNTH_PREFETCH_MIN_BYTES (skip modules smaller than this).
"""
import itertools
import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import torch

from ..device import mem_get_info

_STREAM_APIS = ("Stream", "current_stream", "stream", "mem_get_info", "memory_reserved", "memory_allocated")


def _stream_supported(device_type):
    """Whether the torch device backend exposes the stream/memory APIs prefetch needs."""
    backend = getattr(torch, device_type, None)
    return backend is not None and all(hasattr(backend, api) for api in _STREAM_APIS)


class PrefetchScheduler:
    def __init__(self, device_type):
        self.order = []
        self.pos = {}
        self.pending = {}
        self.copy_stream = None
        self._executor = ThreadPoolExecutor(max_workers=1)
        self.supported = _stream_supported(device_type)
        if not self.supported:
            warnings.warn(f"Device '{device_type}' does not support prefetch.")

    def consume(self, wrapper):
        """Return wrapper's prefetched replica after waiting on its copy event, or None if not prefetched."""
        future = self.pending.pop(id(wrapper), None)
        if future is None:
            return None
        entry = future.result()
        if entry is None:
            return None
        replica, event = entry
        getattr(torch, wrapper.computation_device_type).current_stream().wait_event(event)
        return replica

    def advance(self, wrapper, depth):
        """Record wrapper in the execution trace, or submit prefetch tasks for the next `depth` modules."""
        wid = id(wrapper)
        if wid not in self.pos:
            self.pos[wid] = len(self.order)
            self.order.append(wrapper)
            return
        p = self.pos[wid]
        n = len(self.order)
        compute_stream = getattr(torch, wrapper.computation_device_type).current_stream()
        for k in range(1, depth + 1):
            w = self.order[(p + k) % n]
            if id(w) not in self.pending:
                self.pending[id(w)] = self._executor.submit(self.prefetch, w, compute_stream)

    def prefetch(self, wrapper, compute_stream):
        """Build wrapper's replica on the copy stream; return (replica, event) or None. Runs on the worker."""
        if wrapper.state != 1:
            return None
        nbytes = wrapper._prefetch_nbytes()
        device = wrapper.computation_device
        backend = getattr(torch, wrapper.computation_device_type)
        free_drv, _ = mem_get_info(device) if wrapper.computation_device_type == "cuda" else backend.mem_get_info(device)
        cached = backend.memory_reserved(device) - backend.memory_allocated(device)
        if free_drv + cached < nbytes:
            return None
        if self.copy_stream is None:
            self.copy_stream = backend.Stream(device=device)
        try:
            with backend.stream(compute_stream):
                replica = wrapper._prefetch_replica(device, self.copy_stream)
            event = self.copy_stream.record_event()
        except torch.OutOfMemoryError:
            return None
        return replica, event

    def discard(self, wrapper):
        """Drop wrapper's pending prefetch replica, if any (e.g. it became GPU-resident)."""
        self.pending.pop(id(wrapper), None)

    def invalidate(self, wrapper):
        """Drop wrapper's pending replica and remove it from the execution trace."""
        self.discard(wrapper)
        wid = id(wrapper)
        if wid in self.pos:
            del self.pos[wid]
            self.order = [w for w in self.order if w is not wrapper]
            self.pos = {id(w): i for i, w in enumerate(self.order)}


_scheduler = None


def get_scheduler(device_type):
    """Return the process-wide PrefetchScheduler singleton for the given computation device type."""
    global _scheduler
    if _scheduler is None:
        _scheduler = PrefetchScheduler(device_type)
    return _scheduler


class PrefetchMixin:
    prefetch_depth = int(os.environ.get("DIFFSYNTH_PREFETCH_DEPTH", 0))
    prefetch_min_bytes = int(os.environ.get("DIFFSYNTH_PREFETCH_MIN_BYTES", 64 * 1024**2))

    def _prefetch_nbytes(self):
        """Total bytes of the wrapper's tensors (works for module-holding and Linear-style wrappers)."""
        return sum(
            t.numel() * t.element_size()
            for t in itertools.chain(self.parameters(), self.buffers())
            if t is not None
        )

    def _prefetch_eligible(self):
        """Whether wrapper is a streaming module large enough to prefetch."""
        if self.prefetch_depth <= 0 or self.state != 1:
            return False
        if (self.onload_dtype, self.onload_device) == (self.computation_dtype, self.computation_device):
            return False
        return self._prefetch_nbytes() >= self.prefetch_min_bytes

    def _prefetch_replica(self, device, copy_stream):
        """Build the computation replica on the copy stream (module-style wrappers)."""
        if self.disk_offload and self.onload_device == "disk":
            return self.load_from_disk(self.computation_dtype, device, copy_module=True, copy_stream=copy_stream)
        return self.cast_to(self.module, self.computation_dtype, device, copy_stream=copy_stream)

    def computation(self):
        """Return the computation module, consuming a prefetched replica when one is ready."""
        if self.prefetch_depth > 0:
            scheduler = get_scheduler(self.computation_device_type)
            if scheduler.supported and self._prefetch_eligible():
                replica = scheduler.consume(self)
                if replica is None:
                    replica = super().computation()
                scheduler.advance(self, self.prefetch_depth)
                return replica
            # e.g. promoted to resident after being prefetched: drop the stale replica
            scheduler.discard(self)
        return super().computation()

    def offload(self):
        """Invalidate prefetch state for this wrapper, then offload it."""
        if self.prefetch_depth > 0:
            get_scheduler(self.computation_device_type).invalidate(self)
        super().offload()
