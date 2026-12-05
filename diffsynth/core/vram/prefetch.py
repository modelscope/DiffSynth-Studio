"""Asynchronous weight prefetch for offloaded models.

When a module's weights live outside the compute device, every forward must
first copy them in. By default the copy and the computation run back-to-back
on one stream, so the compute device idles during each copy.

This module overlaps the two: while the device computes one module, the
weights of upcoming modules are copied in on a dedicated copy stream. When a
module's forward begins, it waits only for its own copy to finish (a device
event) and then computes on the prefetched weights.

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
DIFFSYNTH_PREFETCH_DEPTH (how many modules to prefetch ahead; 0 disables)
and DIFFSYNTH_PREFETCH_MIN_BYTES (skip modules smaller than this).
"""
import itertools
import os
import warnings

import torch

_STREAM_APIS = ("Stream", "current_stream", "stream", "mem_get_info", "memory_reserved", "memory_allocated")


def _stream_backend(device_type):
    backend = getattr(torch, device_type, None)
    if backend is not None and all(hasattr(backend, api) for api in _STREAM_APIS):
        return backend
    return None


class PrefetchScheduler:
    def __init__(self):
        self.order = []
        self.pos = {}
        self.pending = {}
        self.copy_stream = None

    def consume(self, wrapper):
        entry = self.pending.pop(id(wrapper), None)
        if entry is None:
            return None
        replica, event = entry
        getattr(torch, wrapper.computation_device_type).current_stream().wait_event(event)
        return replica

    def advance(self, wrapper, depth):
        wid = id(wrapper)
        if wid not in self.pos:
            self.pos[wid] = len(self.order)
            self.order.append(wrapper)
            return
        p = self.pos[wid]
        n = len(self.order)
        for k in range(1, depth + 1):
            self.prefetch(self.order[(p + k) % n])

    def prefetch(self, wrapper):
        if not wrapper._prefetch_eligible() or id(wrapper) in self.pending:
            return
        nbytes = wrapper._prefetch_nbytes()
        device = wrapper.computation_device
        backend = getattr(torch, wrapper.computation_device_type)
        free_drv, _ = backend.mem_get_info(device)
        cached = backend.memory_reserved(device) - backend.memory_allocated(device)
        if free_drv + cached < nbytes:
            return
        if self.copy_stream is None:
            self.copy_stream = backend.Stream(device=device)
        try:
            replica = wrapper.cast_to(wrapper.module, wrapper.computation_dtype, device, copy_stream=self.copy_stream)
            event = self.copy_stream.record_event()
        except torch.OutOfMemoryError:
            return
        self.pending[id(wrapper)] = (replica, event)

    def discard(self, wrapper):
        self.pending.pop(id(wrapper), None)

    def invalidate(self, wrapper):
        self.discard(wrapper)
        wid = id(wrapper)
        if wid in self.pos:
            del self.pos[wid]
            self.order = [w for w in self.order if w is not wrapper]
            self.pos = {id(w): i for i, w in enumerate(self.order)}


_scheduler = None


def get_scheduler():
    global _scheduler
    if _scheduler is None:
        _scheduler = PrefetchScheduler()
    return _scheduler


class PrefetchMixin:
    prefetch_depth = int(os.environ.get("DIFFSYNTH_PREFETCH_DEPTH", 1))
    prefetch_min_bytes = int(os.environ.get("DIFFSYNTH_PREFETCH_MIN_BYTES", 64 * 1024**2))

    def _prefetch_nbytes(self):
        return sum(
            t.numel() * t.element_size()
            for t in itertools.chain(self.module.parameters(), self.module.buffers())
            if t is not None
        )

    def _prefetch_eligible(self):
        if self.prefetch_depth <= 0 or self.state != 1:
            return False
        if _stream_backend(self.computation_device_type) is None:
            warnings.warn(f"Device '{self.computation_device_type}' does not support prefetch.")
            return False
        if self.disk_offload and self.onload_device == "disk":
            return False
        if (self.onload_dtype, self.onload_device) == (self.computation_dtype, self.computation_device):
            return False
        return self._prefetch_nbytes() >= self.prefetch_min_bytes

    def computation(self):
        if self.prefetch_depth > 0:
            scheduler = get_scheduler()
            if self._prefetch_eligible():
                replica = scheduler.consume(self)
                if replica is None:
                    replica = super().computation()
                scheduler.advance(self, self.prefetch_depth)
                return replica
            # e.g. promoted to resident after being prefetched: drop the stale replica
            scheduler.discard(self)
        return super().computation()

    def offload(self):
        if self.prefetch_depth > 0:
            get_scheduler().invalidate(self)
        super().offload()