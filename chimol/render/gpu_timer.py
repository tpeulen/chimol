"""GPU-side frame timing.

A frame's wall-clock time on the CPU says when Python finished *encoding*;
the GPU may still be working on it, which is how a benchmark that never
waits reports a frame rate the screen never shows. :class:`GpuTimer` gives
two numbers per frame:

* **scene pass** -- timestamp queries written at the beginning and end of the
  main geometry pass (``timestamp_writes`` on its descriptor), when the device
  has ``timestamp-query``. This is where impostors, cartoons and surfaces are
  rasterised and shaded, so it is the number the rendering WPs move.
* **submit to idle** -- wall time from ``queue.submit`` until a readback
  queued behind the frame returns: an upper bound on the whole frame's GPU time,
  available on every device.

Bracketing the encoder with two tiny compute passes instead was tried first
and measures nothing on Metal: an empty pass writes no timestamps (both read
back 0), and with a dispatch in it the two stamps land 0.1 ms apart whatever
the frame -- the compute stamps do not order against the render passes on a
tile-based GPU. Per-pass stamps on the render pass itself are what the
specification guarantees.

Chrome quantises timestamps to 100 us unless developer features are on, so in
a page the numbers are coarse.

Benchmarks may also stamp **named passes** (PRD-129: the sharpen pass, GTAO and
the post-lighting multiply): a pass asks :meth:`GpuTimer.named_writes` for its
``timestamp_writes`` and :meth:`GpuTimer.read` leaves the times in
:attr:`GpuTimer.passes_ms`. A renderer without a timer pays nothing.

On a tile-based GPU (Apple's) a pass's *begin* stamp is written when the pass
is scheduled, which can be long before the passes it depends on have finished,
so ``passes_ms`` of a pass late in the frame reads as the sum of everything
before it (measured: the TAA resolve "took" 3.7 ms in a frame whose GPU work
was 5 ms). The *end* stamps are ordered, so :attr:`GpuTimer.ends_ms` -- each
named pass's end minus the scene pass's end -- is the number to difference:
what a pass adds is the change in the next end stamp between an A/B pair.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np

FEATURE = "timestamp-query"

#: How many named passes one frame may stamp (two queries each).
MAX_NAMED = 8


def supports(device) -> bool:
    """Whether ``device`` was created with the timestamp-query feature."""
    try:
        return FEATURE in set(device.features)
    except Exception:  # noqa: BLE001 - a device that cannot say has none
        return False


class GpuTimer:
    """Time the scene pass with timestamps and the frame to GPU idle.

    Attach to a renderer as ``renderer.gpu_timer``. The renderer asks
    :meth:`pass_writes` for its scene pass's ``timestamp_writes``, calls
    :meth:`end` on the encoder before finishing it and :meth:`submitted` right
    after the submit. :meth:`read` then waits for the GPU and returns
    ``(scene_pass_ms, submit_to_idle_ms)``; the first is ``None`` on a device
    without timestamp queries.
    """

    def __init__(self, device) -> None:
        from emtk.gpu import api as wgpu

        self.device = device
        self.timestamps = supports(device)
        self._queries = None
        self._resolve = None
        if self.timestamps:
            self._queries = device.create_query_set(type="timestamp",
                                                    count=2 + 2 * MAX_NAMED)
            self._resolve = device.create_buffer(
                size=8 * (2 + 2 * MAX_NAMED),
                # QUERY_RESOLVE is 0x200 in the WebGPU spec; emtk's enum
                # table does not name it, so the spec value stands in.
                usage=getattr(wgpu.BufferUsage, "QUERY_RESOLVE", 0x200)
                | wgpu.BufferUsage.COPY_SRC,
            )
        # A 4-byte buffer to read back as the sync point: `read_buffer`
        # queues a copy behind the frame and maps it, so it returns only once
        # the frame is done. (`on_submitted_work_done_sync` would say it more
        # directly and raises a cffi TypeError in wgpu-py 0.32.)
        self._sync = device.create_buffer(size=4, usage=wgpu.BufferUsage.COPY_SRC)
        self._resolved = False
        self._submitted_at: Optional[float] = None
        #: Named passes stamped this frame, in order: name -> query pair index.
        self._named: dict[str, int] = {}
        #: The named passes' GPU times of the last frame :meth:`read` waited for.
        self.passes_ms: dict[str, float] = {}
        #: Each named pass's end stamp minus the scene pass's end, ms.
        self.ends_ms: dict[str, float] = {}

    def named_writes(self, name: str) -> Optional[dict]:
        """``timestamp_writes`` for the pass called ``name``, or ``None``.

        ``None`` without the feature or once :data:`MAX_NAMED` passes are
        stamped this frame; a pass stamped twice keeps its last time.
        """
        if not self.timestamps:
            return None
        slot = self._named.get(name)
        if slot is None:
            if len(self._named) >= MAX_NAMED:
                return None
            slot = self._named[name] = len(self._named)
        return {"query_set": self._queries,
                "beginning_of_pass_write_index": 2 + 2 * slot,
                "end_of_pass_write_index": 3 + 2 * slot}

    def pass_writes(self) -> Optional[dict]:
        """``timestamp_writes`` for the scene pass, or ``None`` without the feature."""
        if not self.timestamps:
            return None
        return {"query_set": self._queries,
                "beginning_of_pass_write_index": 0,
                "end_of_pass_write_index": 1}

    def end(self, encoder) -> None:
        """Resolve the stamps into the read buffer at the end of ``encoder``."""
        if self.timestamps:
            count = 2 + 2 * len(self._named)
            encoder.resolve_query_set(self._queries, 0, count, self._resolve, 0)
            self._resolved = True

    def submitted(self) -> None:
        """Note the moment the frame was handed to the queue."""
        self._submitted_at = time.perf_counter()

    def read(self) -> tuple[Optional[float], Optional[float]]:
        """Wait for the GPU; ``(scene_pass_ms, submit_to_idle_ms)``."""
        if self._submitted_at is None:
            return None, None
        self.device.queue.read_buffer(self._sync)
        idle_ms = (time.perf_counter() - self._submitted_at) * 1000.0
        self._submitted_at = None
        scene_ms = None
        named, self._named = self._named, {}
        self.passes_ms = {}
        self.ends_ms = {}
        if self._resolved:
            self._resolved = False
            stamps = np.frombuffer(self.device.queue.read_buffer(self._resolve),
                                   dtype=np.uint64)
            start, stop = int(stamps[0]), int(stamps[1])
            if stop > start:
                scene_ms = (stop - start) / 1e6
            for name, slot in named.items():
                start, stop = int(stamps[2 + 2 * slot]), int(stamps[3 + 2 * slot])
                if stop > start:
                    self.passes_ms[name] = (stop - start) / 1e6
                    if stamps[1] > 0:
                        self.ends_ms[name] = (stop - int(stamps[1])) / 1e6
        return scene_ms, idle_ms


class LatentGpuTimer(GpuTimer):
    """The scene pass's GPU time, read a frame or two late without a stall.

    For the dynamic-resolution controller: a window cannot
    wait for its own frame to finish, so the stamps are copied into one of two
    staging buffers, mapped asynchronously, and picked up by :meth:`poll` at
    a later frame once wgpu says the mapping has landed -- the same two-slot
    scheme (and the same non-blocking readiness check) as the HiZ readback in
    the renderer. :meth:`poll` returns the newest finished measurement, or
    ``None`` before the first one.
    """

    def __init__(self, device) -> None:
        super().__init__(device)
        from emtk.gpu import api as wgpu

        self._slots = []
        if self.timestamps:
            for _ in range(2):
                buf = device.create_buffer(
                    size=16, usage=wgpu.BufferUsage.MAP_READ | wgpu.BufferUsage.COPY_DST)
                self._slots.append({"buffer": buf, "state": "free", "promise": None})
        self.last_ms: Optional[float] = None

    def named_writes(self, name: str) -> Optional[dict]:
        return None                          # a window stamps the scene pass only

    def pass_writes(self) -> Optional[dict]:
        if not any(slot["state"] == "free" for slot in self._slots):
            return None                      # both in flight: skip this frame
        return super().pass_writes()

    def end(self, encoder) -> None:
        if not self.timestamps:
            return
        slot = next((s for s in self._slots if s["state"] == "free"), None)
        if slot is None:
            return
        encoder.resolve_query_set(self._queries, 0, 2, self._resolve, 0)
        encoder.copy_buffer_to_buffer(self._resolve, 0, slot["buffer"], 0, 16)
        slot["state"] = "copying"

    def submitted(self) -> None:
        for slot in self._slots:
            if slot["state"] == "copying":
                slot["promise"] = slot["buffer"].map_async(1)   # MapMode.READ
                slot["state"] = "submitted"

    def poll(self) -> Optional[float]:
        """The newest finished scene-pass time in ms (never blocks on work in flight)."""
        for slot in self._slots:
            if slot["state"] != "submitted":
                continue
            promise = slot["promise"]
            ready = getattr(promise, "_thread_event", None)
            if ready is not None and not ready.is_set():
                continue
            buffer = slot["buffer"]
            try:
                promise.sync_wait()
                start, stop = (int(v) for v in np.frombuffer(
                    bytes(buffer.read_mapped()), dtype=np.uint64)[:2])
                if stop > start:
                    self.last_ms = (stop - start) / 1e6
            except Exception:  # noqa: BLE001 - a lost measurement is not an error
                pass
            finally:
                try:
                    buffer.unmap()
                except Exception:  # noqa: BLE001 - never mapped; nothing to undo
                    pass
                slot["promise"] = None
                slot["state"] = "free"
        return self.last_ms
