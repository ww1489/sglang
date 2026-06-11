"""AFD microbatch execution context.

This module mirrors the vLLM DBO synchronization model closely enough for AFD:
one worker thread per ubatch, CPU event ping-pong between ubatches, and optional
compute/communication CUDA streams for stream handoff points.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any, Callable

import torch

from sglang.srt.utils import direct_register_custom_op

logger = logging.getLogger(__name__)


def _ts_ns() -> int:
    """Return current monotonic time in nanoseconds for overlap measurement."""
    return time.monotonic_ns()

_THREAD_ID_TO_CONTEXT: dict[int, int] = {}
_CURRENT_CONTEXTS: list["UBatchContext | None"] = []
_NUM_UBATCHES: int = 2


class UBatchContext:
    def __init__(
        self,
        id: int,
        comm_stream: torch.cuda.Stream | None,
        compute_stream: torch.cuda.Stream | None,
        forward_context: Any,
        ready_barrier: threading.Barrier,
        cpu_wait_event: threading.Event,
        cpu_signal_event: threading.Event,
        gpu_comm_done_event: torch.cuda.Event | None = None,
        gpu_compute_done_event: torch.cuda.Event | None = None,
        schedule: str = "default",
    ):
        self.id = id
        self.comm_stream = comm_stream
        self.compute_stream = compute_stream
        self.forward_context = forward_context
        self.ready_barrier = ready_barrier
        self.cpu_wait_event = cpu_wait_event
        self.cpu_signal_event = cpu_signal_event
        self.current_stream = compute_stream
        self.gpu_comm_done_event = gpu_comm_done_event
        self.gpu_compute_done_event = gpu_compute_done_event
        self.schedule = schedule
        self.recv_hook: Callable[[], None] | None = None

    def __enter__(self):
        _THREAD_ID_TO_CONTEXT[threading.get_ident()] = self.id
        _CURRENT_CONTEXTS[self.id] = self
        logger.debug("[AFD-PHASE2] ubatch thread ready: id=%d", self.id)
        self.ready_barrier.wait()
        self.cpu_wait_event.wait()
        self.cpu_wait_event.clear()
        self._restore_context()
        self.update_stream(self.compute_stream)
        logger.debug("[AFD-PHASE2] ubatch thread enter: id=%d", self.id)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.maybe_run_recv_hook()
            self.cpu_signal_event.set()
            self.cpu_wait_event.clear()
            logger.debug("[AFD-PHASE2] ubatch thread exit: id=%d", self.id)
        finally:
            _CURRENT_CONTEXTS[self.id] = None
            _THREAD_ID_TO_CONTEXT.pop(threading.get_ident(), None)
        return False

    def update_stream(self, stream: torch.cuda.Stream | None):
        self.current_stream = stream
        if stream is not None:
            torch.cuda.set_stream(stream)

    def _current_stream(self) -> torch.cuda.Stream | None:
        stream = self.current_stream or self.compute_stream or self.comm_stream
        if stream is None:
            return None
        return torch.cuda.current_stream(stream.device)

    def _restore_context(self):
        restore = getattr(self.forward_context, "_afd_restore_context", None)
        if restore is not None:
            restore()
        elif callable(self.forward_context):
            self.forward_context()

    def _signal_comm_done(self):
        if self.comm_stream is not None and self.gpu_comm_done_event is not None:
            self.gpu_comm_done_event.record(self.comm_stream)

    def _signal_compute_done(self):
        if self.compute_stream is not None and self.gpu_compute_done_event is not None:
            self.gpu_compute_done_event.record(self.compute_stream)

    def _wait_compute_done(self):
        if self.comm_stream is not None and self.gpu_compute_done_event is not None:
            self.comm_stream.wait_event(self.gpu_compute_done_event)

    def _wait_comm_done(self):
        if self.compute_stream is not None and self.gpu_comm_done_event is not None:
            self.compute_stream.wait_event(self.gpu_comm_done_event)

    def _cpu_yield(self):
        logger.debug("[AFD-PHASE2] ubatch yield: id=%d", self.id)
        assert not self.cpu_wait_event.is_set()
        t_yield_start = _ts_ns()
        self.cpu_signal_event.set()
        self.cpu_wait_event.wait()
        t_yield_end = _ts_ns()
        self.cpu_wait_event.clear()
        self._restore_context()
        logger.info(
            "[AFD-DBO] stage=%d yield: suspended_ns=%d (%.3f ms)",
            self.id,
            t_yield_end - t_yield_start,
            (t_yield_end - t_yield_start) / 1e6,
        )

    def switch_to_comm(self):
        self.update_stream(self.comm_stream)

    def switch_to_compute(self):
        self.update_stream(self.compute_stream)

    def switch_to_comm_sync(self):
        self._signal_compute_done()
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def switch_to_compute_sync(self):
        self._signal_comm_done()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()

    def maybe_run_recv_hook(self):
        if self.recv_hook is not None:
            self.recv_hook()
            self.recv_hook = None

    def yield_(self):
        self.current_stream = self._current_stream()
        self._cpu_yield()
        self.update_stream(self.current_stream)

    def yield_and_switch_from_compute_to_comm(self):
        self._signal_compute_done()
        self._cpu_yield()
        self.update_stream(self.comm_stream)
        self._wait_compute_done()

    def yield_and_switch_from_comm_to_compute(self):
        self._signal_comm_done()
        self._cpu_yield()
        self.update_stream(self.compute_stream)
        self._wait_comm_done()


def dbo_enabled() -> bool:
    return threading.get_ident() in _THREAD_ID_TO_CONTEXT


def dbo_current_ubatch_id() -> int:
    return _THREAD_ID_TO_CONTEXT.get(threading.get_ident(), 0)


def _register_ubatch_function(func):
    def wrapper(*args, **kwargs):
        ctx_idx = _THREAD_ID_TO_CONTEXT.get(threading.get_ident())
        if ctx_idx is None:
            return None
        ctx = _CURRENT_CONTEXTS[ctx_idx]
        if ctx is None:
            return None
        return func(ctx, *args, **kwargs)

    return wrapper


dbo_maybe_run_recv_hook = _register_ubatch_function(UBatchContext.maybe_run_recv_hook)
dbo_yield = _register_ubatch_function(UBatchContext.yield_)
dbo_yield_and_switch_from_compute_to_comm = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_compute_to_comm
)
dbo_yield_and_switch_from_comm_to_compute = _register_ubatch_function(
    UBatchContext.yield_and_switch_from_comm_to_compute
)
dbo_switch_to_comm = _register_ubatch_function(UBatchContext.switch_to_comm)
dbo_switch_to_compute = _register_ubatch_function(UBatchContext.switch_to_compute)
dbo_switch_to_comm_sync = _register_ubatch_function(UBatchContext.switch_to_comm_sync)
dbo_switch_to_compute_sync = _register_ubatch_function(
    UBatchContext.switch_to_compute_sync
)


def dbo_register_recv_hook(recv_hook):
    ctx_idx = _THREAD_ID_TO_CONTEXT.get(threading.get_ident())
    if ctx_idx is None:
        return
    next_ctx = _CURRENT_CONTEXTS[(ctx_idx + 1) % _NUM_UBATCHES]
    if next_ctx is not None:
        next_ctx.recv_hook = recv_hook


def dbo_get_previous_event(func, *args, **kwargs):
    ctx_idx = _THREAD_ID_TO_CONTEXT.get(threading.get_ident())
    if ctx_idx is None:
        return func(*args, **kwargs)
    ctx = _CURRENT_CONTEXTS[ctx_idx]
    if ctx is None or ctx.compute_stream is None:
        return func(*args, **kwargs)
    with torch.cuda.stream(ctx.compute_stream):
        return func(*args, **kwargs)


def _make_cuda_event() -> torch.cuda.Event | None:
    if not torch.cuda.is_available():
        return None
    return torch.cuda.Event()


def make_ubatch_contexts(
    num_micro_batches: int,
    compute_stream: torch.cuda.Stream | None,
    comm_stream: torch.cuda.Stream | None,
    forward_contexts: list[Any],
    ready_barrier: threading.Barrier,
    schedule: str = "default",
) -> list[UBatchContext]:
    global _NUM_UBATCHES, _CURRENT_CONTEXTS

    assert num_micro_batches > 1, "num_micro_batches must be greater than 1"
    _NUM_UBATCHES = num_micro_batches
    if len(_CURRENT_CONTEXTS) < num_micro_batches:
        _CURRENT_CONTEXTS.extend([None] * (num_micro_batches - len(_CURRENT_CONTEXTS)))

    cpu_events = [threading.Event() for _ in range(num_micro_batches)]
    contexts = []
    for idx in range(num_micro_batches):
        contexts.append(
            UBatchContext(
                id=idx,
                compute_stream=compute_stream,
                comm_stream=comm_stream,
                forward_context=forward_contexts[idx],
                ready_barrier=ready_barrier,
                cpu_wait_event=cpu_events[idx],
                cpu_signal_event=cpu_events[(idx + 1) % num_micro_batches],
                gpu_comm_done_event=_make_cuda_event(),
                gpu_compute_done_event=_make_cuda_event(),
                schedule=schedule,
            )
        )
    logger.debug(
        "[AFD-PHASE2] created ubatch contexts: num_micro_batches=%d, "
        "has_compute_stream=%s, has_comm_stream=%s",
        num_micro_batches,
        compute_stream is not None,
        comm_stream is not None,
    )
    return contexts


def manual_dbo_yield_op(x: torch.Tensor) -> torch.Tensor:
    if dbo_enabled():
        dbo_yield()
    return x


def manual_dbo_yield_fake(x: torch.Tensor) -> torch.Tensor:
    return x


direct_register_custom_op(
    op_name="manual_dbo_yield",
    op_func=manual_dbo_yield_op,
    mutates_args=["x"],
    fake_impl=manual_dbo_yield_fake,
)


def apply_dbo_yield(x: torch.Tensor) -> torch.Tensor:
    if not dbo_enabled():
        return x
    if x.is_cuda:
        return torch.ops.sglang.manual_dbo_yield(x)
    return manual_dbo_yield_op(x)
