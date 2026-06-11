"""AFD ubatch execution wrapper.

This mirrors vLLM's UBatchWrapper boundary for SGLang's AFD path: build one
child ForwardBatch per stage, attach per-stage AFD metadata, create ubatch
contexts, and run one worker thread per stage. Model-specific code supplies the
single-stage forward callable.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import torch

from sglang.srt.afd.ubatch_inputs import slice_forward_batch_for_ubatch
from sglang.srt.afd.ubatch_utils import UBatchSlice
from sglang.srt.afd.ubatching import make_ubatch_contexts

logger = logging.getLogger(__name__)

_AFD_ATTN_BACKEND_METADATA_FIELDS = (
    "forward_metadata",
    "forward_prefill_metadata",
    "forward_decode_metadata",
)


@dataclass
class AFDUBatchInput:
    stage_idx: int
    stage_start: int
    stage_len: int
    hidden_states: torch.Tensor
    residual: torch.Tensor | None
    positions: torch.Tensor
    forward_batch: Any
    afd_forward_info: Any


def capture_afd_attn_backend_metadata(forward_batch) -> None:
    attn_backend = getattr(forward_batch, "attn_backend", None)
    if attn_backend is None:
        return
    forward_batch._afd_attn_backend_metadata = {
        field_name: getattr(attn_backend, field_name)
        for field_name in _AFD_ATTN_BACKEND_METADATA_FIELDS
        if hasattr(attn_backend, field_name)
    }


def restore_afd_attn_backend_metadata(forward_batch) -> None:
    attn_backend = getattr(forward_batch, "attn_backend", None)
    metadata = getattr(forward_batch, "_afd_attn_backend_metadata", None)
    if attn_backend is None or metadata is None:
        return
    for field_name, value in metadata.items():
        setattr(attn_backend, field_name, value)


def install_afd_forward_context_restore(forward_batch) -> None:
    forward_batch._afd_restore_context = (
        lambda forward_batch=forward_batch: restore_afd_attn_backend_metadata(
            forward_batch
        )
    )


def slice_afd_positions(positions: torch.Tensor, token_slice: slice) -> torch.Tensor:
    if positions.dim() >= 2 and positions.shape[-1] >= token_slice.stop:
        return positions[..., token_slice]
    return positions[token_slice]


_AFD_COMM_STREAMS: dict[torch.device, torch.cuda.Stream] = {}


def get_afd_comm_stream(device: torch.device) -> torch.cuda.Stream:
    """Return a cached dedicated CUDA stream for AFD communication on `device`."""
    stream = _AFD_COMM_STREAMS.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _AFD_COMM_STREAMS[device] = stream
    return stream


def make_afd_stage_inputs(
    *,
    hidden_states: torch.Tensor,
    residual: torch.Tensor | None,
    positions: torch.Tensor,
    forward_batch: Any,
    afd_forward_info: Any,
) -> list[AFDUBatchInput]:
    """Build per-stage AFDUBatchInput list from a parent forward batch.

    Splits hidden_states/residual/positions by stage_lens, clones per-stage
    forward_info with the right stage_idx, and creates a sliced child
    ForwardBatch + reinitialized attention backend metadata for each stage.
    """
    stage_lens = list(afd_forward_info.afd_tokens_lens or [hidden_states.shape[0]])
    stage_starts = list(afd_forward_info.afd_tokens_start_loc or [0])
    num_stages = int(
        getattr(afd_forward_info, "num_of_stages", len(stage_lens)) or 1
    )
    stage_inputs = []

    for stage_idx, (stage_start, stage_len) in enumerate(
        zip(stage_starts, stage_lens)
    ):
        token_slice = slice(stage_start, stage_start + stage_len)
        ubatch_slices_padded = getattr(
            forward_batch, "afd_ubatch_slices_padded", None
        )
        if ubatch_slices_padded is not None:
            request_slice = ubatch_slices_padded[stage_idx].request_slice
        else:
            request_slice = slice(
                afd_forward_info.afd_reqs_start_loc[stage_idx],
                (
                    afd_forward_info.afd_reqs_start_loc[stage_idx + 1]
                    if stage_idx + 1 < num_stages
                    else None
                ),
            )

        child_info = afd_forward_info.clone()
        child_info.afd_stage_idx = stage_idx
        child_forward_batch = slice_forward_batch_for_ubatch(
            forward_batch,
            UBatchSlice(request_slice, token_slice),
            afd_forward_info=child_info,
        )
        child_positions = getattr(
            child_forward_batch,
            "positions",
            slice_afd_positions(positions, token_slice),
        )
        child_attn_backend = getattr(child_forward_batch, "attn_backend", None)
        child_forward_mode = getattr(child_forward_batch, "forward_mode", None)
        child_is_idle = (
            child_forward_mode is not None
            and hasattr(child_forward_mode, "is_idle")
            and child_forward_mode.is_idle()
        )
        if child_attn_backend is not None and not child_is_idle:
            child_attn_backend.init_forward_metadata(child_forward_batch)
            capture_afd_attn_backend_metadata(child_forward_batch)
            install_afd_forward_context_restore(child_forward_batch)

        stage_inputs.append(
            AFDUBatchInput(
                stage_idx=stage_idx,
                stage_start=stage_start,
                stage_len=stage_len,
                hidden_states=hidden_states[token_slice],
                residual=None if residual is None else residual[token_slice],
                positions=child_positions,
                forward_batch=child_forward_batch,
                afd_forward_info=child_info,
            )
        )

    return stage_inputs


class AFDUBatchWrapper:
    def __init__(self):
        self._comm_streams: dict[torch.device, torch.cuda.Stream] = {}

    def run(
        self,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: Any,
        afd_forward_info: Any,
        run_stage: Callable[[AFDUBatchInput], tuple[torch.Tensor, torch.Tensor | None]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        stage_inputs = make_afd_stage_inputs(
            hidden_states=hidden_states,
            residual=residual,
            positions=positions,
            forward_batch=forward_batch,
            afd_forward_info=afd_forward_info,
        )
        return self._run_ubatches(stage_inputs, run_stage)

    def _make_stage_inputs(
        self,
        *,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        positions: torch.Tensor,
        forward_batch: Any,
        afd_forward_info: Any,
    ) -> list[AFDUBatchInput]:
        return make_afd_stage_inputs(
            hidden_states=hidden_states,
            residual=residual,
            positions=positions,
            forward_batch=forward_batch,
            afd_forward_info=afd_forward_info,
        )

    def _run_ubatches(
        self,
        stage_inputs: list[AFDUBatchInput],
        run_stage: Callable[[AFDUBatchInput], tuple[torch.Tensor, torch.Tensor | None]],
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_stages = len(stage_inputs)
        hidden_states = stage_inputs[0].hidden_states
        compute_stream = None
        comm_stream = None
        if hidden_states.is_cuda:
            compute_stream = torch.cuda.current_stream(hidden_states.device)
            device = hidden_states.device
            comm_stream = self._comm_streams.get(device)
            if comm_stream is None:
                comm_stream = torch.cuda.Stream(device=device)
                self._comm_streams[device] = comm_stream

        ready_barrier = threading.Barrier(num_stages + 1)
        contexts = make_ubatch_contexts(
            num_micro_batches=num_stages,
            compute_stream=compute_stream,
            comm_stream=comm_stream,
            forward_contexts=[
                stage_input.forward_batch for stage_input in stage_inputs
            ],
            ready_barrier=ready_barrier,
        )
        results: list[tuple[torch.Tensor, torch.Tensor | None] | None] = [
            None
        ] * num_stages
        errors = []
        # Track per-stage wall-clock intervals for overlap detection
        stage_intervals: list[tuple[int, int]] = [(0, 0)] * num_stages

        def run_ubatch(stage_input: AFDUBatchInput):
            try:
                if hidden_states.is_cuda:
                    torch.cuda.set_device(hidden_states.device)
                with contexts[stage_input.stage_idx]:
                    t_start = time.monotonic_ns()
                    logger.info(
                        "[AFD-PHASE2] ubatch stage start: stage=%d/%d, tokens=%d, t_ns=%d",
                        stage_input.stage_idx,
                        num_stages,
                        stage_input.hidden_states.shape[0],
                        t_start,
                    )
                    results[stage_input.stage_idx] = run_stage(stage_input)
                    t_end = time.monotonic_ns()
                    stage_intervals[stage_input.stage_idx] = (t_start, t_end)
                    logger.info(
                        "[AFD-PHASE2] ubatch stage done: stage=%d/%d, "
                        "t_ns=%d, elapsed_ms=%.3f",
                        stage_input.stage_idx,
                        num_stages,
                        t_end,
                        (t_end - t_start) / 1e6,
                    )
            except BaseException as exc:
                errors.append((stage_input.stage_idx, exc))

        threads = [
            threading.Thread(target=run_ubatch, args=(stage_input,))
            for stage_input in stage_inputs
        ]
        for thread in threads:
            thread.start()
        ready_barrier.wait()
        contexts[0].cpu_wait_event.set()
        for thread in threads:
            thread.join()

        if errors:
            stage_idx, exc = errors[0]
            raise RuntimeError(f"AFD Phase 2 ubatch stage {stage_idx} failed") from exc

        # Compute and log overlap evidence
        if num_stages == 2:
            s0_start, s0_end = stage_intervals[0]
            s1_start, s1_end = stage_intervals[1]
            if s0_start > 0 and s1_start > 0:
                overlap_start = max(s0_start, s1_start)
                overlap_end = min(s0_end, s1_end)
                overlap_ns = max(0, overlap_end - overlap_start)
                total_ns = max(s0_end, s1_end) - min(s0_start, s1_start)
                s0_dur = s0_end - s0_start
                s1_dur = s1_end - s1_start
                serial_ns = s0_dur + s1_dur
                overlap_pct = (overlap_ns / serial_ns * 100) if serial_ns > 0 else 0
                logger.info(
                    "[AFD-OVERLAP] stages=2, "
                    "s0=[%d..%d](%.3f ms), s1=[%d..%d](%.3f ms), "
                    "overlap_ns=%d (%.3f ms, %.1f%% of serial), "
                    "wall_ms=%.3f, serial_ms=%.3f, speedup=%.2fx",
                    s0_start, s0_end, s0_dur / 1e6,
                    s1_start, s1_end, s1_dur / 1e6,
                    overlap_ns, overlap_ns / 1e6, overlap_pct,
                    total_ns / 1e6, serial_ns / 1e6,
                    serial_ns / total_ns if total_ns > 0 else 1.0,
                )

        stage_hidden_states = [result[0] for result in results if result is not None]
        stage_residuals = [
            result[1]
            for result in results
            if result is not None and result[1] is not None
        ]
        return (
            torch.cat(stage_hidden_states, dim=0),
            torch.cat(stage_residuals, dim=0) if stage_residuals else None,
        )
