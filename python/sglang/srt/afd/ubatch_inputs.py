"""ForwardBatch slicing helpers for AFD ubatches."""

from __future__ import annotations

import copy
from typing import Any

import torch

from sglang.srt.afd.ubatch_utils import UBatchSlice


TOKEN_FIELDS = (
    "input_ids",
    "positions",
    "out_cache_loc",
    "input_embeds",
    "token_type_ids",
)

REQUEST_FIELDS = (
    "req_pool_indices",
    "seq_lens",
    "seq_lens_cpu",
    "extend_seq_lens",
    "extend_prefix_lens",
    "extend_start_loc",
    "extend_prefix_lens_cpu",
    "extend_seq_lens_cpu",
    "extend_logprob_start_lens_cpu",
    "lora_ids",
)


def slice_forward_batch_for_ubatch(
    forward_batch: Any,
    ubatch_slice: UBatchSlice,
    *,
    afd_forward_info: Any | None = None,
):
    child = copy.copy(forward_batch)

    original_extend_seq_lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
    original_extend_prefix_lens_cpu = getattr(
        forward_batch, "extend_prefix_lens_cpu", None
    )
    original_num_tokens = _get_num_tokens(forward_batch)

    for field_name in TOKEN_FIELDS:
        _slice_field(child, field_name, ubatch_slice.token_slice)

    for field_name in REQUEST_FIELDS:
        _slice_field(child, field_name, ubatch_slice.request_slice)

    _adjust_split_extend_metadata(
        child,
        ubatch_slice,
        original_extend_seq_lens_cpu,
        original_extend_prefix_lens_cpu,
        original_num_tokens,
    )

    if afd_forward_info is not None:
        child.afd_forward_info = afd_forward_info

    if hasattr(child, "batch_size"):
        req_pool_indices = getattr(child, "req_pool_indices", None)
        if req_pool_indices is not None:
            child.batch_size = len(req_pool_indices)
        else:
            child.batch_size = (
                ubatch_slice.request_slice.stop - ubatch_slice.request_slice.start
            )

    return child


def _slice_field(obj: Any, field_name: str, field_slice: slice) -> None:
    value = getattr(obj, field_name, None)
    if value is None:
        return
    if hasattr(value, "shape"):
        if value.ndim >= 2 and field_name == "positions":
            setattr(obj, field_name, value[..., field_slice])
        else:
            setattr(obj, field_name, value[field_slice])
    elif isinstance(value, list):
        setattr(obj, field_name, value[field_slice])


def _adjust_split_extend_metadata(
    child: Any,
    ubatch_slice: UBatchSlice,
    extend_seq_lens_cpu: Any,
    extend_prefix_lens_cpu: Any,
    original_num_tokens: int | None,
) -> None:
    if extend_seq_lens_cpu is None or extend_prefix_lens_cpu is None:
        if hasattr(child, "extend_num_tokens"):
            child.extend_num_tokens = ubatch_slice.num_tokens
        return

    extend_seq_lens = _to_int_list(extend_seq_lens_cpu)
    extend_prefix_lens = _to_int_list(extend_prefix_lens_cpu)
    if not extend_seq_lens:
        return
    if original_num_tokens is not None:
        padding_tokens = original_num_tokens - sum(extend_seq_lens)
        if padding_tokens > 0:
            extend_seq_lens[-1] += padding_tokens

    cu_tokens = [0]
    for seq_len in extend_seq_lens:
        cu_tokens.append(cu_tokens[-1] + seq_len)

    token_start = ubatch_slice.token_slice.start
    token_stop = ubatch_slice.token_slice.stop
    req_start = ubatch_slice.request_slice.start
    req_stop = min(ubatch_slice.request_slice.stop, len(extend_seq_lens))

    new_extend_lens = []
    new_prefix_lens = []
    for req_idx in range(req_start, req_stop):
        req_token_start = cu_tokens[req_idx]
        req_token_stop = cu_tokens[req_idx + 1]
        overlap_start = max(token_start, req_token_start)
        overlap_stop = min(token_stop, req_token_stop)
        if overlap_stop <= overlap_start:
            continue

        new_extend_len = overlap_stop - overlap_start
        new_prefix_len = extend_prefix_lens[req_idx] + (
            overlap_start - req_token_start
        )
        new_extend_lens.append(new_extend_len)
        new_prefix_lens.append(new_prefix_len)

    if not new_extend_lens:
        return

    new_seq_lens = [
        prefix_len + extend_len
        for prefix_len, extend_len in zip(new_prefix_lens, new_extend_lens)
    ]
    _set_cpu_field_like(
        child, "extend_seq_lens_cpu", extend_seq_lens_cpu, new_extend_lens
    )
    _set_cpu_field_like(
        child, "extend_prefix_lens_cpu", extend_prefix_lens_cpu, new_prefix_lens
    )
    _set_cpu_field_like(
        child, "seq_lens_cpu", getattr(child, "seq_lens_cpu", None), new_seq_lens
    )
    _set_device_field_like(child, "extend_seq_lens", new_extend_lens)
    _set_device_field_like(child, "extend_prefix_lens", new_prefix_lens)
    _set_device_field_like(child, "seq_lens", new_seq_lens)
    _set_extend_start_loc(child, new_extend_lens)
    if hasattr(child, "extend_num_tokens"):
        child.extend_num_tokens = sum(new_extend_lens)
    if hasattr(child, "seq_lens_sum"):
        child.seq_lens_sum = sum(new_seq_lens)


def _to_int_list(value: Any) -> list[int]:
    if isinstance(value, torch.Tensor):
        return [int(item) for item in value.detach().cpu().tolist()]
    return [int(item) for item in value]


def _get_num_tokens(forward_batch: Any) -> int | None:
    input_ids = getattr(forward_batch, "input_ids", None)
    if input_ids is None or not hasattr(input_ids, "shape"):
        return None
    return int(input_ids.shape[0])


def _set_cpu_field_like(child: Any, field_name: str, old_value: Any, values: list[int]):
    if old_value is None or not hasattr(child, field_name):
        return
    if isinstance(old_value, torch.Tensor):
        setattr(child, field_name, torch.tensor(values, dtype=old_value.dtype))
    else:
        setattr(child, field_name, list(values))


def _set_device_field_like(child: Any, field_name: str, values: list[int]):
    old_value = getattr(child, field_name, None)
    if old_value is None:
        return
    setattr(
        child,
        field_name,
        torch.tensor(values, dtype=old_value.dtype, device=old_value.device),
    )


def _set_extend_start_loc(child: Any, extend_lens: list[int]):
    old_value = getattr(child, "extend_start_loc", None)
    if old_value is None:
        return
    starts = [0]
    for seq_len in extend_lens[:-1]:
        starts.append(starts[-1] + seq_len)
    setattr(
        child,
        "extend_start_loc",
        torch.tensor(starts, dtype=old_value.dtype, device=old_value.device),
    )
