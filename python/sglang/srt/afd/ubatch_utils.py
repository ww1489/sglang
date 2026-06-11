"""Utilities for AFD microbatch slicing.

The slicing semantics intentionally follow vLLM's DBO ubatch utilities:
split points are computed from the padded token count, and all remainder /
padding is carried by the last ubatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

import numpy as np


@dataclass
class UBatchSlice:
    request_slice: slice
    token_slice: slice

    def is_empty(self) -> bool:
        return (
            self.request_slice.start == self.request_slice.stop
            or self.token_slice.start == self.token_slice.stop
        )

    @property
    def num_tokens(self) -> int:
        return self.token_slice.stop - self.token_slice.start


UBatchSlices: TypeAlias = list[UBatchSlice]


def is_last_ubatch_empty(
    orig_num_tokens: int, padded_num_tokens: int, num_ubatches: int
) -> bool:
    return (padded_num_tokens // num_ubatches) * (num_ubatches - 1) >= orig_num_tokens


def check_ubatch_thresholds(config, num_tokens: int, uniform_decode: bool) -> bool:
    if not getattr(config, "enable_afd_ubatching", True):
        return False

    if uniform_decode:
        threshold = getattr(config, "afd_ubatch_decode_token_threshold", 32)
    else:
        threshold = getattr(config, "afd_ubatch_prefill_token_threshold", 512)
    return num_tokens >= threshold


def _pad_out_ubatch_slices(
    ubatch_slices: UBatchSlices, num_total_tokens: int, num_reqs_padded: int
) -> UBatchSlices:
    last_slice = ubatch_slices[-1]
    padded_last_request_slice = slice(last_slice.request_slice.start, num_reqs_padded)
    padded_last_token_slice = slice(last_slice.token_slice.start, num_total_tokens)

    return ubatch_slices[:-1] + [
        UBatchSlice(padded_last_request_slice, padded_last_token_slice)
    ]


def maybe_create_ubatch_slices(
    should_ubatch: bool,
    num_scheduled_tokens: np.ndarray,
    num_tokens_padded: int,
    num_reqs_padded: int,
    num_ubatches: int,
    split_point: list[int] | int | None = None,
) -> tuple[UBatchSlices | None, UBatchSlices | None]:
    if not should_ubatch:
        return None, None
    if num_ubatches <= 0:
        raise ValueError("num_ubatches must be positive")
    if len(num_scheduled_tokens) == 0:
        raise ValueError("num_scheduled_tokens must be non-empty when ubatching")

    if split_point is None:
        split_point = int(num_tokens_padded) // num_ubatches

    token_split_points = [split_point * i for i in range(1, num_ubatches)]

    cu_num_tokens = np.zeros(len(num_scheduled_tokens) + 1, dtype=np.int32)
    np.cumsum(num_scheduled_tokens, dtype=np.int32, out=cu_num_tokens[1:])

    ubatch_slices = []
    start_token = 0
    all_points = token_split_points + [cu_num_tokens[-1]]

    for end_token in all_points:
        token_slice = slice(start_token, int(end_token))
        req_start = int(np.searchsorted(cu_num_tokens, start_token, side="right") - 1)
        req_stop = int(np.searchsorted(cu_num_tokens, end_token, side="left"))

        ubatch_slices.append(UBatchSlice(slice(req_start, req_stop), token_slice))
        start_token = int(end_token)

    ubatch_slices_padded = _pad_out_ubatch_slices(
        ubatch_slices, num_tokens_padded, num_reqs_padded
    )

    assert sum(s.num_tokens for s in ubatch_slices_padded) == num_tokens_padded
    return ubatch_slices, ubatch_slices_padded
