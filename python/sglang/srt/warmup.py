from __future__ import annotations

import asyncio
import logging
import os
import re
from typing import TYPE_CHECKING, List

import numpy as np
import tqdm

from sglang.srt.afd.forward_info import AFD_WARMUP_CUSTOM_PARAM
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST
from sglang.srt.managers.io_struct import GenerateReqInput

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__file__)

_warmup_registry = {}


def should_skip_server_warmup(server_args) -> bool:
    """AFD no longer bypasses warmup by default.

    Keep this as a single decision point so startup paths can opt into the
    same behavior and unit tests can lock it down.
    """
    return bool(server_args.skip_server_warmup)


def get_custom_warmup_names(server_args) -> list[str]:
    if should_skip_server_warmup(server_args):
        return []

    warmup_names = []
    afd_config = getattr(server_args, "afd_config", None)
    if afd_config is not None and afd_config.is_attention_server:
        warmup_names.append("afd_moe")

    if server_args.warmups is not None:
        warmup_names.extend(
            name.strip() for name in server_args.warmups.split(",") if name.strip()
        )

    return list(dict.fromkeys(warmup_names))


def warmup(name: str):
    def decorator(fn):
        _warmup_registry[name] = fn
        return fn

    return decorator


async def execute_warmups(
    disaggregation_mode: str,
    warmup_names: List[str],
    tokenizer_manager: TokenizerManager,
):
    for warmup_name in warmup_names:
        if warmup_name not in _warmup_registry:
            logger.warning(f"Could not find custom warmup {warmup_name}")
            continue
        logger.info(f"Running warmup {warmup_name}")
        await _warmup_registry[warmup_name](disaggregation_mode, tokenizer_manager)


@warmup("voice_chat")
async def voice_chat(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    # this warms up the fused_moe triton kernels and caches them
    # if we don't do this we break real time inference for voice chat
    for i in tqdm.trange(1, 512):
        size = i * 4
        generate_req_input = GenerateReqInput(
            input_ids=(np.random.randint(2**16, size=[size])).tolist(),
            sampling_params={
                "max_new_tokens": 30,
                "temperature": 0.8,
                "stop_token_ids": [1],
                "min_p": 0.0,
            },
        )
        if disaggregation_mode != "null":
            generate_req_input.bootstrap_room = 0
            generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

        await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


def _get_afd_moe_warmup_token_sizes() -> list[int]:
    # DeepGEMM JIT compiles each GEMM shape "with all Ms", so one small
    # AFD fan-out request is enough by default and avoids repeated DP sync rounds.
    raw_sizes = os.getenv("SGLANG_AFD_MOE_WARMUP_TOKEN_SIZES", "16")
    sizes = []
    for raw_size in raw_sizes.split(","):
        raw_size = raw_size.strip()
        if not raw_size:
            continue
        size = int(raw_size)
        if size <= 0:
            raise ValueError("SGLANG_AFD_MOE_WARMUP_TOKEN_SIZES must be positive")
        sizes.append(size)
    return sizes


def _get_afd_moe_warmup_parallel_size(tokenizer_manager: TokenizerManager) -> int:
    server_args = getattr(tokenizer_manager, "server_args", None)
    afd_config = getattr(server_args, "afd_config", None)
    afd_size = getattr(afd_config, "afd_extra_config", {}).get("afd_size", "")
    match = re.match(r"(\d+)\D+(\d+)", afd_size)
    if match:
        return max(1, int(match.group(1)))
    return max(1, int(getattr(server_args, "dp_size", 1)))


async def _run_afd_moe_warmup_request(
    tokenizer_manager: TokenizerManager,
    size: int,
    data_parallel_rank: int,
    disaggregation_mode: str,
):
    generate_req_input = GenerateReqInput(
        input_ids=(np.random.randint(2**16, size=[size])).tolist(),
        sampling_params={
            "max_new_tokens": 1,
            "temperature": 0.0,
            "stop_token_ids": [1],
            "min_p": 0.0,
            "custom_params": {AFD_WARMUP_CUSTOM_PARAM: True},
        },
        data_parallel_rank=data_parallel_rank,
    )
    if disaggregation_mode != "null":
        generate_req_input.bootstrap_room = 0
        generate_req_input.bootstrap_host = FAKE_BOOTSTRAP_HOST

    await tokenizer_manager.generate_request(generate_req_input, None).__anext__()


@warmup("afd_moe")
async def afd_moe(disaggregation_mode: str, tokenizer_manager: TokenizerManager):
    parallel_size = _get_afd_moe_warmup_parallel_size(tokenizer_manager)
    for size in _get_afd_moe_warmup_token_sizes():
        await asyncio.gather(
            *(
                _run_afd_moe_warmup_request(
                    tokenizer_manager, size, data_parallel_rank, disaggregation_mode
                )
                for data_parallel_rank in range(parallel_size)
            )
        )
