"""NVTX annotations for inspecting SGLang model forwards in Nsight Systems."""

from __future__ import annotations

import logging
import os
from contextlib import nullcontext
from functools import wraps
from typing import Iterable

import torch
from torch import nn

logger = logging.getLogger(__name__)

_ENABLE_ENV = "SGLANG_AFD_ENABLE_FORWARD_NVTX"
_TARGET_MODULE_PREFIXES = ("sglang.srt.models.", "sglang.srt.layers.")


def should_enable_sglang_forward_nvtx_annotation() -> bool:
    return os.environ.get(_ENABLE_ENV, "0").lower() in ("1", "true", "yes", "on")


def _iter_target_module_classes(model: nn.Module) -> Iterable[type[nn.Module]]:
    seen = set()
    for module in model.modules():
        cls = module.__class__
        if cls in seen:
            continue
        seen.add(cls)
        module_name = getattr(cls, "__module__", "")
        if module_name.startswith(_TARGET_MODULE_PREFIXES):
            yield cls


def _nvtx_range(name: str):
    nvtx = getattr(torch.cuda, "nvtx", None)
    if nvtx is None or not hasattr(nvtx, "range"):
        return nullcontext()
    return nvtx.range(name)


def _wrap_forward(cls: type[nn.Module]) -> bool:
    original_forward = cls.forward
    if getattr(original_forward, "__sglang_nvtx_annotated__", False):
        return False

    @wraps(original_forward)
    def wrapped_forward(self, *args, **kwargs):
        msg = f"{self.__class__.__name__}.forward"
        with torch.profiler.record_function(msg):
            with _nvtx_range(msg):
                return original_forward(self, *args, **kwargs)

    wrapped_forward.__sglang_nvtx_annotated__ = True
    wrapped_forward.__sglang_nvtx_original__ = original_forward
    cls.forward = wrapped_forward
    return True


def install_sglang_forward_nvtx_annotation(
    model: nn.Module, *, enabled: bool | None = None
) -> int:
    if enabled is None:
        enabled = should_enable_sglang_forward_nvtx_annotation()
    if not enabled:
        return 0

    num_wrapped = 0
    for cls in _iter_target_module_classes(model):
        if _wrap_forward(cls):
            num_wrapped += 1

    if num_wrapped:
        logger.info(
            "Installed SGLang forward NVTX annotations for %d module classes",
            num_wrapped,
        )
    return num_wrapped
