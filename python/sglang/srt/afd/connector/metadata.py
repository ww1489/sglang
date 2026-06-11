"""AFD metadata definitions for communication between attention and FFN workers."""

import time
from dataclasses import dataclass, field
from typing import Any

import torch


@dataclass
class AFDConnectorMetadata:
    """Lightweight AFD metadata containing core information needed for communication."""

    layer_idx: int
    stage_idx: int
    seq_lens: list[int]
    dtype: torch.dtype
    device: torch.device
    topk_idx: torch.Tensor | None = None
    topk_weights: torch.Tensor | None = None
    moe_expert_num: int | None = None
    shared_expert_num: int | None = None
    scale: torch.Tensor | None = None
    expertTokenNumsOut: torch.Tensor | None = None
    recv_handle_list: list[Any] | None = None
    request_id: str | None = None
    timestamp: float | None = None
    num_of_stages: int = 1
    afd_tokens_lens: list = field(default_factory=list)

    def __post_init__(self):
        if not self.seq_lens:
            raise ValueError("seq_lens cannot be empty")
        if any(length < 0 for length in self.seq_lens):
            raise ValueError("All sequence lengths must be non-negative")

    @property
    def total_tokens(self) -> int:
        return sum(self.seq_lens)

    @property
    def num_sequences(self) -> int:
        return len(self.seq_lens)

    @property
    def is_single_sequence(self) -> bool:
        return len(self.seq_lens) == 1

    @property
    def is_multi_sequence(self) -> bool:
        return len(self.seq_lens) > 1

    @classmethod
    def create_attention_metadata(
        cls,
        layer_idx: int,
        stage_idx: int,
        seq_len: int,
        dtype: torch.dtype,
        device: torch.device,
        request_id: str | None = None,
        num_of_stages: int = 1,
        afd_tokens_lens: list[int] | None = None,
    ) -> "AFDConnectorMetadata":
        return cls(
            layer_idx=layer_idx,
            stage_idx=stage_idx,
            seq_lens=[seq_len],
            dtype=dtype,
            device=device,
            request_id=request_id,
            timestamp=time.time(),
            num_of_stages=num_of_stages,
            afd_tokens_lens=afd_tokens_lens or [],
        )

    @classmethod
    def create_ffn_metadata(
        cls,
        layer_idx: int,
        stage_idx: int,
        seq_lens: list[int],
        dtype: torch.dtype,
        device: torch.device,
        request_id: str | None = None,
    ) -> "AFDConnectorMetadata":
        return cls(
            layer_idx=layer_idx,
            stage_idx=stage_idx,
            seq_lens=seq_lens.copy(),
            dtype=dtype,
            device=device,
            request_id=request_id,
            timestamp=time.time(),
        )

    def get_split_indices(self) -> list[int]:
        if len(self.seq_lens) <= 1:
            return []
        indices = []
        cumsum = 0
        for length in self.seq_lens[:-1]:
            cumsum += length
            indices.append(cumsum)
        return indices

    def validate_tensor_shape(self, tensor_shape: tuple[int, ...]) -> bool:
        if len(tensor_shape) < 1:
            return False
        return tensor_shape[0] == self.total_tokens
