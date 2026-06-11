"""Dummy AFD connector for testing without actual P2P communication."""

import logging
from typing import Any

import torch

from .base import AFDConnectorBase
from .metadata import AFDConnectorMetadata

logger = logging.getLogger(__name__)


class DummyAFDConnector(AFDConnectorBase):
    """No-op connector for testing and profiling without real NCCL."""

    def __init__(self, rank: int, local_rank: int, config):
        self.rank = rank
        self.local_rank = local_rank
        self.config = config
        self._initialized = False
        self.dp_metadata_list = {}
        self.world_rank = rank

    def close(self) -> None:
        self._initialized = False

    def init_afd_connector(self) -> None:
        self._initialized = True
        logger.info("DummyAFDConnector initialized (rank=%d)", self.rank)

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        metadata: AFDConnectorMetadata,
    ) -> Any:
        return None

    def recv_ffn_output(
        self,
        handle: Any = None,
        ref_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if ref_tensor is not None:
            return torch.zeros_like(ref_tensor)
        return torch.empty(0)

    def recv_attn_output(
        self,
        timeout_ms: int | None = None,
        ubatch_idx: int | None = None,
    ) -> tuple[torch.Tensor, AFDConnectorMetadata]:
        return torch.empty(0), None

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        metadata: AFDConnectorMetadata,
    ) -> None:
        pass

    def update_state_from_dp_metadata(
        self, dp_metadata_list: dict, **kwargs
    ) -> None:
        self.dp_metadata_list = dp_metadata_list

    def send_dp_metadata_list(self, data, **kwargs) -> None:
        pass

    def recv_dp_metadata_list(self) -> tuple:
        return {}, False, False
