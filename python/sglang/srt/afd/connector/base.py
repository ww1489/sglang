"""AFDConnectorBase Class for Distributed AFD FFN computation.

The class provides the four core AFD communication interfaces:
1. send_attn_output(): Send attention output to FFN servers (Attention Worker)
2. recv_ffn_output(): Receive FFN computation result (Attention Worker)
3. recv_attn_output(): Receive attention output from workers (FFN Server)
4. send_ffn_output(): Send FFN computation result back (FFN Server)
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from .metadata import AFDConnectorMetadata


class AFDConnectorBase(ABC):
    """Abstract base class for AFD connectors."""

    @abstractmethod
    def __init__(
        self,
        rank: int,
        local_rank: int,
        config,
    ):
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def init_afd_connector(self) -> None:
        raise NotImplementedError

    @property
    @abstractmethod
    def is_initialized(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        metadata: "AFDConnectorMetadata",
    ) -> Any:
        raise NotImplementedError

    @abstractmethod
    def recv_ffn_output(
        self,
        handle: Any = None,
        ref_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError

    @abstractmethod
    def recv_attn_output(
        self,
        timeout_ms: int | None = None,
        ubatch_idx: int | None = None,
    ) -> tuple[torch.Tensor, "AFDConnectorMetadata"]:
        raise NotImplementedError

    @abstractmethod
    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        metadata: "AFDConnectorMetadata",
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def update_state_from_dp_metadata(
        self, dp_metadata_list: dict, **kwargs
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def send_dp_metadata_list(self, data, **kwargs) -> None:
        raise NotImplementedError

    @abstractmethod
    def recv_dp_metadata_list(self) -> tuple:
        raise NotImplementedError
