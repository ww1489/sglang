"""Configuration for AFD (Attention-FFN Disaggregation)."""

import json
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class AFDConfig:
    """Configuration for AFD distributed computation.

    Can be created from a JSON string passed via --afd-config CLI argument.
    Example: --afd-config '{"afd_role": "ffn", "afd_connector": "p2pconnector"}'
    """

    afd_role: Literal["attention", "ffn"] = "attention"
    afd_connector: str = "p2pconnector"
    afd_host: str = "127.0.0.1"
    afd_port: int = 1239
    num_afd_stages: int = 2
    enable_afd_ubatching: bool = True
    afd_ubatch_decode_token_threshold: int = 2
    afd_ubatch_prefill_token_threshold: int = 12
    num_attention_servers: int = 1
    num_ffn_servers: int = 1
    afd_server_rank: int = 0
    afd_extra_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.afd_role not in ("attention", "ffn"):
            raise ValueError(
                f"afd_role must be 'attention' or 'ffn', got '{self.afd_role}'"
            )

    @property
    def is_attention_server(self) -> bool:
        return self.afd_role == "attention"

    @property
    def is_ffn_server(self) -> bool:
        return self.afd_role == "ffn"

    @classmethod
    def from_json(cls, json_str: str) -> "AFDConfig":
        data = json.loads(json_str)
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.__dict__)
