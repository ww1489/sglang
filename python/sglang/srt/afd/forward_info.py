"""AFD forward context metadata.

This module defines the metadata that is passed through the model forward
context to enable AFD communication during inference.
"""

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.afd.connector.base import AFDConnectorBase

# Module-level variable for current AFD stage index.
# Updated by forward_with_afd() during layer iteration.
_current_afd_stage_idx: int = 0

# Internal marker used by AFD warmup requests so the attention side can ask
# the FFN side to run warmup forwards for kernel precompilation.
AFD_WARMUP_CUSTOM_PARAM = "__sglang_afd_warmup__"


@dataclass
class AFDForwardInfo:
    """Metadata for AFD communication during model forward pass.

    Stored in the forward context (ForwardBatch or similar) so that
    model layers can access the connector and stage information.
    """

    afd_tokens_start_loc: list[int]
    afd_reqs_start_loc: list[int]
    afd_stage_idx: int
    afd_connector: Optional["AFDConnectorBase"]
    afd_tokens_lens: list[int]
    num_of_stages: int

    def clone(self) -> "AFDForwardInfo":
        return copy.copy(self)
