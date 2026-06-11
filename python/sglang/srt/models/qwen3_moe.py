# Adapted from qwen2_moe.py

# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


"""Inference-only Qwen3MoE model compatible with HuggingFace weights."""

import logging
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch import nn

from sglang.srt.afd.afd_model import AFDProxyAttention, AFDProxyMLP
from sglang.srt.afd.afd_type import AFDRole, afd_is_attn, afd_is_ffn, get_afd_role
from sglang.srt.distributed import (
    get_moe_expert_parallel_world_size,
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.eplb.expert_location import ModelConfigForExpertLocation
from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo
from sglang.srt.layers.communicator import LayerCommunicator, LayerScatterModes
from sglang.srt.layers.dp_attention import get_attention_tp_rank, get_attention_tp_size
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.layers.moe.ep_moe.layer import get_moe_impl_class
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.utils import get_layer_id
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.managers.schedule_batch import global_server_args_dict
from sglang.srt.model_executor.cuda_graph_runner import get_is_capture_mode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.qwen2_moe import Qwen2MoeMLP as Qwen3MoeMLP
from sglang.srt.models.qwen2_moe import Qwen2MoeModel
from sglang.srt.utils import (
    add_prefix,
    is_cuda,
    is_flashinfer_available,
    is_non_idle_and_non_empty,
)

Qwen3MoeConfig = None

_is_flashinfer_available = is_flashinfer_available()

logger = logging.getLogger(__name__)
_is_cuda = is_cuda()


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_id: int,
        config: Qwen3MoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.layer_id = layer_id
        if self.tp_size > config.num_experts:
            raise ValueError(
                f"Tensor parallel size {self.tp_size} is greater than "
                f"the number of experts {config.num_experts}."
            )

        self.topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=False,
        )

        self.experts = get_moe_impl_class(quant_config)(
            num_experts=config.num_experts
            + global_server_args_dict["ep_num_redundant_experts"],
            top_k=config.num_experts_per_tok,
            layer_id=layer_id,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=add_prefix("experts", prefix),
        )

        self.gate = ReplicatedLinear(
            config.hidden_size,
            config.num_experts,
            bias=False,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )

        if get_moe_a2a_backend().is_deepep():
            # TODO: we will support tp < ep in the future
            self.ep_size = get_moe_expert_parallel_world_size()
            self.num_experts = (
                config.num_experts + global_server_args_dict["ep_num_redundant_experts"]
            )
        self.top_k = config.num_experts_per_tok

    def forward(
        self,
        hidden_states: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        should_allreduce_fusion: bool = False,
        use_reduce_scatter: bool = False,
    ) -> torch.Tensor:

        if not get_moe_a2a_backend().is_deepep():
            return self.forward_normal(
                hidden_states, should_allreduce_fusion, use_reduce_scatter
            )
        else:
            return self.forward_deepep(hidden_states, forward_batch)

    def get_moe_weights(self):
        return [
            x.data
            for name, x in self.experts.named_parameters()
            if name not in ["correction_bias"]
        ]

    def forward_normal(
        self,
        hidden_states: torch.Tensor,
        should_allreduce_fusion: bool = False,
        use_reduce_scatter: bool = False,
    ) -> torch.Tensor:
        num_tokens, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)

        # router_logits: (num_tokens, n_experts)
        router_logits, _ = self.gate(hidden_states)
        topk_output = self.topk(hidden_states, router_logits)
        final_hidden_states = self.experts(hidden_states, topk_output)
        if (
            self.tp_size > 1
            and not should_allreduce_fusion
            and not use_reduce_scatter
            and not should_use_flashinfer_cutlass_moe_fp4_allgather()
        ):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        return final_hidden_states.view(num_tokens, hidden_dim)

    def forward_deepep(
        self, hidden_states: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        if hidden_states.shape[0] > 0:
            # router_logits: (num_tokens, n_experts)
            router_logits, _ = self.gate(hidden_states)
            topk_weights, topk_idx, _ = self.topk(
                hidden_states,
                router_logits,
                num_token_non_padded=forward_batch.num_token_non_padded,
                expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                    layer_id=self.layer_id,
                ),
            )
        else:
            topk_idx = torch.full(
                (0, self.top_k), -1, dtype=torch.int, device=hidden_states.device
            )
            topk_weights = torch.empty(
                (0, self.top_k), dtype=torch.float32, device=hidden_states.device
            )
        final_hidden_states = self.experts(
            hidden_states=hidden_states,
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            forward_batch=forward_batch,
        )
        return final_hidden_states

    def op_gate(self, state):
        if is_non_idle_and_non_empty(
            state.forward_batch.forward_mode, state.hidden_states_mlp_input
        ):
            # router_logits: (num_tokens, n_experts)
            state.router_logits, _ = self.gate(state.hidden_states_mlp_input)
        else:
            state.router_logits = None

    def op_select_experts(self, state):
        router_logits = state.pop("router_logits")
        hidden_states = state.hidden_states_mlp_input
        if router_logits is not None:
            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                state.topk_weights_local, state.topk_idx_local, _ = self.topk(
                    hidden_states=hidden_states,
                    router_logits=router_logits,
                    num_token_non_padded=state.forward_batch.num_token_non_padded,
                    expert_location_dispatch_info=ExpertLocationDispatchInfo.init_new(
                        layer_id=self.layer_id,
                    ),
                )
        else:
            state.topk_idx_local = torch.full(
                (0, self.top_k), -1, dtype=torch.int, device=hidden_states.device
            )
            state.topk_weights_local = torch.empty(
                (0, self.top_k), dtype=torch.float32, device=hidden_states.device
            )

    def op_dispatch_a(self, state):
        if self.ep_size > 1:
            self.experts.deepep_dispatcher.dispatch_a(
                hidden_states=state.pop("hidden_states_mlp_input"),
                topk_idx=state.pop("topk_idx_local"),
                topk_weights=state.pop("topk_weights_local"),
                forward_batch=state.forward_batch,
                tbo_subbatch_index=state.get("tbo_subbatch_index"),
            )

    def op_dispatch_b(self, state):
        if self.ep_size > 1:
            with get_global_expert_distribution_recorder().with_current_layer(
                self.layer_id
            ):
                state.dispatch_output = self.experts.deepep_dispatcher.dispatch_b(
                    tbo_subbatch_index=state.get("tbo_subbatch_index"),
                )

    def op_experts(self, state):
        state.hidden_states_experts_output = self.experts.moe_impl(
            dispatch_output=state.dispatch_output,
        )

    def op_combine_a(self, state):
        if self.ep_size > 1:
            self.experts.deepep_dispatcher.combine_a(
                hidden_states=state.pop("hidden_states_experts_output"),
                topk_idx=state.dispatch_output.topk_idx,
                topk_weights=state.dispatch_output.topk_weights,
                forward_batch=state.forward_batch,
                tbo_subbatch_index=state.get("tbo_subbatch_index"),
            )
            state.pop("dispatch_output")

    def op_combine_b(self, state):
        if self.ep_size > 1:
            state.hidden_states_after_combine = (
                self.experts.deepep_dispatcher.combine_b(
                    tbo_subbatch_index=state.get("tbo_subbatch_index"),
                )
            )

    def op_output(self, state):
        state.hidden_states_mlp_output = state.pop("hidden_states_after_combine")


class Qwen3MoeAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        layer_id: int = 0,
        rope_theta: float = 10000,
        rope_scaling: Optional[Dict[str, Any]] = None,
        max_position_embeddings: int = 8192,
        head_dim: Optional[int] = None,
        rms_norm_eps: float = 1e-06,
        attention_bias: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        dual_chunk_attention_config: Optional[dict[str, Any]] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size

        attn_tp_rank = get_attention_tp_rank()
        attn_tp_size = get_attention_tp_size()

        self.total_num_heads = num_heads
        assert self.total_num_heads % attn_tp_size == 0
        self.num_heads = self.total_num_heads // attn_tp_size
        self.total_num_kv_heads = num_kv_heads
        if self.total_num_kv_heads >= attn_tp_size:
            # Number of KV heads is greater than TP size, so we partition
            # the KV heads across multiple tensor parallel GPUs.
            assert self.total_num_kv_heads % attn_tp_size == 0
        else:
            # Number of KV heads is less than TP size, so we replicate
            # the KV heads across multiple tensor parallel GPUs.
            assert attn_tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // attn_tp_size)
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.tp_rank = get_tensor_model_parallel_rank()

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=attention_bias,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            prefix=add_prefix("qkv_proj", prefix),
        )

        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=attention_bias,
            quant_config=quant_config,
            tp_rank=attn_tp_rank,
            tp_size=attn_tp_size,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
        )

        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position_embeddings,
            base=rope_theta,
            rope_scaling=rope_scaling,
            dual_chunk_attention_config=dual_chunk_attention_config,
        )
        self.attn = RadixAttention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            layer_id=layer_id,
            prefix=add_prefix("attn", prefix),
        )

        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.alt_stream = alt_stream

    def _apply_qk_norm(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # overlap qk norm
        if self.alt_stream is not None and get_is_capture_mode():
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            q_by_head = q.reshape(-1, self.head_dim)
            q_by_head = self.q_norm(q_by_head)
            with torch.cuda.stream(self.alt_stream):
                k_by_head = k.reshape(-1, self.head_dim)
                k_by_head = self.k_norm(k_by_head)
            current_stream.wait_stream(self.alt_stream)
        else:
            q_by_head = q.reshape(-1, self.head_dim)
            q_by_head = self.q_norm(q_by_head)
            k_by_head = k.reshape(-1, self.head_dim)
            k_by_head = self.k_norm(k_by_head)
        q = q_by_head.view(q.shape)
        k = k_by_head.view(k.shape)
        return q, k

    def op_prepare(self, state):
        state.attn_intermediate_state = self.forward_prepare(
            positions=state.positions,
            hidden_states=state.pop("hidden_states_after_comm_pre_attn"),
            forward_batch=state.forward_batch,
        )

    def op_core(self, state):
        state.hidden_states_after_attn = self.forward_core(
            state.pop("attn_intermediate_state")
        )

    def forward_prepare(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ):
        if hidden_states.shape[0] == 0:
            return hidden_states, forward_batch, None
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q, k = self._apply_qk_norm(q, k)
        q, k = self.rotary_emb(positions, q, k)
        inner_state = q, k, v, forward_batch
        return None, forward_batch, inner_state

    def forward_core(self, intermediate_state):
        hidden_states, forward_batch, inner_state = intermediate_state
        if inner_state is None:
            return hidden_states
        attn_output = self.attn(*inner_state)
        output, _ = self.o_proj(attn_output)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        s = self.forward_prepare(
            positions=positions,
            hidden_states=hidden_states,
            forward_batch=forward_batch,
        )
        return self.forward_core(s)


class Qwen3MoeDecoderLayer(nn.Module):
    def __init__(
        self,
        config: Qwen3MoeConfig,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        rope_theta = getattr(config, "rope_theta", 10000)
        rope_scaling = getattr(config, "rope_scaling", None)
        max_position_embeddings = getattr(config, "max_position_embeddings", 8192)
        head_dim = getattr(
            config, "head_dim", config.hidden_size // config.num_attention_heads
        )
        rms_norm_eps = config.rms_norm_eps
        attention_bias = config.attention_bias
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )

        if afd_is_ffn():
            self.self_attn = AFDProxyAttention()
        else:
            self.self_attn = Qwen3MoeAttention(
                hidden_size=self.hidden_size,
                num_heads=config.num_attention_heads,
                num_kv_heads=config.num_key_value_heads,
                layer_id=layer_id,
                rope_theta=rope_theta,
                rope_scaling=rope_scaling,
                max_position_embeddings=max_position_embeddings,
                head_dim=head_dim,
                rms_norm_eps=rms_norm_eps,
                attention_bias=attention_bias,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
                dual_chunk_attention_config=dual_chunk_attention_config,
                alt_stream=alt_stream,
            )

        self.layer_id = layer_id

        self.attn_tp_size = get_attention_tp_size()
        self.attn_tp_rank = get_attention_tp_rank()

        # Qwen3MoE all layers are sparse and have no nextn now
        self.is_layer_sparse = True
        is_previous_layer_sparse = True

        self.layer_scatter_modes = LayerScatterModes.init_new(
            layer_id=layer_id,
            num_layers=config.num_hidden_layers,
            is_layer_sparse=self.is_layer_sparse,
            is_previous_layer_sparse=is_previous_layer_sparse,
        )

        if afd_is_attn():
            self.mlp = AFDProxyMLP()
        elif self.is_layer_sparse:
            self.mlp = Qwen3MoeSparseMoeBlock(
                layer_id=self.layer_id,
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        else:
            self.mlp = Qwen3MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        self.layer_communicator = LayerCommunicator(
            layer_scatter_modes=self.layer_scatter_modes,
            input_layernorm=self.input_layernorm,
            post_attention_layernorm=self.post_attention_layernorm,
            allow_reduce_scatter=True,
            is_last_layer=(self.layer_id == self.config.num_hidden_layers - 1),
        )

        role = get_afd_role()
        self.afd_role = "attention" if role == AFDRole.AFD_ROLE_ATTN else None

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        hidden_states, residual = self.layer_communicator.prepare_attn(
            hidden_states, residual, forward_batch
        )

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self.layer_communicator.prepare_mlp(
            hidden_states, residual, forward_batch
        )

        # AFD attention-side: skip MLP, return post-layernorm hidden_states
        if self.afd_role == "attention":
            return hidden_states, residual

        should_allreduce_fusion = (
            self.layer_communicator.should_fuse_mlp_allreduce_with_next_layer(
                forward_batch
            )
        )

        # For DP with padding, reduce scatter can be used instead of all-reduce.
        use_reduce_scatter = self.layer_communicator.should_use_reduce_scatter(
            forward_batch
        )

        hidden_states = self.mlp(
            hidden_states, forward_batch, should_allreduce_fusion, use_reduce_scatter
        )

        if should_allreduce_fusion:
            hidden_states._sglang_needs_allreduce_fusion = True
        else:
            hidden_states, residual = self.layer_communicator.postprocess_layer(
                hidden_states, residual, forward_batch
            )

        return hidden_states, residual

    def forward_attn_only(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Attention + post_attention_layernorm only (no MLP).

        Used by AFD ATTN side: run attention and layernorm, then send
        the post-layernorm hidden_states to FFN for MoE computation.
        Returns (hidden_states_for_mlp, residual).
        """
        hidden_states, residual = self.layer_communicator.prepare_attn(
            hidden_states, residual, forward_batch
        )

        if hidden_states.shape[0] != 0:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )

        hidden_states, residual = self.layer_communicator.prepare_mlp(
            hidden_states, residual, forward_batch
        )

        return hidden_states, residual

    def op_comm_prepare_attn(
        self,
        state,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        residual: Optional[torch.Tensor],
        tbo_subbatch_index: Optional[int] = None,
    ):
        state.hidden_states_after_comm_pre_attn, state.residual_after_input_ln = (
            self.layer_communicator.prepare_attn(hidden_states, residual, forward_batch)
        )
        state.update(
            dict(
                forward_batch=forward_batch,
                positions=positions,
                tbo_subbatch_index=tbo_subbatch_index,
            )
        )

    def op_comm_prepare_mlp(self, state):
        state.hidden_states_mlp_input, state.residual_after_comm_pre_mlp = (
            self.layer_communicator.prepare_mlp(
                state.pop("hidden_states_after_attn"),
                state.pop("residual_after_input_ln"),
                state.forward_batch,
            )
        )

    def op_mlp(self, state):
        hidden_states = state.pop("hidden_states_mlp_input")
        state.hidden_states_mlp_output = self.mlp(hidden_states, state.forward_batch)

    def op_comm_postprocess_layer(self, state):
        hidden_states, residual = self.layer_communicator.postprocess_layer(
            state.pop("hidden_states_mlp_output"),
            state.pop("residual_after_comm_pre_mlp"),
            state.forward_batch,
        )

        output = dict(
            positions=state.positions,
            hidden_states=hidden_states,
            residual=residual,
            forward_batch=state.forward_batch,
            tbo_subbatch_index=state.tbo_subbatch_index,
        )

        state.clear(
            expect_keys={
                "positions",
                "forward_batch",
                "tbo_subbatch_index",
            }
        )
        return output

    def compute_ffn_output(
        self, hidden_states: torch.Tensor, forward_batch=None
    ) -> torch.Tensor:
        """Execute only the FFN (MoE) part of this layer.
        Called by FFN server for per-layer computation.
        The hidden_states have already been through post_attention_layernorm on the ATTN side.
        """
        if forward_batch is None:
            # FFN server has no ForwardBatch. Build a lightweight substitute
            # with the attributes DeepEP MoE needs:
            #   is_extend_in_batch (bool) -> False (FFN only does decode)
            #   num_token_non_padded (Optional[Tensor]) -> None
            from types import SimpleNamespace

            forward_batch = SimpleNamespace(
                is_extend_in_batch=False, num_token_non_padded=None
            )
        hidden_states = self.mlp(hidden_states, forward_batch=forward_batch)
        return hidden_states


class Qwen3MoeModel(Qwen2MoeModel):
    def __init__(
        self,
        config: Qwen3MoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        alt_stream = torch.cuda.Stream() if _is_cuda else None
        super().__init__(
            config=config,
            quant_config=quant_config,
            prefix=prefix,
            decoder_layer_type=Qwen3MoeDecoderLayer,
            alt_stream=alt_stream,
        )

    def forward_with_afd(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        positions: torch.Tensor,
        forward_batch,
        afd_forward_info,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass with AFD: ATTN side runs attention+layernorm per layer,
        sends post-layernorm hidden_states to FFN, receives MoE output back.

        For multi-stage (num_of_stages > 1), this method dispatches to a
        dual-stream interleaved scheduler that achieves true GPU-level
        compute/comm overlap (no CPU ping-pong). For single-stage (the
        recursive call from a parent dispatch is no longer used), it falls
        back to the single-stage loop.
        """
        from sglang.srt.afd.connector.metadata import AFDConnectorMetadata
        from sglang.srt.afd.ubatch_wrapper import (
            get_afd_comm_stream,
            make_afd_stage_inputs,
            restore_afd_attn_backend_metadata,
        )
        import sglang.srt.afd.forward_info as afd_fi

        connector = afd_forward_info.afd_connector
        layers = self.layers[self.start_layer : self.end_layer]
        stage_lens = list(afd_forward_info.afd_tokens_lens or [hidden_states.shape[0]])
        stage_starts = list(afd_forward_info.afd_tokens_start_loc or [0])
        num_stages = int(
            getattr(afd_forward_info, "num_of_stages", len(stage_lens)) or 1
        )
        if len(stage_lens) != num_stages or len(stage_starts) != num_stages:
            raise ValueError(
                "AFD stage metadata mismatch: "
                f"num_stages={num_stages}, starts={stage_starts}, lens={stage_lens}"
            )
        stage_idx = int(getattr(afd_forward_info, "afd_stage_idx", 0) or 0)
        if stage_idx < 0 or stage_idx >= num_stages:
            raise ValueError(
                "AFD stage index out of range: "
                f"stage_idx={stage_idx}, num_stages={num_stages}"
            )

        # ----------------- Multi-stage dual-stream path -----------------
        # When num_stages > 1, run a single-threaded scheduler that queues
        # work onto two CUDA streams and synchronizes via cudaEvent. The
        # GPU executes both streams in parallel.
        if (
            num_stages > 1
            and stage_idx == 0
            and hidden_states.shape[0] == sum(stage_lens)
            and hidden_states.is_cuda
        ):
            logger.info(
                "[AFD] dual-stream dispatch: layers=%d, stages=%d, stage_lens=%s",
                len(layers),
                num_stages,
                stage_lens,
            )
            stage_inputs = make_afd_stage_inputs(
                hidden_states=hidden_states,
                residual=residual,
                positions=positions,
                forward_batch=forward_batch,
                afd_forward_info=afd_forward_info,
            )
            return self._forward_with_afd_dual_stream(
                stage_inputs=stage_inputs,
                layers=layers,
                connector=connector,
                num_stages=num_stages,
                stage_lens=stage_lens,
                comm_stream=get_afd_comm_stream(hidden_states.device),
                compute_stream=torch.cuda.current_stream(hidden_states.device),
            )

        # ----------------- Single-stage path -----------------
        logger.info(
            "[AFD] forward_with_afd: num_tokens=%d, num_layers=%d, "
            "start_layer=%d, end_layer=%d, num_stages=%d, stage_lens=%s",
            hidden_states.shape[0],
            len(layers),
            self.start_layer,
            self.end_layer,
            num_stages,
            stage_lens,
        )

        prev_layer = None
        for layer_idx, layer in enumerate(layers):
            if layer_idx > 0:
                afd_fi._current_afd_stage_idx = stage_idx
                ffn_output = connector.recv_ffn_output(ref_tensor=hidden_states)
                hidden_states, residual = (
                    prev_layer.layer_communicator.postprocess_layer(
                        ffn_output, residual, forward_batch
                    )
                )

            restore_afd_attn_backend_metadata(forward_batch)
            hidden_states, residual = layer(
                positions, hidden_states, forward_batch, residual
            )

            abs_layer_idx = self.start_layer + layer_idx
            afd_fi._current_afd_stage_idx = stage_idx
            metadata = AFDConnectorMetadata.create_attention_metadata(
                layer_idx=abs_layer_idx,
                stage_idx=stage_idx,
                seq_len=hidden_states.shape[0],
                dtype=hidden_states.dtype,
                device=hidden_states.device,
                num_of_stages=num_stages,
                afd_tokens_lens=stage_lens,
            )
            connector.send_attn_output(hidden_states, metadata)
            prev_layer = layer

        afd_fi._current_afd_stage_idx = stage_idx
        ffn_output = connector.recv_ffn_output(ref_tensor=hidden_states)
        hidden_states, residual = layers[-1].layer_communicator.postprocess_layer(
            ffn_output, residual, forward_batch
        )
        return hidden_states, residual

    def _forward_with_afd_dual_stream(
        self,
        stage_inputs,
        layers,
        connector,
        num_stages,
        stage_lens,
        comm_stream,
        compute_stream,
    ):
        """Dual-stream interleaved scheduler with batched send/recv.

        Single CPU thread queues GPU work onto two CUDA streams:
          - compute_stream: layer attention/layernorm + postprocess
          - comm_stream:    NCCL send/recv

        Per-layer comm_stream pattern:
          [send_s0, send_s1, ..., send_sN, recv_s0, recv_s1, ..., recv_sN]

        This "all sends first, all recvs after" pattern lets the GPU pipeline
        ATTN sends concurrently while FFN is computing, then receives results
        as they come back. This produces the best compute/comm overlap in nsys.

        IMPORTANT: This pattern requires the FFN side to post recvs for ALL
        stages of a layer BEFORE starting compute. Otherwise the per-stage
        sequential FFN processing would deadlock with the batched ATTN sends:
          - ATTN posts send_s0, send_s1, then waits for recv_s0
          - FFN posts recv_s0 → matches ATTN send_s0, FFN starts compute_s0
          - FFN's send_s0 needs ATTN's recv_s0, but ATTN recv_s0 is queued
            AFTER send_s1 on the same comm_stream
          - ATTN's send_s1 needs FFN's recv_s1, which FFN won't post until
            after send_s0 → DEADLOCK
        With FFN batching all recvs first, this deadlock is broken.

        Cross-stream data dependencies via cudaEvent:
          - send waits for that stage's attention done (attn_done[s])
          - postprocess waits for that stage's recv done (recv_done[s])

        CPU lookahead bound via GPU-side wait_event: cap in-flight layers on
        GPU at CPU_LOOKAHEAD_LAYERS without blocking CPU.
        """
        from sglang.srt.afd.connector.metadata import AFDConnectorMetadata
        from sglang.srt.afd.ubatch_wrapper import restore_afd_attn_backend_metadata
        import sglang.srt.afd.forward_info as afd_fi

        device = stage_inputs[0].hidden_states.device
        # Per-stage running state
        hidden = [si.hidden_states for si in stage_inputs]
        residual = [si.residual for si in stage_inputs]
        positions = [si.positions for si in stage_inputs]
        fbs = [si.forward_batch for si in stage_inputs]

        # cudaEvents for cross-stream sync
        attn_done = [torch.cuda.Event() for _ in range(num_stages)]
        recv_done = [torch.cuda.Event() for _ in range(num_stages)]

        # CPU lookahead bound: cap in-flight layers on GPU. Bound CPU via
        # GPU-side event wait (not CPU synchronize) to keep CPU/GPU concurrent.
        # For cross-machine NCCL this prevents the CPU from racing too far
        # ahead of the network and overflowing NCCL internal buffers.
        CPU_LOOKAHEAD_LAYERS = 4
        comm_done_history = [None] * len(layers)

        # ATTN-side per-stage send buffer holders (recv'd FFN output goes back here)
        ffn_output = [None] * num_stages

        for layer_idx, layer in enumerate(layers):
            abs_layer_idx = self.start_layer + layer_idx

            # ---- compute_stream: postprocess (depends on recv) + attention ----
            with torch.cuda.stream(compute_stream):
                for s in range(num_stages):
                    if layer_idx > 0:
                        # Wait for this stage's recv from previous layer
                        compute_stream.wait_event(recv_done[s])
                        # Postprocess uses prev layer's communicator
                        prev_layer = layers[layer_idx - 1]
                        hidden[s], residual[s] = (
                            prev_layer.layer_communicator.postprocess_layer(
                                ffn_output[s], residual[s], fbs[s]
                            )
                        )

                    # Restore per-stage attn backend metadata before running attn
                    restore_afd_attn_backend_metadata(fbs[s])
                    afd_fi._current_afd_stage_idx = s
                    hidden[s], residual[s] = layer(
                        positions[s], hidden[s], fbs[s], residual[s]
                    )
                    # Record attention done so send can wait for it
                    attn_done[s].record(compute_stream)

            # ---- comm_stream: all sends, then all recvs (max overlap) ----
            # Requires FFN to post all recvs of a layer before computing.
            with torch.cuda.stream(comm_stream):
                # GPU-side CPU lookahead bound: comm_stream waits for layer
                # (L - K) comm to complete before starting layer L's comm.
                # CPU is NOT blocked, but GPU caps in-flight layers at K.
                if layer_idx >= CPU_LOOKAHEAD_LAYERS:
                    old_event = comm_done_history[layer_idx - CPU_LOOKAHEAD_LAYERS]
                    if old_event is not None:
                        comm_stream.wait_event(old_event)

                # All sends (each waits for its stage's attention)
                for s in range(num_stages):
                    comm_stream.wait_event(attn_done[s])
                    afd_fi._current_afd_stage_idx = s
                    metadata = AFDConnectorMetadata.create_attention_metadata(
                        layer_idx=abs_layer_idx,
                        stage_idx=s,
                        seq_len=hidden[s].shape[0],
                        dtype=hidden[s].dtype,
                        device=device,
                        num_of_stages=num_stages,
                        afd_tokens_lens=stage_lens,
                    )
                    connector.send_attn_output(hidden[s], metadata)

                # All recvs (reusing hidden[s] as buffer is safe: send→recv
                # are serial on comm_stream; postprocess waits for recv_done).
                for s in range(num_stages):
                    afd_fi._current_afd_stage_idx = s
                    ffn_output[s] = connector.recv_ffn_output(ref_tensor=hidden[s])
                    recv_done[s].record(comm_stream)

                # Record per-layer comm done for CPU lookahead bound
                layer_done_event = torch.cuda.Event()
                layer_done_event.record(comm_stream)
                comm_done_history[layer_idx] = layer_done_event

            if layer_idx <= 2:
                logger.info(
                    "[AFD-DUAL] layer=%d queued: stages=%d (batched send/recv)",
                    abs_layer_idx, num_stages,
                )

        # ---- Final layer: postprocess after last recv, on compute_stream ----
        last_layer = layers[-1]
        with torch.cuda.stream(compute_stream):
            for s in range(num_stages):
                compute_stream.wait_event(recv_done[s])
                hidden[s], residual[s] = (
                    last_layer.layer_communicator.postprocess_layer(
                        ffn_output[s], residual[s], fbs[s]
                    )
                )

        # Concat per-stage outputs back to a single tensor
        merged_hidden = torch.cat(hidden, dim=0)
        merged_residual = (
            torch.cat([r for r in residual if r is not None], dim=0)
            if any(r is not None for r in residual)
            else None
        )
        return merged_hidden, merged_residual

    def compute_ffn_output(
        self, hidden_states: torch.Tensor, layer_idx: int, forward_batch=None
    ) -> torch.Tensor:
        """Compute FFN output for a single layer. Called by FFN server."""
        return self.layers[layer_idx].compute_ffn_output(hidden_states, forward_batch)


class Qwen3MoeForCausalLM(nn.Module):
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: Qwen3MoeConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.pp_group = get_pp_group()
        self.config = config
        self.quant_config = quant_config
        self.model = Qwen3MoeModel(
            config, quant_config, prefix=add_prefix("model", prefix)
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=add_prefix("lm_head", prefix),
            use_attn_tp_group=global_server_args_dict["enable_dp_lm_head"],
        )
        self.logits_processor = LogitsProcessor(config)
        self.capture_aux_hidden_states = False

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed_tokens

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: torch.Tensor = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> torch.Tensor:
        hidden_states = self.model(
            input_ids,
            positions,
            forward_batch,
            input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
        )

        aux_hidden_states = None
        if self.capture_aux_hidden_states:
            hidden_states, aux_hidden_states = hidden_states

        if afd_is_ffn():
            return hidden_states

        if self.pp_group.is_last_rank:
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, forward_batch, aux_hidden_states
            )
        else:
            return hidden_states

    @torch.no_grad()
    def forward_split_prefill(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        split_interval: Tuple[int, int],  # [start, end) 0-based
        input_embeds: torch.Tensor = None,
    ):
        start, end = split_interval
        # embed
        if start == 0:
            if input_embeds is None:
                forward_batch.hidden_states = self.model.embed_tokens(input_ids)
            else:
                forward_batch.hidden_states = input_embeds

        # decoder layer
        for i in range(start, end):
            with get_global_expert_distribution_recorder().with_current_layer(i):
                layer = self.model.layers[i]
                forward_batch.hidden_states, forward_batch.residual = layer(
                    positions,
                    forward_batch.hidden_states,
                    forward_batch,
                    forward_batch.residual,
                )

        if end == self.model.config.num_hidden_layers:
            # norm
            hidden_states, _ = self.model.norm(
                forward_batch.hidden_states, forward_batch.residual
            )
            forward_batch.hidden_states = hidden_states
            # logits process
            result = self.logits_processor(
                input_ids, forward_batch.hidden_states, self.lm_head, forward_batch
            )
        else:
            result = None

        return result

    @property
    def start_layer(self):
        return self.model.start_layer

    @property
    def end_layer(self):
        return self.model.end_layer

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_eagle3_layers_to_capture(self, layer_ids: Optional[List[int]] = None):
        if not self.pp_group.is_last_rank:
            return

        self.capture_aux_hidden_states = True
        if layer_ids is None:
            num_layers = self.config.num_hidden_layers
            self.model.layers_to_capture = [
                2,
                num_layers // 2,
                num_layers - 3,
            ]  # Specific layers for EAGLE3 support
        else:
            self.model.layers_to_capture = [val + 1 for val in layer_ids]

    def compute_ffn_output(
        self, hidden_states: torch.Tensor, layer_idx: int, forward_batch=None
    ) -> torch.Tensor:
        """Compute FFN output for a single layer. Top-level entry for FFN server."""
        return self.model.compute_ffn_output(hidden_states, layer_idx, forward_batch)

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):

        if afd_is_ffn():
            stacked_params_mapping = []
        else:
            stacked_params_mapping = [
                # (param_name, shard_name, shard_id)
                ("qkv_proj", "q_proj", "q"),
                ("qkv_proj", "k_proj", "k"),
                ("qkv_proj", "v_proj", "v"),
                ("gate_up_proj", "gate_proj", 0),
                ("gate_up_proj", "up_proj", 1),
            ]

        if afd_is_attn():
            expert_params_mapping = []
        else:
            expert_params_mapping = FusedMoE.make_expert_params_mapping(
                ckpt_gate_proj_name="gate_proj",
                ckpt_down_proj_name="down_proj",
                ckpt_up_proj_name="up_proj",
                num_experts=self.config.num_experts,
            )

        # Cache params_dict to avoid repeated expensive traversal of model parameters
        if not hasattr(self, "_cached_params_dict"):
            self._cached_params_dict = dict(self.named_parameters())
        params_dict = self._cached_params_dict
        for name, loaded_weight in weights:
            layer_id = get_layer_id(name)
            if (
                layer_id is not None
                and hasattr(self.model, "start_layer")
                and (
                    layer_id < self.model.start_layer
                    or layer_id >= self.model.end_layer
                )
            ):
                continue

            if "rotary_emb.inv_freq" in name:
                continue
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since we handle the experts below in expert_params_mapping,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below in expert_params_mapping
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if "mlp.experts" in name:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if name not in params_dict:
                    continue

                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Track if this is an expert weight to enable early skipping
                is_expert_weight = False

                for mapping in expert_params_mapping:
                    param_name, weight_name, expert_id, shard_id = mapping
                    if weight_name not in name:
                        continue

                    # Mark as expert weight regardless of whether we can process it
                    is_expert_weight = True

                    name = name.replace(weight_name, param_name)
                    if name not in params_dict:
                        # Expert weight not on this rank, will be skipped below
                        continue

                    param = params_dict[name]
                    weight_loader = param.weight_loader
                    weight_loader(
                        param,
                        loaded_weight,
                        name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
                    break
                else:
                    if is_expert_weight:
                        # This is an expert weight but not mapped to this rank, skip all remaining processing
                        continue

                    # Skip loading extra bias for GPTQ models.
                    if name.endswith(".bias") and name not in params_dict:
                        continue
                    if name not in params_dict:
                        continue

                    if name in params_dict.keys():
                        param = params_dict[name]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, loaded_weight)
                    else:
                        logger.warning(f"Parameter {name} not found in params_dict")

        # TODO mimic deepseek
        # Lazy initialization of expert weights cache to avoid slowing down load_weights
        if not hasattr(self, "routed_experts_weights_of_layer"):
            self.routed_experts_weights_of_layer = {
                layer_id: self.model.layers[layer_id].mlp.get_moe_weights()
                for layer_id in range(self.start_layer, self.end_layer)
                if isinstance(self.model.layers[layer_id].mlp, Qwen3MoeSparseMoeBlock)
            }

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )


EntryClass = Qwen3MoeForCausalLM
