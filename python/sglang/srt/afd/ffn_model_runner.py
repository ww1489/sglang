"""FFN Model Runner for AFD disaggregated inference.

This runner handles the FFN (MoE) computation in a separate process,
receiving hidden states from ATTN workers via P2P NCCL communication.
"""

import logging
import time
from typing import Any, Optional

import torch
import torch.nn as nn

from sglang.srt.afd.afd_config import AFDConfig
from sglang.srt.afd.connector.factory import AFDConnectorFactory

logger = logging.getLogger(__name__)


class FFNModelRunner:
    """Model runner for FFN server in AFD mode.

    Handles:
    - Receiving hidden states from ATTN workers
    - Computing MoE output per layer
    - Sending results back to ATTN workers
    - CUDA graph capture for fixed batch sizes
    """

    def __init__(self, server_args, device: torch.device):
        self.server_args = server_args
        self.afd_config = server_args.afd_config
        self.device = device
        self.model = None

        assert self.afd_config is not None and self.afd_config.is_ffn_server
        self._sync_global_afd_args()

        # CUDA graph storage
        self.use_cuda_graph = not getattr(server_args, "disable_cuda_graph", False)
        self.cuda_graph_bucket_size = int(
            self.afd_config.afd_extra_config.get("afd_cuda_graph_bucket_size", 0)
        )
        self._cuda_graphs: dict[tuple, dict] = {}
        self._graph_memory_pool = None

        # Will be set after model load / connector init
        self.connector = None
        self.num_layers = None

    def _sync_global_afd_args(self) -> None:
        from sglang.srt.afd.afd_type import AFDRole
        from sglang.srt.managers.schedule_batch import (
            GLOBAL_SERVER_ARGS_KEYS,
            global_server_args_dict,
        )

        for key in GLOBAL_SERVER_ARGS_KEYS:
            if hasattr(self.server_args, key):
                global_server_args_dict[key] = getattr(self.server_args, key)
        global_server_args_dict["afd_role"] = AFDRole.AFD_ROLE_FFN

    def _make_graph_key(self, dp_metadata_list: dict | None = None) -> tuple:
        """Extract a hashable key from dp_metadata_list for CUDA graph lookup."""
        if dp_metadata_list is None:
            dp_metadata_list = self
            bucket_size = 0
        else:
            bucket_size = getattr(self, "cuda_graph_bucket_size", 0)

        def maybe_bucket(value: int) -> int:
            if bucket_size <= 0:
                return value
            return ((value + bucket_size - 1) // bucket_size) * bucket_size

        return tuple(
            (
                stage_idx,
                tuple(
                    maybe_bucket(int(value))
                    for value in meta.num_tokens_across_dp_cpu.tolist()
                ),
            )
            for stage_idx, meta in sorted(dp_metadata_list.items())
        )

    def init_distributed(self, tp_rank: int, gpu_id: int, nccl_port: int):
        """Initialize torch distributed and model parallel groups for FFN.

        Args:
            tp_rank: Tensor parallel rank for this worker.
            gpu_id: GPU device ID for this worker.
            nccl_port: Port for NCCL rendezvous (all TP workers must use the same port).
        """
        from sglang.srt.distributed import (
            init_distributed_environment,
            initialize_model_parallel,
        )
        from sglang.srt.afd.net_utils import afd_debug_timer

        torch.cuda.set_device(gpu_id)
        self.gpu_id = gpu_id

        if self.server_args.afd_config is not None:
            from sglang.srt.afd.net_utils import configure_afd_nccl_bootstrap_env

            configure_afd_nccl_bootstrap_env(self.server_args.afd_config)

        tp_size = self.server_args.tp_size
        dist_init_method = f"tcp://127.0.0.1:{nccl_port}"

        # Match ATTN side: patch P2P access check and disable custom all-reduce
        # to avoid CUDA IPC operations that don't work across CUDA_VISIBLE_DEVICES
        if not self.server_args.enable_p2p_check:
            from sglang.srt.utils import monkey_patch_p2p_access_check

            monkey_patch_p2p_access_check()
        from sglang.srt.distributed.parallel_state import set_custom_all_reduce

        set_custom_all_reduce(not self.server_args.disable_custom_all_reduce)

        with afd_debug_timer(
            "ffn.init_distributed.process_group", logger=logger, tp_rank=tp_rank
        ):
            init_distributed_environment(
                backend="nccl",
                world_size=tp_size,
                rank=tp_rank,
                local_rank=gpu_id,
                distributed_init_method=dist_init_method,
            )
            initialize_model_parallel(
                tensor_model_parallel_size=tp_size,
                expert_model_parallel_size=self.server_args.ep_size,
            )
        self.tp_rank = tp_rank
        self.local_rank = gpu_id
        logger.info(
            "FFN distributed init done: tp_size=%d, tp_rank=%d, gpu_id=%d",
            tp_size,
            tp_rank,
            gpu_id,
        )

        # Initialize dp_attention and local_group — required before model
        # construction because Qwen3MoeAttention.__init__ calls
        # get_attention_tp_rank() which asserts dp attention is initialized.
        from sglang.srt.configs.model_config import ModelConfig
        from sglang.srt.distributed.parallel_state import initialize_local_group
        from sglang.srt.layers.dp_attention import initialize_dp_attention

        with afd_debug_timer(
            "ffn.init_distributed.model_config", logger=logger, tp_rank=tp_rank
        ):
            model_config = ModelConfig.from_server_args(self.server_args)
        self.model_config = model_config

        with afd_debug_timer(
            "ffn.init_distributed.local_groups", logger=logger, tp_rank=tp_rank
        ):
            initialize_local_group(
                self.server_args.nnodes,
                self.server_args.pp_size,
                self.server_args.tp_size,
            )
            initialize_dp_attention(
                server_args=self.server_args,
                model_config=model_config,
            )

        # Initialize expert location metadata — required for MoE weight
        # loading with EP. Without this, weight_loader bypasses the EP rank
        # filter (_weight_loader_physical) and directly calls _weight_loader_impl,
        # causing index-out-of-bounds when ep_size > 1.
        from sglang.srt.eplb.expert_location import (
            compute_initial_expert_location_metadata,
            set_global_expert_location_metadata,
        )

        with afd_debug_timer(
            "ffn.init_distributed.expert_metadata", logger=logger, tp_rank=tp_rank
        ):
            set_global_expert_location_metadata(
                compute_initial_expert_location_metadata(self.server_args, model_config)
            )

    def load_model(self):
        """Load model weights for FFN computation."""
        from sglang.srt.configs.device_config import DeviceConfig
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.afd.net_utils import afd_debug_timer
        from sglang.srt.model_loader import get_model

        load_config = LoadConfig(
            load_format=self.server_args.load_format,
            download_dir=self.server_args.download_dir,
        )
        device_config = DeviceConfig("cuda", self.gpu_id)

        with afd_debug_timer(
            "ffn.load_model.get_model", logger=logger, gpu_id=self.gpu_id
        ):
            self.model = get_model(
                model_config=self.model_config,
                load_config=load_config,
                device_config=device_config,
            )

        hf_config = self.model_config.hf_config
        self.num_layers = getattr(
            hf_config,
            "num_hidden_layers",
            getattr(getattr(hf_config, "text_config", None), "num_hidden_layers", None),
        )
        logger.info("FFN model loaded with %d layers", self.num_layers)

    def initialize_connector(self, rank: int, local_rank: int):
        """Initialize the P2P connector.

        Wraps server_args with model_config so the connector can access
        model properties (hidden_size, num_layers, dtype) via duck-typing.
        """
        from types import SimpleNamespace

        # Build a config wrapper that satisfies the connector's duck-typing:
        # config.afd_config, config.model_config.hf_config, config.model_config.dtype
        config_wrapper = SimpleNamespace(
            afd_config=self.afd_config,
            model_config=self.model_config,
            # FFN rank is paired with the same attention DP rank for symmetric A/F.
            parallel_config=SimpleNamespace(data_parallel_rank=rank),
        )
        from sglang.srt.afd.net_utils import afd_debug_timer

        with afd_debug_timer("ffn.initialize_connector", logger=logger, rank=rank):
            self.connector = AFDConnectorFactory.create_connector(
                rank, local_rank, config_wrapper
            )
            self.connector.init_afd_connector()

    def execute_model(
        self,
        scheduler_output=None,
        dp_metadata_list: dict | None = None,
        is_graph_capturing: bool = False,
    ):
        """Execute FFN computation for one forward pass."""
        try:
            if self.use_cuda_graph and dp_metadata_list is not None:
                graph_key = self._make_graph_key(dp_metadata_list)
                cuda_graph_info = self._cuda_graphs.get(graph_key)
                if cuda_graph_info is not None:
                    cuda_graph_info["graph"].replay()
                    return None
                else:
                    logger.debug(
                        "No CUDA graph found for key %s, falling back to eager",
                        graph_key,
                    )
            self._ffn_forward(dp_metadata_list, is_graph_capturing)
        except Exception as e:
            raise ValueError(f"Error computing FFN: {e}") from e
        return None

    def _ffn_forward(
        self,
        dp_metadata_list: dict | None = None,
        is_graph_capturing: bool = False,
    ):
        """Eager-mode FFN forward pass.

        Per-layer pattern (matches ATTN-side batched send/recv ordering):
          1. Post all recvs for all stages (matching ATTN's batched sends)
          2. For each stage: compute + send (sequential, FFN-side compute can
             only do one stage at a time due to weight memory contention)

        This pattern avoids deadlock with the ATTN-side dual-stream scheduler:
          - ATTN posts:  send_s0, send_s1, recv_s0, recv_s1  (all on comm_stream)
          - FFN posts:   recv_s0, recv_s1, compute_s0, send_s0,
                                          compute_s1, send_s1
          - FFN's recvs are posted before any compute, so ATTN's batched sends
            complete promptly. FFN's send_s0 satisfies ATTN's recv_s0, and so on.
        """
        num_ubatches = len(dp_metadata_list) if dp_metadata_list else 1
        assert dp_metadata_list is not None

        self.connector.update_state_from_dp_metadata(
            dp_metadata_list, is_graph_capturing=is_graph_capturing
        )

        model_obj = getattr(self.model, "model", self.model)
        start_layer = getattr(model_obj, "start_layer", 0)
        end_layer = getattr(model_obj, "end_layer", self.num_layers)

        rank_ffn_output = None
        for layer_idx in range(start_layer, end_layer):
            # 1. Post all recvs for this layer's stages first (batched)
            recv_buffers = []
            recv_metadatas = []
            for ubatch_idx in range(num_ubatches):
                hidden_states, recv_metadata = self.connector.recv_attn_output(
                    ubatch_idx=ubatch_idx
                )
                recv_buffers.append(hidden_states)
                recv_metadatas.append(recv_metadata)

            # 2. For each stage: wait for recv, compute, send
            for ubatch_idx in range(num_ubatches):
                hidden_states = recv_buffers[ubatch_idx]
                recv_metadata = recv_metadatas[ubatch_idx]
                dp_metadata = dp_metadata_list.get(
                    getattr(recv_metadata, "stage_idx", ubatch_idx), None
                )
                if (
                    recv_metadata is not None
                    and getattr(recv_metadata, "recv_handle_list", None) is not None
                ):
                    for work in recv_metadata.recv_handle_list:
                        work.wait()

                # Handle asymmetric A/F: scale token counts by ratio
                if self.connector.ratio > 1 and dp_metadata is not None:
                    self._scale_dp_metadata_for_asymmetric(dp_metadata)

                rank_ffn_output = self._execute_eager_mode(
                    hidden_states, layer_idx, dp_metadata=dp_metadata
                )
                recv_metadata.recv_handle_list = None
                self.connector.send_ffn_output(rank_ffn_output, recv_metadata)

        return rank_ffn_output

    def _scale_dp_metadata_for_asymmetric(self, dp_metadata):
        """Scale dp_metadata token counts for asymmetric A/F configurations.

        When ratio > 1 (e.g. 4A2F), each FFN rank receives tokens from
        multiple ATTN ranks. We sum the token counts from corresponding
        ATTN ranks to get the correct FFN-side token count.
        """
        from types import SimpleNamespace

        attn_num_tokens = dp_metadata.num_tokens_across_dp_cpu
        ffn_size = self.connector.ffn_size
        ratio = self.connector.ratio

        ffn_num_tokens_list = []
        for f_idx in range(ffn_size):
            start_a_idx = f_idx * ratio
            end_a_idx = start_a_idx + ratio
            ffn_num_tokens_list.append(
                attn_num_tokens[start_a_idx:end_a_idx].sum().item()
            )

        # Store scaled metadata for potential downstream use
        self._scaled_dp_metadata = SimpleNamespace(
            num_tokens_across_dp_cpu=torch.tensor(
                ffn_num_tokens_list,
                dtype=attn_num_tokens.dtype,
                device=attn_num_tokens.device,
            )
        )

    def _execute_eager_mode(
        self,
        hidden_states: torch.Tensor,
        current_layer_idx: int,
        dp_metadata=None,
    ):
        """Execute FFN computation in eager mode.

        Since ATTN side does DP all-gather before sending, ALL FFN TP ranks
        receive the same full token set from their paired ATTN rank. No TP
        all_gather is needed here. Each rank computes MoE directly on the
        received hidden_states — the MoE's internal
        tensor_model_parallel_all_reduce handles expert-parallel communication.
        """
        return self.model.compute_ffn_output(hidden_states, current_layer_idx)

    def capture_model(
        self,
        dp_metadata_list: dict | None = None,
        is_warmup: bool = False,
        is_attn_graph_capturing: bool = True,
    ) -> int:
        """Capture CUDA graphs for FFN operations.

        Warmup always runs (needed for ATTN-side sync). Actual graph capture
        only happens when use_cuda_graph is True.
        """
        from sglang.srt.afd.net_utils import afd_debug_timer

        start_time = time.perf_counter()
        start_free_gpu_memory = torch.cuda.mem_get_info()[0]

        if self._graph_memory_pool is None and self.use_cuda_graph:
            self._graph_memory_pool = torch.cuda.graph_pool_handle()

        if is_warmup:
            logger.info("FFN CUDA graph warmup...")
            with afd_debug_timer("ffn.cuda_graph.warmup_forward", logger=logger):
                self._ffn_forward(
                    dp_metadata_list=dp_metadata_list,
                    is_graph_capturing=False,
                )
        else:
            if not self.use_cuda_graph:
                # No CUDA graph, but still run forward for ATTN-side sync
                logger.info("FFN eager capture pass (CUDA graph disabled)...")
                with afd_debug_timer(
                    "ffn.cuda_graph.eager_capture_pass", logger=logger
                ):
                    self._ffn_forward(
                        dp_metadata_list=dp_metadata_list,
                        is_graph_capturing=is_attn_graph_capturing,
                    )
            else:
                logger.info("FFN CUDA graph capture...")
                graph_key = self._make_graph_key(dp_metadata_list)
                cudagraph = torch.cuda.CUDAGraph()
                with afd_debug_timer("ffn.cuda_graph.capture", logger=logger):
                    with torch.cuda.graph(cudagraph, pool=self._graph_memory_pool):
                        output = self._ffn_forward(
                            dp_metadata_list=dp_metadata_list,
                            is_graph_capturing=is_attn_graph_capturing,
                        )
                self._cuda_graphs[graph_key] = {
                    "graph": cudagraph,
                    "output": output,
                }
                logger.info("Captured CUDA graph for key %s", graph_key)

        elapsed = time.perf_counter() - start_time
        end_free = torch.cuda.mem_get_info()[0]
        cuda_graph_size = start_free_gpu_memory - end_free
        logger.info(
            "FFN CUDA graph op finished in %.0f secs, took %.2f GiB",
            elapsed,
            cuda_graph_size / (1 << 30),
        )
        return cuda_graph_size
