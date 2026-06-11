"""P2P AFD Connector using NCCL for direct GPU-to-GPU communication.

Ported from vLLM's P2PAFDConnector, adapted for SGLang's distributed primitives.
"""

import logging
import os
import pickle
import re
import socket
import time
from collections import namedtuple
from datetime import timedelta

import torch
import torch.distributed as dist
from torch.distributed.distributed_c10d import (
    Backend,
    PrefixStore,
    _new_process_group_helper,
    _world,
    rendezvous,
)

from sglang.srt.afd.net_utils import (
    afd_debug_timer,
    afd_p2p_nccl_context,
    configure_afd_nccl_env,
    is_host_local,
    user_requested_afd_socket_transport,
)
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.utils import StatelessProcessGroup
from sglang.srt.utils import direct_register_custom_op

from .base import AFDConnectorBase
from .metadata import AFDConnectorMetadata

logger = logging.getLogger(__name__)

# Simple named tuple for tensor shape/dtype/device tracking
TensorMetadata = namedtuple("TensorMetadata", ["device", "dtype", "size"])

# -------------------------------------------------------------------------
# Custom Ops Registration for P2P Communication
# -------------------------------------------------------------------------

# Global registry to map integer IDs to PyNcclCommunicator objects
# because we cannot pass complex Python objects to custom ops.
_AFD_COMMUNICATORS: dict[int, PyNcclCommunicator] = {}
_AFD_COMM_ID_COUNTER = 0


def _register_comm(comm: PyNcclCommunicator) -> int:
    global _AFD_COMM_ID_COUNTER
    comm_id = _AFD_COMM_ID_COUNTER
    _AFD_COMMUNICATORS[comm_id] = comm
    _AFD_COMM_ID_COUNTER += 1
    return comm_id


def _unregister_comm(comm_id: int) -> None:
    _AFD_COMMUNICATORS.pop(comm_id, None)


# --- Send Op ---


def afd_p2p_send_impl(tensor: torch.Tensor, dst: int, comm_id: int) -> None:
    comm = _AFD_COMMUNICATORS.get(comm_id)
    if comm is None:
        raise RuntimeError(f"Communicator with ID {comm_id} not found/registered.")
    comm.send(tensor, dst, stream=torch.cuda.current_stream(tensor.device))


def afd_p2p_send_fake(tensor: torch.Tensor, dst: int, comm_id: int) -> None:
    return None


direct_register_custom_op(
    op_name="afd_p2p_send",
    op_func=afd_p2p_send_impl,
    mutates_args=["tensor"],
    fake_impl=afd_p2p_send_fake,
)

# --- Recv Op ---


def afd_p2p_recv_impl(out: torch.Tensor, src: int, comm_id: int) -> None:
    comm = _AFD_COMMUNICATORS.get(comm_id)
    if comm is None:
        raise RuntimeError(f"Communicator with ID {comm_id} not found/registered.")
    comm.recv(out, src, stream=torch.cuda.current_stream(out.device))


def afd_p2p_recv_fake(out: torch.Tensor, src: int, comm_id: int) -> None:
    return None


direct_register_custom_op(
    op_name="afd_p2p_recv",
    op_func=afd_p2p_recv_impl,
    mutates_args=["out"],
    fake_impl=afd_p2p_recv_fake,
)


def init_afd_process_group(
    backend: str,
    init_method: str,
    world_size: int,
    rank: int,
    group_name: str,
    timeout: timedelta = timedelta(minutes=2),
):
    """Create a process group without touching the default PG.

    Follows vLLM's init_afd_process_group pattern: uses _new_process_group_helper
    directly with PrefixStore so multiple groups can share the same TCP port
    and no global distributed state is modified.
    """
    rendezvous_iterator = rendezvous(init_method, rank, world_size, timeout=timeout)
    store, rank, world_size = next(rendezvous_iterator)
    store.set_timeout(timeout)
    store = PrefixStore(group_name, store)

    pg, _ = _new_process_group_helper(
        world_size,
        rank,
        [],
        Backend(backend),
        store,
        group_name=group_name,
        backend_options=None,
        timeout=timeout,
    )
    _world.pg_group_ranks[pg] = {i: i for i in range(world_size)}
    return pg


def _gather_afd_host_local_flags(process_group, afd_host: str) -> list[bool]:
    """Gather afd_host locality over afd_pg without consuming P2P store keys."""
    local_flag = is_host_local(afd_host)
    host_local_flags = [None] * dist.get_world_size(group=process_group)
    dist.all_gather_object(host_local_flags, local_flag, group=process_group)
    return [bool(flag) for flag in host_local_flags]


def _get_local_device_key(local_rank: int) -> tuple[str, str, int]:
    return (
        socket.gethostname(),
        os.environ.get("CUDA_VISIBLE_DEVICES", "all"),
        local_rank,
    )


def _gather_afd_local_device_keys(process_group, local_rank: int) -> list[tuple]:
    local_device_key = _get_local_device_key(local_rank)
    local_device_keys = [None] * dist.get_world_size(group=process_group)
    dist.all_gather_object(local_device_keys, local_device_key, group=process_group)
    return list(local_device_keys)


def _get_physical_device_key(local_device_key: tuple) -> tuple[str, str | int]:
    host, visible_devices, local_rank = local_device_key
    if visible_devices in ("", "all"):
        return host, local_rank

    devices = [device.strip() for device in visible_devices.split(",")]
    if 0 <= local_rank < len(devices) and devices[local_rank]:
        return host, devices[local_rank]

    return host, f"{visible_devices}:{local_rank}"


def _should_enable_local_ipc_for_afd_p2p(
    host_local_flags: list[bool],
    sub_group_ranks: list[list[int]],
    my_sub_group_idx: int,
    local_device_keys: list[tuple],
) -> bool:
    if not all(host_local_flags):
        return False

    subgroup_device_keys = [
        local_device_keys[rank]
        for rank in sub_group_ranks[my_sub_group_idx]
        if rank < len(local_device_keys)
    ]
    host_and_visible_devices = {(key[0], key[1]) for key in subgroup_device_keys}
    hosts = {host for host, _ in host_and_visible_devices}
    if len(hosts) != 1:
        return False

    physical_device_keys = [
        _get_physical_device_key(device_key) for device_key in subgroup_device_keys
    ]
    return len(physical_device_keys) == len(set(physical_device_keys))


def _should_force_socket_transport_for_afd_p2p(
    host_local_flags: list[bool], *, enable_local_ipc: bool
) -> bool:
    return (
        user_requested_afd_socket_transport()
        or not all(host_local_flags)
        or not enable_local_ipc
    )


def _should_enable_nccl_local_ipc_for_afd_p2p(
    *, enable_local_ipc: bool, force_socket_transport: bool
) -> bool:
    return enable_local_ipc and not force_socket_transport


class P2PAFDConnector(AFDConnectorBase):
    """NCCL P2P connector for AFD communication between ATTN and FFN processes.

    Communication topology:
    - Each FFN rank pairs with `ratio` attention ranks in a sub-group
    - For 4A:2F ratio, F0 pairs with [F0, A0, A1], F1 pairs with [F1, A2, A3]
    - Tensor comm uses PyNcclCommunicator (custom ops for graph compat)
    - DP metadata comm uses torch.distributed.send/recv over a separate NCCL group
    """

    def __init__(self, rank: int, local_rank: int, config) -> None:
        self.rank = rank
        self.local_rank = local_rank
        self.config = config
        self._initialized: bool = False
        self._tensor_metadata_list: dict[int, TensorMetadata] = {}

        # Extract model config — support both attribute and dict access
        afd_config = config.afd_config
        if hasattr(config, "model_hidden_layers"):
            self.num_hidden_layers = config.model_hidden_layers
            self.hidden_size = config.model_hidden_size
            self.model_dtype = config.model_dtype
            self.enforce_eager = config.enforce_eager
            self.data_parallel_rank = config.data_parallel_rank
        else:
            # Duck-typing: try to get from nested config objects
            hf_config = config.model_config.hf_config
            if hasattr(hf_config, "text_config"):
                self.num_hidden_layers = hf_config.text_config.num_hidden_layers
            else:
                self.num_hidden_layers = hf_config.num_hidden_layers
            self.hidden_size = hf_config.hidden_size
            self.model_dtype = config.model_config.dtype
            self.enforce_eager = getattr(config.model_config, "enforce_eager", False)
            self.data_parallel_rank = getattr(
                config.parallel_config, "data_parallel_rank", 0
            )

        self.a2e_pynccl: PyNcclCommunicator | None = None
        self.e2a_pynccl: PyNcclCommunicator | None = None
        self.a2e_comm_id: int | None = None
        self.e2a_comm_id: int | None = None
        self.attn_size: int = 0
        self.ffn_size: int = 0
        self.min_size: int = 0
        self.ratio: int = 1  # attn_size / ffn_size, for asymmetric A/F
        self.dst_list: list[int] = []
        self.nccl_num_channels = config.afd_config.afd_extra_config.get(
            "nccl_num_channels", "8"
        )
        # Fixed recv buffers for FFN side; key = (stage_idx, src_rank, size)
        self._recv_attn_buffers: dict[tuple, torch.Tensor] = {}

    def close(self) -> None:
        if self.a2e_comm_id is not None:
            _unregister_comm(self.a2e_comm_id)
            self.a2e_comm_id = None
        if self.e2a_comm_id is not None:
            _unregister_comm(self.e2a_comm_id)
            self.e2a_comm_id = None

    def init_afd_connector(self) -> None:
        afd_config = self.config.afd_config
        afd_size = afd_config.afd_extra_config.get("afd_size")
        role = afd_config.afd_role
        attn_size, ffn_size = map(int, re.match(r"(\d+)\D+(\d+)", afd_size).groups())
        self.attn_size = attn_size
        self.ffn_size = ffn_size
        self.ratio = attn_size // ffn_size
        self.world_rank = self.rank if role == "ffn" else self.rank + ffn_size
        self.min_size = min(ffn_size, attn_size)
        self.p2p_rank = self.rank + self.min_size if role == "attention" else self.rank

        with afd_debug_timer(
            "p2p.init_afd_process_group", logger=logger, world_rank=self.world_rank
        ):
            afd_pg = init_afd_process_group(
                backend="gloo",
                init_method=(f"tcp://{afd_config.afd_host}:{afd_config.afd_port}"),
                world_size=ffn_size + attn_size,
                rank=self.world_rank,
                group_name="afd",
                timeout=timedelta(minutes=2),
            )
        logger.info("afd_pg initialized world_rank:%s", self.world_rank)
        with afd_debug_timer(
            "p2p.gather_host_local_flags", logger=logger, world_rank=self.world_rank
        ):
            host_local_flags = _gather_afd_host_local_flags(afd_pg, afd_config.afd_host)
        with afd_debug_timer(
            "p2p.gather_local_device_keys", logger=logger, world_rank=self.world_rank
        ):
            local_device_keys = _gather_afd_local_device_keys(afd_pg, self.local_rank)

        # Construct rank lists for sub groups
        ffn_ranks = list(range(ffn_size))
        attn_ranks = list(range(ffn_size, ffn_size + attn_size))
        assert (
            attn_size % ffn_size == 0
        ), f"attn_size ({attn_size}) must be a multiple of ffn_size ({ffn_size})"

        sub_group_ranks = []
        for f_idx in range(ffn_size):
            ranks = [ffn_ranks[f_idx]]  # F is rank 0
            for k in range(self.ratio):
                a_idx = f_idx * self.ratio + k
                ranks.append(attn_ranks[a_idx])
            sub_group_ranks.append(ranks)
            logger.info("P2P group %d: %s (F + %d A's)", f_idx, ranks, self.ratio)

        # Find which subgroup this process belongs to
        my_sub_group_idx = None
        my_rank_in_group = None
        for group_idx, ranks in enumerate(sub_group_ranks):
            if self.world_rank in ranks:
                my_sub_group_idx = group_idx
                my_rank_in_group = ranks.index(self.world_rank)
                break

        assert (
            my_sub_group_idx is not None
        ), f"Rank {self.world_rank} not found in any subgroup"
        my_group_size = len(sub_group_ranks[my_sub_group_idx])

        enable_local_ipc = _should_enable_local_ipc_for_afd_p2p(
            host_local_flags,
            sub_group_ranks,
            my_sub_group_idx,
            local_device_keys,
        )
        force_socket_transport = _should_force_socket_transport_for_afd_p2p(
            host_local_flags, enable_local_ipc=enable_local_ipc
        )
        nccl_local_ipc = _should_enable_nccl_local_ipc_for_afd_p2p(
            enable_local_ipc=enable_local_ipc,
            force_socket_transport=force_socket_transport,
        )
        configure_afd_nccl_env(afd_config.afd_host, disable_ib=force_socket_transport)
        logger.info(
            "[P2P] NCCL env decision: host_local_flags=%s, "
            "force_socket_transport=%s, enable_local_ipc=%s, nccl_local_ipc=%s, "
            "local_device_keys=%s",
            host_local_flags,
            force_socket_transport,
            enable_local_ipc,
            nccl_local_ipc,
            local_device_keys,
        )

        base_port = afd_config.afd_port
        afd_host = afd_config.afd_host

        logger.info(
            "[P2P] Creating StatelessProcessGroup: host=%s, port=%d, "
            "rank=%d, world_size=%d, sub_group_idx=%d",
            afd_host,
            base_port + my_sub_group_idx + 1,
            my_rank_in_group,
            my_group_size,
            my_sub_group_idx,
        )
        with afd_debug_timer(
            "p2p.create_stateless_group", logger=logger, world_rank=self.world_rank
        ):
            self.a2e_group = StatelessProcessGroup.create(
                host=afd_host,
                port=base_port + my_sub_group_idx + 1,
                rank=my_rank_in_group,
                world_size=my_group_size,
            )
        self.e2a_group = self.a2e_group  # Symmetric groups

        self.rank_in_group = my_rank_in_group
        self.group_size = my_group_size

        # Debug: check CUDA state before creating NCCL communicators
        import torch

        cur_dev = torch.cuda.current_device()
        free_mem, total_mem = torch.cuda.mem_get_info(self.local_rank)
        logger.debug(
            "[P2P] About to create PyNcclCommunicator: local_rank=%s, "
            "current_device=%s, free_mem=%.1fGB, total_mem=%.1fGB, "
            "CUDA_VISIBLE_DEVICES=%s, NCCL_SOCKET_IFNAME=%s, NCCL_IB_DISABLE=%s",
            self.local_rank,
            cur_dev,
            free_mem / 1e9,
            total_mem / 1e9,
            os.environ.get("CUDA_VISIBLE_DEVICES", "not set"),
            os.environ.get("NCCL_SOCKET_IFNAME", "not set"),
            os.environ.get("NCCL_IB_DISABLE", "not set"),
        )

        # Free cached memory before NCCL init (only ~8GB free after KV cache)
        torch.cuda.empty_cache()

        with afd_debug_timer(
            "p2p.create_pynccl_communicators", logger=logger, world_rank=self.world_rank
        ):
            with afd_p2p_nccl_context(
                self.nccl_num_channels,
                enable_local_ipc=nccl_local_ipc,
            ):
                self.a2e_pynccl = PyNcclCommunicator(
                    group=self.a2e_group, device=self.local_rank
                )
                self.a2e_pynccl.disabled = False  # AFD P2P comms must always be active
                self.a2e_comm_id = _register_comm(self.a2e_pynccl)

                self.e2a_pynccl = PyNcclCommunicator(
                    group=self.e2a_group, device=self.local_rank
                )
                self.e2a_pynccl.disabled = False  # AFD P2P comms must always be active
                self.e2a_comm_id = _register_comm(self.e2a_pynccl)

        # P2P metadata group: all FFN + first min_size ATTN ranks
        if self._is_valid_rank_for_inequal_af(self.world_rank):
            with afd_debug_timer(
                "p2p.init_metadata_process_group",
                logger=logger,
                world_rank=self.world_rank,
            ):
                self.p2p_pg = init_afd_process_group(
                    backend="gloo",
                    init_method=(f"tcp://{afd_config.afd_host}:{afd_config.afd_port}"),
                    world_size=self.ffn_size + self.min_size,
                    rank=self.p2p_rank,
                    group_name="p2p",
                    timeout=timedelta(minutes=30),
                )

        # Build dst_list for metadata send (first min_size ATTN -> FFN)
        if self._is_attn_top_min_size_rank(self.world_rank):
            local_attn_rank = self.world_rank - self.ffn_size
            dst = local_attn_rank
            while dst < self.ffn_size:
                self.dst_list.append(dst)
                dst += self.min_size

        logger.debug(
            "[P2P] world_rank=%s, p2p_rank=%s, min_size=%s, "
            "dst_list=%s, connector initialized",
            self.world_rank,
            self.p2p_rank,
            self.min_size,
            self.dst_list,
        )
        self._initialized = True

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    # -------------------------------------------------------------------------
    #  Internal helpers
    # -------------------------------------------------------------------------

    def _send_hidden_states(
        self,
        hidden_states: torch.Tensor,
        dst: int,
        process_group: StatelessProcessGroup,
    ) -> None:
        if process_group.world_size == 1:
            return
        assert dst < process_group.world_size, f"Invalid dst rank ({dst})"

        comm_id = None
        if process_group is self.a2e_group:
            comm_id = self.a2e_comm_id
        elif process_group is self.e2a_group:
            comm_id = self.e2a_comm_id

        if comm_id is not None:
            torch.ops.sglang.afd_p2p_send(hidden_states, dst, comm_id)
        else:
            raise RuntimeError("PyNCCL communicator is required but not available.")

    def _recv_hidden_states(
        self,
        src: int,
        process_group: StatelessProcessGroup,
        tensor_metadata: TensorMetadata,
        ref_tensor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if process_group.world_size == 1:
            return ref_tensor

        assert src < process_group.world_size, f"Invalid src rank ({src})"

        comm_id = None
        if process_group is self.a2e_group:
            comm_id = self.a2e_comm_id
        elif process_group is self.e2a_group:
            comm_id = self.e2a_comm_id

        if comm_id is not None:
            size = list(tensor_metadata.size)
            if ref_tensor is not None:
                size[0] = ref_tensor.shape[0]

            if (
                ref_tensor is not None
                and ref_tensor.shape == tuple(size)
                and ref_tensor.dtype == tensor_metadata.dtype
                and ref_tensor.device == tensor_metadata.device
            ):
                hidden_states = ref_tensor
            else:
                hidden_states = torch.empty(
                    tuple(size),
                    dtype=tensor_metadata.dtype,
                    device=tensor_metadata.device,
                )
            torch.ops.sglang.afd_p2p_recv(hidden_states, src, comm_id)
        else:
            raise RuntimeError("PyNCCL communicator is required but not available.")
        return hidden_states

    def _is_valid_rank_for_inequal_af(self, rank: int) -> bool:
        return (
            rank >= self.ffn_size and rank < self.ffn_size + self.min_size
        ) or rank < self.ffn_size

    def _is_attn_top_min_size_rank(self, rank: int) -> bool:
        return rank >= self.ffn_size and rank < self.ffn_size + self.min_size

    # Keep public aliases for external callers
    is_vaild_rank_for_inequal_AF = _is_valid_rank_for_inequal_af
    is_attn_top_min_size_rank = _is_attn_top_min_size_rank

    # -------------------------------------------------------------------------
    #  State management
    # -------------------------------------------------------------------------

    def update_state_from_dp_metadata(
        self,
        dp_metadata_list: dict,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
    ) -> None:
        """Update connector state from received DPMetadata list."""
        self.dp_metadata_list = dp_metadata_list
        self.is_graph_capturing = is_graph_capturing
        self.is_warmup = is_warmup
        num_of_stages = len(dp_metadata_list)

        self._tensor_metadata_list = {}
        for stage_idx in range(num_of_stages):
            dp_metadata = dp_metadata_list[stage_idx]
            dp_rank = self.data_parallel_rank
            num_tokens = dp_metadata.num_tokens_across_dp_cpu[dp_rank].item()
            self._tensor_metadata_list[stage_idx] = TensorMetadata(
                torch.device(f"cuda:{self.local_rank}"),
                self.model_dtype,
                torch.Size([num_tokens, self.hidden_size]),
            )

        # Pre-allocate fixed recv buffers for FFN side (for CUDA graph compat)
        if self.config.afd_config.afd_role == "ffn" and not self.enforce_eager:
            for stage_idx in range(num_of_stages):
                meta = self._tensor_metadata_list[stage_idx]
                for src_rank in range(1, self.group_size):
                    buffer_key = (stage_idx, src_rank, tuple(meta.size))
                    existing = self._recv_attn_buffers.get(buffer_key)
                    if (
                        existing is not None
                        and existing.shape == meta.size
                        and existing.dtype == meta.dtype
                        and existing.device == meta.device
                    ):
                        continue
                    self._recv_attn_buffers[buffer_key] = torch.empty(
                        tuple(meta.size),
                        dtype=meta.dtype,
                        device=meta.device,
                    )

    # -------------------------------------------------------------------------
    #  ATTN -> FFN
    # -------------------------------------------------------------------------

    def send_attn_output(
        self,
        hidden_states: torch.Tensor,
        metadata: AFDConnectorMetadata,
    ) -> None:
        """ATTN side: send hidden states to FFN (rank 0 in subgroup)."""
        try:
            dst = 0  # F is always rank 0
            logger.debug(
                "[P2P] send_attn_output: shape=%s, dst=%d, world_rank=%s",
                hidden_states.shape,
                dst,
                self.world_rank,
            )
            self._send_hidden_states(hidden_states, dst, self.a2e_group)
            logger.debug("[P2P] send_attn_output: done")
        except Exception as e:
            raise RuntimeError(f"Communication error: {e}")

    def recv_ffn_output(
        self, ref_tensor: torch.Tensor | None = None, handle=None
    ) -> torch.Tensor:
        """ATTN side: receive MoE output from FFN (rank 0 in subgroup)."""
        # Import here to avoid circular deps — only needed on ATTN side
        # to get the current stage_idx from forward context
        ubatch_idx = 0
        try:
            from sglang.srt.afd.forward_info import _current_afd_stage_idx

            ubatch_idx = _current_afd_stage_idx
        except (ImportError, AttributeError):
            pass

        src = 0  # F is always rank 0
        logger.debug(
            "[P2P] recv_ffn_output: src=%d, ubatch_idx=%d, world_rank=%s",
            src,
            ubatch_idx,
            self.world_rank,
        )
        hidden_states = self._recv_hidden_states(
            src,
            self.e2a_group,
            self._tensor_metadata_list[ubatch_idx],
            ref_tensor=ref_tensor,
        )
        logger.debug("[P2P] recv_ffn_output: done, shape=%s", hidden_states.shape)
        return hidden_states

    # -------------------------------------------------------------------------
    #  FFN -> ATTN
    # -------------------------------------------------------------------------

    def send_ffn_output(
        self,
        ffn_output: torch.Tensor,
        metadata,
    ) -> None:
        """FFN side: send result back to all A's in the subgroup."""
        total_tokens = ffn_output.shape[0]
        logger.debug(
            "[P2P] send_ffn_output: shape=%s, ratio=%d, world_rank=%s",
            ffn_output.shape,
            self.ratio,
            self.world_rank,
        )

        if self.ratio == 1:
            self._send_hidden_states(ffn_output, 1, self.e2a_group)
        else:
            tokens_per_a = total_tokens // self.ratio
            for i, dst in enumerate(range(1, self.group_size)):
                start_idx = i * tokens_per_a
                end_idx = start_idx + tokens_per_a
                slice_tensor = ffn_output[start_idx:end_idx]
                self._send_hidden_states(slice_tensor, dst, self.e2a_group)
        logger.debug("[P2P] send_ffn_output: done")

    def recv_attn_output(
        self, ubatch_idx: int = 0, timeout_ms: int | None = None
    ) -> tuple[torch.Tensor, AFDConnectorMetadata | object]:
        """FFN side: receive hidden states from all ATTN ranks, concatenate."""
        hidden_states_list = []
        meta = self._tensor_metadata_list[ubatch_idx]
        logger.debug(
            "[P2P] recv_attn_output: ubatch_idx=%d, group_size=%d, "
            "meta_size=%s, world_rank=%s",
            ubatch_idx,
            self.group_size,
            meta.size,
            self.world_rank,
        )

        for src in range(1, self.group_size):
            ref_tensor = None
            if not self.enforce_eager:
                buffer_key = (ubatch_idx, src, tuple(meta.size))
                ref_tensor = self._recv_attn_buffers.get(buffer_key)
            logger.debug("[P2P] recv_attn_output: waiting for src=%d...", src)
            hidden_states = self._recv_hidden_states(
                src, self.a2e_group, meta, ref_tensor=ref_tensor
            )
            hidden_states_list.append(hidden_states)
            logger.debug(
                "[P2P] recv_attn_output: received from src=%d, shape=%s",
                src,
                hidden_states.shape,
            )

        if len(hidden_states_list) > 1:
            hidden_states = torch.cat(hidden_states_list, dim=0)
        else:
            hidden_states = hidden_states_list[0]

        # Lightweight metadata for FFN side
        from types import SimpleNamespace

        recv_metadata = SimpleNamespace(
            stage_idx=ubatch_idx,
            recv_handle_list=None,
        )
        return hidden_states, recv_metadata

    # -------------------------------------------------------------------------
    #  DP Metadata P2P (pickle over NCCL)
    # -------------------------------------------------------------------------

    def send_dp_metadata_list(
        self,
        data,
        is_graph_capturing: bool = False,
        is_warmup: bool = False,
    ) -> None:
        send_data = (data, is_graph_capturing, is_warmup)
        logger.debug(
            "[P2P] send_dp_metadata_list: world_rank=%s, dst_list=%s, "
            "is_graph_capturing=%s, is_warmup=%s",
            self.world_rank,
            self.dst_list,
            is_graph_capturing,
            is_warmup,
        )
        for dst in self.dst_list:
            object_bytes = pickle.dumps(send_data)
            object_tensor = torch.frombuffer(bytearray(object_bytes), dtype=torch.uint8)
            size_tensor = torch.tensor([object_tensor.numel()], dtype=torch.long)
            logger.debug(
                "[P2P] send_dp_metadata: sending size=%d to dst=%d",
                size_tensor.item(),
                dst,
            )
            torch.distributed.send(size_tensor, dst=dst, group=self.p2p_pg)
            torch.distributed.send(object_tensor, dst=dst, group=self.p2p_pg)
            logger.debug("[P2P] send_dp_metadata: sent to dst=%d complete", dst)

    def recv_dp_metadata_list(self):
        src = self.p2p_rank % self.min_size + self.ffn_size
        logger.debug(
            "[P2P] recv_dp_metadata_list: world_rank=%s, p2p_rank=%s, "
            "waiting for src=%s (blocking)...",
            self.world_rank,
            self.p2p_rank,
            src,
        )
        size_tensor = torch.empty(1, dtype=torch.long)
        rank_size = torch.distributed.recv(size_tensor, src=src, group=self.p2p_pg)
        logger.debug(
            "[P2P] recv_dp_metadata_list: received size=%d from src=%s",
            size_tensor.item(),
            src,
        )

        object_tensor = torch.empty(size_tensor.item(), dtype=torch.uint8)
        rank_object = torch.distributed.recv(object_tensor, src=src, group=self.p2p_pg)

        obj = pickle.loads(object_tensor.numpy().tobytes())
        if len(obj) == 3:
            data, is_graph_capturing, is_warmup = obj
        else:
            data, is_graph_capturing = obj
            is_warmup = False

        logger.debug(
            "[P2P] recv_dp_metadata_list: done, is_graph_capturing=%s, is_warmup=%s",
            is_graph_capturing,
            is_warmup,
        )
        return data, is_graph_capturing, is_warmup
