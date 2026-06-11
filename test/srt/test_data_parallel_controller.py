from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.data_parallel_controller import DataParallelController
from sglang.srt.server_args import PortArgs


def _make_port_args(suffix: str, nccl_port: int = 12345) -> PortArgs:
    return PortArgs(
        tokenizer_ipc_name=f"tcp://127.0.0.1:30{suffix}0",
        scheduler_input_ipc_name=f"tcp://127.0.0.1:30{suffix}1",
        detokenizer_ipc_name=f"tcp://127.0.0.1:30{suffix}2",
        nccl_port=nccl_port,
        rpc_ipc_name=f"tcp://127.0.0.1:30{suffix}3",
        metrics_ipc_name=f"tcp://127.0.0.1:30{suffix}4",
        tokenizer_worker_ipc_name=None,
        afd_ipc_name=None,
    )


def test_dp_attention_schedulers_reuse_public_output_ports():
    server_args = SimpleNamespace(
        enable_dp_attention=True,
        enable_memory_saver=False,
        nnodes=1,
        node_rank=0,
        pp_size=1,
        tp_size=2,
        dp_size=2,
        base_gpu_id=0,
        gpu_id_step=1,
        ep_size=1,
    )
    public_port_args = _make_port_args("00", nccl_port=23456)
    dp_port_args = [_make_port_args("10"), _make_port_args("11")]

    controller = DataParallelController.__new__(DataParallelController)
    controller.scheduler_procs = []
    controller.balance_meta = MagicMock()

    process_args = []

    class FakeProcess:
        def __init__(self, *, target, args):
            process_args.append(args)

        def start(self):
            pass

    fake_reader = MagicMock()
    fake_reader.recv.return_value = {
        "max_total_num_tokens": 1,
        "max_req_input_len": 1,
    }

    with (
        patch(
            "sglang.srt.managers.data_parallel_controller.PortArgs.init_new",
            side_effect=dp_port_args,
        ),
        patch(
            "sglang.srt.managers.data_parallel_controller.TorchMemorySaverAdapter.create",
            return_value=SimpleNamespace(configure_subprocess=lambda: nullcontext()),
        ),
        patch(
            "sglang.srt.managers.data_parallel_controller.mp.Pipe",
            return_value=(fake_reader, MagicMock()),
        ),
        patch(
            "sglang.srt.managers.data_parallel_controller.mp.Process",
            FakeProcess,
        ),
    ):
        controller.launch_tensor_parallel_group(server_args, public_port_args, 0, None)

    launched_ports = [args[1] for args in process_args]
    assert [p.scheduler_input_ipc_name for p in launched_ports] == [
        dp_port_args[0].scheduler_input_ipc_name,
        dp_port_args[1].scheduler_input_ipc_name,
    ]
    assert all(
        p.tokenizer_ipc_name == public_port_args.tokenizer_ipc_name
        for p in launched_ports
    )
    assert all(
        p.detokenizer_ipc_name == public_port_args.detokenizer_ipc_name
        for p in launched_ports
    )
