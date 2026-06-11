import pytest

from sglang.srt.afd.connector.base import AFDConnectorBase
from sglang.srt.afd.connector.factory import AFDConnectorFactory


def test_factory_registry():
    """Test that p2pconnector is registered."""
    cls = AFDConnectorFactory.get_connector_class("p2pconnector")
    assert issubclass(cls, AFDConnectorBase)


def test_factory_unknown_connector():
    with pytest.raises(ValueError, match="Unsupported"):
        AFDConnectorFactory.get_connector_class("nonexistent")


def test_maybe_set_nccl_socket_ifname_selects_route_interface(monkeypatch):
    """NCCL bootstrap should use the interface that can reach afd_host."""
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, address):
            self.address = address

        def getsockname(self):
            return ("33.254.161.155", 12345)

    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(
        net_utils.socket, "socket", lambda *args, **kwargs: FakeSocket()
    )
    monkeypatch.setattr(
        net_utils.psutil,
        "net_if_addrs",
        lambda: {
            "docker0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="192.168.112.1",
                )
            ],
            "bond0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="33.254.161.155",
                )
            ],
        },
    )

    net_utils.maybe_set_nccl_socket_ifname("33.254.160.19")

    assert net_utils.os.environ["NCCL_SOCKET_IFNAME"] == "bond0"


def test_maybe_set_nccl_socket_ifname_prefers_local_afd_host(monkeypatch):
    """FFN rank0 should publish the interface that owns local afd_host."""
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, address):
            self.address = address

        def getsockname(self):
            return ("192.168.112.1", 12345)

    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(
        net_utils.socket, "socket", lambda *args, **kwargs: FakeSocket()
    )
    monkeypatch.setattr(
        net_utils.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                net_utils.socket.AF_INET,
                net_utils.socket.SOCK_STREAM,
                0,
                "",
                ("33.254.160.19", 0),
            )
        ],
    )
    monkeypatch.setattr(
        net_utils.psutil,
        "net_if_addrs",
        lambda: {
            "docker0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="192.168.112.1",
                )
            ],
            "bond0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="33.254.160.19",
                )
            ],
        },
    )

    net_utils.maybe_set_nccl_socket_ifname("33.254.160.19")

    assert net_utils.os.environ["NCCL_SOCKET_IFNAME"] == "bond0"


def test_configure_afd_nccl_env_disables_ib_for_remote_group(monkeypatch):
    """AFD P2P should use socket transport unless the user configures IB."""
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    class FakeSocket:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def connect(self, address):
            self.address = address

        def getsockname(self):
            return ("33.254.161.155", 12345)

    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(
        net_utils.socket, "socket", lambda *args, **kwargs: FakeSocket()
    )
    monkeypatch.setattr(
        net_utils.psutil,
        "net_if_addrs",
        lambda: {
            "bond0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="33.254.161.155",
                )
            ],
        },
    )

    net_utils.configure_afd_nccl_env("33.254.160.19", disable_ib=True)

    assert net_utils.os.environ["NCCL_SOCKET_IFNAME"] == "bond0"
    assert net_utils.os.environ["NCCL_IB_DISABLE"] == "1"


def test_configure_afd_nccl_env_keeps_ib_for_local_group(monkeypatch):
    """Same-container AFD should keep NCCL defaults."""
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(
        net_utils.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (
                net_utils.socket.AF_INET,
                net_utils.socket.SOCK_STREAM,
                0,
                "",
                ("33.254.161.155", 0),
            )
        ],
    )
    monkeypatch.setattr(
        net_utils.psutil,
        "net_if_addrs",
        lambda: {
            "bond0": [
                SimpleNamespace(
                    family=net_utils.socket.AF_INET,
                    address="33.254.161.155",
                )
            ],
        },
    )

    net_utils.configure_afd_nccl_env("33.254.161.155", disable_ib=False)

    assert "NCCL_SOCKET_IFNAME" not in net_utils.os.environ
    assert "NCCL_IB_DISABLE" not in net_utils.os.environ


def test_configure_afd_nccl_env_clears_afd_bootstrap_overrides_for_local_group(
    monkeypatch,
):
    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "bond0")
    monkeypatch.setenv("NCCL_IB_DISABLE", "1")
    monkeypatch.setenv("SGLANG_AFD_SET_NCCL_SOCKET_IFNAME", "1")
    monkeypatch.setenv("SGLANG_AFD_SET_NCCL_IB_DISABLE", "1")

    net_utils.configure_afd_nccl_env("33.254.161.155", disable_ib=False)

    assert "NCCL_SOCKET_IFNAME" not in net_utils.os.environ
    assert "NCCL_IB_DISABLE" not in net_utils.os.environ
    assert "SGLANG_AFD_SET_NCCL_SOCKET_IFNAME" not in net_utils.os.environ
    assert "SGLANG_AFD_SET_NCCL_IB_DISABLE" not in net_utils.os.environ


def test_configure_afd_nccl_env_preserves_user_ib_setting(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_IB_DISABLE", "0")
    monkeypatch.setenv("NCCL_SOCKET_IFNAME", "eth0")

    net_utils.configure_afd_nccl_env("33.254.160.19", disable_ib=True)

    assert net_utils.os.environ["NCCL_SOCKET_IFNAME"] == "eth0"
    assert net_utils.os.environ["NCCL_IB_DISABLE"] == "0"


def test_net_utils_does_not_create_extra_early_tcpstore_rendezvous():
    from sglang.srt.afd import net_utils

    assert not hasattr(net_utils, "TCPStore")


def test_configure_afd_nccl_bootstrap_env_uses_remote_transport_signal(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_P2P_DISABLE", "1")
    monkeypatch.setenv("NCCL_SHM_DISABLE", "1")
    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.setattr(net_utils, "is_host_local", lambda host: True)
    monkeypatch.setattr(
        net_utils,
        "maybe_set_nccl_socket_ifname",
        lambda host: net_utils.os.environ.__setitem__("NCCL_SOCKET_IFNAME", "bond0"),
    )

    afd_config = SimpleNamespace(
        afd_connector="p2pconnector",
        afd_host="33.254.160.19",
        afd_extra_config={"afd_size": "2a2f"},
    )

    net_utils.configure_afd_nccl_bootstrap_env(afd_config)

    assert net_utils.os.environ["NCCL_SOCKET_IFNAME"] == "bond0"
    assert net_utils.os.environ["NCCL_IB_DISABLE"] == "1"
    assert net_utils.os.environ["NCCL_CUMEM_ENABLE"] == "0"
    assert "NCCL_P2P_DISABLE" not in net_utils.os.environ
    assert "NCCL_SHM_DISABLE" not in net_utils.os.environ
    assert net_utils.user_requested_afd_socket_transport()


def test_configure_afd_nccl_bootstrap_env_keeps_local_defaults(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SHM_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_IB_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SOCKET_IFNAME", raising=False)
    monkeypatch.delenv("NCCL_CUMEM_ENABLE", raising=False)
    monkeypatch.delenv("SGLANG_AFD_USER_NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("SGLANG_AFD_USER_NCCL_SHM_DISABLE", raising=False)
    monkeypatch.setattr(net_utils, "is_host_local", lambda host: True)
    monkeypatch.setattr(
        net_utils,
        "maybe_set_nccl_socket_ifname",
        lambda host: pytest.fail("local bootstrap should not pin NCCL_SOCKET_IFNAME"),
    )

    afd_config = SimpleNamespace(
        afd_connector="p2pconnector",
        afd_host="33.254.160.19",
        afd_extra_config={"afd_size": "2a2f"},
    )

    net_utils.configure_afd_nccl_bootstrap_env(afd_config)

    assert "NCCL_SOCKET_IFNAME" not in net_utils.os.environ
    assert "NCCL_IB_DISABLE" not in net_utils.os.environ
    assert net_utils.os.environ["NCCL_CUMEM_ENABLE"] == "0"


def test_configure_afd_nccl_bootstrap_env_preserves_user_cumem(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "1")
    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SHM_DISABLE", raising=False)
    monkeypatch.setattr(net_utils, "is_host_local", lambda host: True)

    afd_config = SimpleNamespace(
        afd_connector="p2pconnector",
        afd_host="33.254.160.19",
        afd_extra_config={"afd_size": "2a2f"},
    )

    net_utils.configure_afd_nccl_bootstrap_env(afd_config)

    assert net_utils.os.environ["NCCL_CUMEM_ENABLE"] == "1"


def test_afd_debug_timer_logs_elapsed_only_at_debug(caplog, monkeypatch):
    import logging

    from sglang.srt.afd import net_utils

    ticks = iter([10.0, 10.125])
    monkeypatch.setattr(net_utils.time, "perf_counter", lambda: next(ticks))

    caplog.set_level(logging.DEBUG, logger=net_utils.logger.name)
    with net_utils.afd_debug_timer("unit.phase", logger=net_utils.logger, rank=3):
        pass

    assert "[AFD-TIMER] unit.phase finished in 125.00 ms rank=3" in caplog.text


def test_ffn_worker_entry_configures_bootstrap_before_cuda(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.afd import ffn_server

    calls = []
    server_args = SimpleNamespace(afd_config=object())

    monkeypatch.setattr(
        ffn_server.torch.cuda,
        "set_device",
        lambda gpu_id: calls.append(("set_device", gpu_id)),
    )
    monkeypatch.setattr(
        ffn_server,
        "_configure_afd_nccl_bootstrap_env_for_worker",
        lambda args, tp_rank: calls.append(("bootstrap", args.afd_config, tp_rank)),
    )

    class StopAfterInit(Exception):
        pass

    class FakeFFNModelRunner:
        def __init__(self, *args, **kwargs):
            calls.append(("runner_init",))

        def init_distributed(self, *args, **kwargs):
            raise StopAfterInit

    import sglang.srt.afd.ffn_model_runner as ffn_model_runner

    monkeypatch.setattr(ffn_model_runner, "FFNModelRunner", FakeFFNModelRunner)

    with pytest.raises(StopAfterInit):
        ffn_server._run_ffn_worker(server_args, tp_rank=1, gpu_id=7, nccl_port=12345)

    assert calls[:2] == [("bootstrap", server_args.afd_config, 1), ("set_device", 7)]


def test_ffn_model_runner_sets_global_afd_role_for_ffn():
    from types import SimpleNamespace

    from sglang.srt.afd.afd_config import AFDConfig
    from sglang.srt.afd.afd_type import AFDRole
    from sglang.srt.afd.ffn_model_runner import FFNModelRunner
    from sglang.srt.managers.schedule_batch import global_server_args_dict

    old_role = global_server_args_dict.get("afd_role")
    try:
        server_args = SimpleNamespace(
            afd_config=AFDConfig(afd_role="ffn", afd_connector="p2pconnector"),
            disable_cuda_graph=True,
        )
        FFNModelRunner(server_args, device="cuda")
        assert global_server_args_dict["afd_role"] == AFDRole.AFD_ROLE_FFN
    finally:
        global_server_args_dict["afd_role"] = old_role


def test_ffn_cuda_graph_key_can_bucket_token_counts():
    from types import SimpleNamespace

    import torch

    from sglang.srt.afd.ffn_model_runner import FFNModelRunner

    runner = object.__new__(FFNModelRunner)
    runner.cuda_graph_bucket_size = 16
    dp_metadata_list = {
        0: SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([17, 32])),
        1: SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([1, 33])),
    }

    assert runner._make_graph_key(dp_metadata_list) == (
        (0, (32, 32)),
        (1, (16, 48)),
    )


def test_ffn_execute_eager_mode_calls_model_for_zero_tokens():
    import torch

    from sglang.srt.afd.ffn_model_runner import FFNModelRunner

    class FakeModel:
        def __init__(self):
            self.called = False

        def compute_ffn_output(self, hidden_states, current_layer_idx):
            self.called = True
            assert hidden_states.shape[0] == 0
            assert current_layer_idx == 3
            return hidden_states

    runner = object.__new__(FFNModelRunner)
    runner.model = FakeModel()
    hidden_states = torch.empty(0, 16)

    assert (
        runner._execute_eager_mode(hidden_states, current_layer_idx=3) is hidden_states
    )
    assert runner.model.called


def test_ffn_connector_uses_worker_rank_as_data_parallel_rank(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.afd.afd_config import AFDConfig
    from sglang.srt.afd import ffn_model_runner

    captured = {}

    class FakeConnector:
        def init_afd_connector(self):
            pass

    def fake_create_connector(rank, local_rank, config):
        captured["rank"] = rank
        captured["local_rank"] = local_rank
        captured["data_parallel_rank"] = config.parallel_config.data_parallel_rank
        return FakeConnector()

    monkeypatch.setattr(
        ffn_model_runner.AFDConnectorFactory,
        "create_connector",
        fake_create_connector,
    )

    runner = object.__new__(ffn_model_runner.FFNModelRunner)
    runner.afd_config = AFDConfig(afd_role="ffn", afd_connector="p2pconnector")
    runner.model_config = SimpleNamespace(
        hf_config=SimpleNamespace(num_hidden_layers=1, hidden_size=16),
        dtype="bfloat16",
    )

    runner.initialize_connector(rank=3, local_rank=7)

    assert captured == {
        "rank": 3,
        "local_rank": 7,
        "data_parallel_rank": 3,
    }


def test_afd_warmup_forward_batch_detects_custom_param():
    from types import SimpleNamespace

    from sglang.srt.afd.forward_info import AFD_WARMUP_CUSTOM_PARAM
    from sglang.srt.model_executor.model_runner import _is_afd_warmup_forward_batch

    forward_batch = SimpleNamespace(
        sampling_info=SimpleNamespace(
            custom_params=[
                None,
                {AFD_WARMUP_CUSTOM_PARAM: True},
                {AFD_WARMUP_CUSTOM_PARAM: False},
            ]
        )
    )

    assert _is_afd_warmup_forward_batch(forward_batch)


def test_afd_forward_info_skips_idle_zero_token_batch():
    from types import SimpleNamespace

    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.model_runner import _should_prepare_afd_forward_info

    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        input_ids=torch.empty(0, dtype=torch.long),
    )

    assert not _should_prepare_afd_forward_info(forward_batch)


def test_afd_forward_info_allows_idle_rank_when_global_tokens_exist():
    from types import SimpleNamespace

    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.model_runner import _should_prepare_afd_forward_info

    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.IDLE,
        input_ids=torch.empty(0, dtype=torch.long),
        global_num_tokens_cpu=[16, 0, 0, 0, 0, 0, 0, 0],
    )

    assert _should_prepare_afd_forward_info(forward_batch)


def test_afd_num_tokens_across_dp_preserves_per_rank_counts():
    from types import SimpleNamespace

    import torch

    from sglang.srt.model_executor.model_runner import _get_afd_num_tokens_across_dp

    forward_batch = SimpleNamespace(
        global_num_tokens_cpu=[torch.tensor(16), torch.tensor(0), torch.tensor(8)]
    )

    assert _get_afd_num_tokens_across_dp(
        forward_batch, dp_size=4, local_num_tokens=0, dp_rank=1
    ).tolist() == [16, 0, 8, 0]


def test_afd_num_tokens_across_dp_falls_back_to_local_rank():
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner import _get_afd_num_tokens_across_dp

    forward_batch = SimpleNamespace(global_num_tokens_cpu=None)

    assert _get_afd_num_tokens_across_dp(
        forward_batch, dp_size=4, local_num_tokens=16, dp_rank=2
    ).tolist() == [0, 0, 16, 0]


def test_scheduler_local_idle_signal_is_noop_for_afd():
    from types import SimpleNamespace

    from sglang.srt.managers.scheduler import Scheduler

    class FakeConnector:
        world_rank = 8

        def __init__(self):
            self.sent = False

        def _is_attn_top_min_size_rank(self, _rank):
            return True

        def send_dp_metadata_list(self, _data):
            self.sent = True

    connector = FakeConnector()
    scheduler = object.__new__(Scheduler)
    scheduler.tp_worker = SimpleNamespace(
        model_runner=SimpleNamespace(afd_connector=connector)
    )

    scheduler._send_afd_idle_signal()

    assert not connector.sent


def test_afd_mlp_sync_forces_max_token_padding_for_collectives(monkeypatch):
    from types import SimpleNamespace

    import torch

    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    class FakeSpecAlgorithm:
        def is_eagle(self):
            return False

    class FakeIdleBatch:
        forward_mode = ForwardMode.IDLE
        spec_info = None
        extend_num_tokens = 0
        extend_lens = []
        is_extend_in_batch = False

        def batch_size(self):
            return 0

    idle_batch = FakeIdleBatch()

    def fake_all_gather_into_tensor(output, _local_info, group=None):
        del group
        global_info = torch.zeros((4, 1, 6), dtype=torch.int64)
        global_info[:, 0, 0] = torch.tensor([1, 0, 0, 0])
        global_info[:, 0, 1] = 1
        global_info[:, 0, 2] = torch.tensor([1, 0, 0, 0])
        global_info[:, 0, 3] = 0
        global_info[:, 0, 4] = 1
        global_info[:, 0, 5] = torch.tensor(
            [
                ForwardMode.DECODE.value,
                ForwardMode.IDLE.value,
                ForwardMode.IDLE.value,
                ForwardMode.IDLE.value,
            ]
        )
        output.copy_(global_info.flatten())

    monkeypatch.setattr(
        torch.distributed, "all_gather_into_tensor", fake_all_gather_into_tensor
    )

    ret = Scheduler.prepare_mlp_sync_batch_raw(
        None,
        dp_size=4,
        attn_tp_size=1,
        tp_group=SimpleNamespace(cpu_group=object()),
        get_idle_batch=lambda: idle_batch,
        disable_cuda_graph=True,
        spec_algorithm=FakeSpecAlgorithm(),
        speculative_num_draft_tokens=None,
        require_mlp_tp_gather=True,
        disable_overlap_schedule=False,
        force_max_token_padding=True,
    )

    assert ret is idle_batch
    assert ret.global_num_tokens == [1, 1, 1, 1]
    assert ret.global_num_tokens_for_logprob == [1, 0, 0, 0]


def test_model_runner_syncs_global_afd_role_from_config():
    from types import SimpleNamespace

    from sglang.srt.afd.afd_config import AFDConfig
    from sglang.srt.afd.afd_type import AFDRole
    from sglang.srt.managers.schedule_batch import global_server_args_dict
    from sglang.srt.model_executor.model_runner import _sync_global_afd_role_from_config

    old_role = global_server_args_dict.get("afd_role")
    try:
        server_args = SimpleNamespace(
            afd_config=AFDConfig(afd_role="attention", afd_connector="p2pconnector")
        )

        _sync_global_afd_role_from_config(server_args)

        assert global_server_args_dict["afd_role"] == AFDRole.AFD_ROLE_ATTN
    finally:
        global_server_args_dict["afd_role"] = old_role


def test_gather_afd_host_local_flags_uses_afd_process_group(monkeypatch):
    from sglang.srt.afd.connector import p2p_connector

    fake_group = object()
    calls = {}

    monkeypatch.setattr(p2p_connector, "is_host_local", lambda host: False)
    monkeypatch.setattr(
        p2p_connector.dist,
        "get_world_size",
        lambda group: calls.setdefault("get_world_size_group", group) and 4,
    )

    def fake_all_gather_object(output, obj, group):
        calls["all_gather_group"] = group
        calls["local_obj"] = obj
        output[:] = [True, True, False, False]

    monkeypatch.setattr(p2p_connector.dist, "all_gather_object", fake_all_gather_object)

    flags = p2p_connector._gather_afd_host_local_flags(fake_group, "33.254.160.19")

    assert flags == [True, True, False, False]
    assert calls["get_world_size_group"] is fake_group
    assert calls["all_gather_group"] is fake_group
    assert calls["local_obj"] is False


def test_afd_p2p_nccl_context_sets_and_restores_env(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.delenv("NCCL_MAX_NCHANNELS", raising=False)
    monkeypatch.setenv("NCCL_MIN_NCHANNELS", "2")
    monkeypatch.setenv("NCCL_CUMEM_ENABLE", "0")

    with net_utils.afd_p2p_nccl_context("8"):
        assert net_utils.os.environ["NCCL_MAX_NCHANNELS"] == "8"
        assert net_utils.os.environ["NCCL_MIN_NCHANNELS"] == "8"
        assert net_utils.os.environ["NCCL_CUMEM_ENABLE"] == "0"

    assert "NCCL_MAX_NCHANNELS" not in net_utils.os.environ
    assert net_utils.os.environ["NCCL_MIN_NCHANNELS"] == "2"
    assert net_utils.os.environ["NCCL_CUMEM_ENABLE"] == "0"


def test_afd_p2p_nccl_context_accepts_numeric_channels(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.delenv("NCCL_MAX_NCHANNELS", raising=False)
    monkeypatch.delenv("NCCL_MIN_NCHANNELS", raising=False)

    with net_utils.afd_p2p_nccl_context(8):
        assert net_utils.os.environ["NCCL_MAX_NCHANNELS"] == "8"
        assert net_utils.os.environ["NCCL_MIN_NCHANNELS"] == "8"


def test_afd_p2p_nccl_context_preserves_remote_transport_flags(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_P2P_DISABLE", "1")
    monkeypatch.setenv("NCCL_SHM_DISABLE", "1")

    with net_utils.afd_p2p_nccl_context("8"):
        assert net_utils.os.environ["NCCL_P2P_DISABLE"] == "1"
        assert net_utils.os.environ["NCCL_SHM_DISABLE"] == "1"


def test_afd_p2p_nccl_context_forces_remote_socket_transport(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.delenv("NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("NCCL_SHM_DISABLE", raising=False)

    with net_utils.afd_p2p_nccl_context("8"):
        assert net_utils.os.environ["NCCL_P2P_DISABLE"] == "1"
        assert net_utils.os.environ["NCCL_SHM_DISABLE"] == "1"

    assert "NCCL_P2P_DISABLE" not in net_utils.os.environ
    assert "NCCL_SHM_DISABLE" not in net_utils.os.environ


def test_afd_p2p_nccl_context_enables_local_ipc_temporarily(monkeypatch):
    from sglang.srt.afd import net_utils

    monkeypatch.setenv("NCCL_P2P_DISABLE", "1")
    monkeypatch.setenv("NCCL_SHM_DISABLE", "1")

    with net_utils.afd_p2p_nccl_context("8", enable_local_ipc=True):
        assert "NCCL_P2P_DISABLE" not in net_utils.os.environ
        assert "NCCL_SHM_DISABLE" not in net_utils.os.environ

    assert net_utils.os.environ["NCCL_P2P_DISABLE"] == "1"
    assert net_utils.os.environ["NCCL_SHM_DISABLE"] == "1"


def test_afd_p2p_disables_local_ipc_for_duplicate_local_devices():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_local_ipc_for_afd_p2p,
    )

    sub_group_ranks = [[0, 2], [1, 3]]
    local_device_keys = [
        ("host-a", "all", 0),
        ("host-a", "all", 1),
        ("host-a", "all", 0),
        ("host-a", "all", 1),
    ]

    assert not _should_enable_local_ipc_for_afd_p2p(
        [True, True, True, True],
        sub_group_ranks,
        my_sub_group_idx=0,
        local_device_keys=local_device_keys,
    )
    assert not _should_enable_local_ipc_for_afd_p2p(
        [True, True, True, True],
        sub_group_ranks,
        my_sub_group_idx=1,
        local_device_keys=local_device_keys,
    )


def test_afd_p2p_enables_local_ipc_for_distinct_local_devices():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_local_ipc_for_afd_p2p,
    )

    assert _should_enable_local_ipc_for_afd_p2p(
        [True, True],
        [[0, 1]],
        my_sub_group_idx=0,
        local_device_keys=[("host-a", "all", 0), ("host-a", "all", 1)],
    )


def test_afd_p2p_enables_local_ipc_for_distinct_physical_devices_in_different_cuda_visible_devices():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_local_ipc_for_afd_p2p,
    )

    assert _should_enable_local_ipc_for_afd_p2p(
        [True, True, True, True, True, True, True, True],
        [[0, 4], [1, 5], [2, 6], [3, 7]],
        my_sub_group_idx=0,
        local_device_keys=[
            ("host-a", "0,1,2,3", 0),
            ("host-a", "0,1,2,3", 1),
            ("host-a", "0,1,2,3", 2),
            ("host-a", "0,1,2,3", 3),
            ("host-a", "4,5,6,7", 0),
            ("host-a", "4,5,6,7", 1),
            ("host-a", "4,5,6,7", 2),
            ("host-a", "4,5,6,7", 3),
        ],
    )


def test_afd_p2p_disables_local_ipc_for_overlapping_physical_devices_in_different_cuda_visible_devices():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_local_ipc_for_afd_p2p,
    )

    assert not _should_enable_local_ipc_for_afd_p2p(
        [True, True],
        [[0, 1]],
        my_sub_group_idx=0,
        local_device_keys=[("host-a", "0,1", 0), ("host-a", "0,2", 0)],
    )


def test_afd_p2p_forces_socket_transport_when_local_ipc_disabled(monkeypatch):
    from sglang.srt.afd.connector.p2p_connector import (
        _should_force_socket_transport_for_afd_p2p,
    )

    monkeypatch.delenv("SGLANG_AFD_USER_NCCL_P2P_DISABLE", raising=False)
    monkeypatch.delenv("SGLANG_AFD_USER_NCCL_SHM_DISABLE", raising=False)

    assert _should_force_socket_transport_for_afd_p2p(
        [True, True, True, True], enable_local_ipc=False
    )
    assert not _should_force_socket_transport_for_afd_p2p(
        [True, True], enable_local_ipc=True
    )
    assert _should_force_socket_transport_for_afd_p2p(
        [True, False], enable_local_ipc=False
    )


def test_afd_p2p_forces_socket_transport_when_user_requested_it(monkeypatch):
    from sglang.srt.afd import net_utils
    from sglang.srt.afd.connector.p2p_connector import (
        _should_force_socket_transport_for_afd_p2p,
    )

    monkeypatch.setenv("SGLANG_AFD_USER_NCCL_P2P_DISABLE", "1")

    assert _should_force_socket_transport_for_afd_p2p(
        [True, True], enable_local_ipc=True
    )
    assert net_utils.user_requested_afd_socket_transport()


def test_afd_p2p_nccl_context_disables_local_ipc_when_socket_is_forced():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_nccl_local_ipc_for_afd_p2p,
    )

    assert not _should_enable_nccl_local_ipc_for_afd_p2p(
        enable_local_ipc=True, force_socket_transport=True
    )
    assert _should_enable_nccl_local_ipc_for_afd_p2p(
        enable_local_ipc=True, force_socket_transport=False
    )
    assert not _should_enable_nccl_local_ipc_for_afd_p2p(
        enable_local_ipc=False, force_socket_transport=False
    )


def test_afd_p2p_disables_local_ipc_for_remote_transport():
    from sglang.srt.afd.connector.p2p_connector import (
        _should_enable_local_ipc_for_afd_p2p,
    )

    assert not _should_enable_local_ipc_for_afd_p2p(
        [True, False],
        [[0, 1]],
        my_sub_group_idx=0,
        local_device_keys=[("host-a", "all", 0), ("host-b", "all", 0)],
    )
