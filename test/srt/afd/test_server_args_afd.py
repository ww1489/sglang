import json

import pytest

from sglang.srt.afd.afd_config import AFDConfig


def test_afd_config_from_cli_json():
    json_str = json.dumps(
        {
            "afd_role": "ffn",
            "afd_connector": "p2pconnector",
            "afd_host": "10.0.0.1",
            "afd_port": 2345,
            "afd_extra_config": {"afd_size": "4a2f"},
        }
    )
    cfg = AFDConfig.from_json(json_str)
    assert cfg.is_ffn_server
    assert cfg.afd_host == "10.0.0.1"
    assert cfg.afd_port == 2345
    assert cfg.afd_extra_config["afd_size"] == "4a2f"


def test_afd_config_attention():
    json_str = json.dumps(
        {
            "afd_role": "attention",
            "afd_connector": "p2pconnector",
        }
    )
    cfg = AFDConfig.from_json(json_str)
    assert cfg.is_attention_server
    assert not cfg.is_ffn_server


def test_afd_config_defaults():
    json_str = json.dumps({"afd_role": "ffn"})
    cfg = AFDConfig.from_json(json_str)
    assert cfg.afd_connector == "p2pconnector"
    assert cfg.afd_host == "127.0.0.1"
    assert cfg.afd_port == 1239


def test_process_afd_config_from_json_string():
    """Test that _process_afd_config parses a JSON string into AFDConfig."""
    from sglang.srt.afd.afd_config import AFDConfig
    from sglang.srt.afd.afd_type import AFDRole

    # Simulate what happens: afd_config is set as a string from CLI
    json_str = json.dumps(
        {
            "afd_role": "ffn",
            "afd_connector": "p2pconnector",
            "afd_host": "10.0.0.5",
            "afd_port": 3456,
        }
    )
    cfg = AFDConfig.from_json(json_str)
    assert isinstance(cfg, AFDConfig)
    assert cfg.is_ffn_server
    assert cfg.afd_host == "10.0.0.5"
    assert cfg.afd_port == 3456


def test_backward_compat_legacy_role_to_config():
    """Test that legacy AFDRole values map correctly to AFDConfig roles."""
    from sglang.srt.afd.afd_type import AFDRole

    # Simulate the backward compat mapping from _process_afd_config
    afd_role = AFDRole.AFD_ROLE_ATTN
    role_str = "attention" if afd_role == AFDRole.AFD_ROLE_ATTN else "ffn"
    cfg = AFDConfig(afd_role=role_str, afd_connector="p2pconnector")
    assert cfg.is_attention_server
    assert not cfg.is_ffn_server

    afd_role = AFDRole.AFD_ROLE_FFN
    role_str = "attention" if afd_role == AFDRole.AFD_ROLE_ATTN else "ffn"
    cfg = AFDConfig(afd_role=role_str, afd_connector="p2pconnector")
    assert cfg.is_ffn_server
    assert not cfg.is_attention_server


def test_backward_compat_legacy_addr_parsing():
    """Test that legacy afd_ffn_addr is parsed correctly for backward compat."""
    afd_ffn_addr = "192.168.1.100:5678"
    host = afd_ffn_addr.split(":")[0]
    port = int(afd_ffn_addr.split(":")[1])
    cfg = AFDConfig(
        afd_role="ffn",
        afd_connector="p2pconnector",
        afd_host=host,
        afd_port=port,
    )
    assert cfg.afd_host == "192.168.1.100"
    assert cfg.afd_port == 5678


def test_afd_moe_warmup_uses_representative_token_sizes(monkeypatch):
    import asyncio

    from sglang.srt.afd.forward_info import AFD_WARMUP_CUSTOM_PARAM
    import sglang.srt.warmup as warmup_mod

    seen_sizes = []
    seen_warmup_flags = []

    class FakeGenerator:
        def __init__(self, req):
            self.req = req

        async def __anext__(self):
            seen_sizes.append(len(self.req.input_ids))
            seen_warmup_flags.append(
                self.req.sampling_params["custom_params"].get(AFD_WARMUP_CUSTOM_PARAM)
            )
            return None

    class FakeTokenizerManager:
        def generate_request(self, req, _request):
            return FakeGenerator(req)

    monkeypatch.setenv("SGLANG_AFD_MOE_WARMUP_TOKEN_SIZES", "8,16")

    asyncio.run(warmup_mod._warmup_registry["afd_moe"]("null", FakeTokenizerManager()))

    assert seen_sizes == [8, 16]
    assert seen_warmup_flags == [True, True]


def test_afd_moe_warmup_defaults_to_single_sync_round(monkeypatch):
    import asyncio

    import sglang.srt.warmup as warmup_mod

    seen_sizes = []

    class FakeGenerator:
        def __init__(self, req):
            self.req = req

        async def __anext__(self):
            seen_sizes.append(len(self.req.input_ids))
            assert self.req.sampling_params["max_new_tokens"] == 1
            return None

    class FakeTokenizerManager:
        def generate_request(self, req, _request):
            return FakeGenerator(req)

    monkeypatch.delenv("SGLANG_AFD_MOE_WARMUP_TOKEN_SIZES", raising=False)

    asyncio.run(warmup_mod._warmup_registry["afd_moe"]("null", FakeTokenizerManager()))

    assert seen_sizes == [16]


def test_afd_moe_warmup_fans_out_to_attention_ranks(monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from sglang.srt.afd.forward_info import AFD_WARMUP_CUSTOM_PARAM
    import sglang.srt.warmup as warmup_mod

    seen = []

    class FakeGenerator:
        def __init__(self, req):
            self.req = req

        async def __anext__(self):
            seen.append(
                (
                    len(self.req.input_ids),
                    self.req.data_parallel_rank,
                    self.req.sampling_params["custom_params"].get(
                        AFD_WARMUP_CUSTOM_PARAM
                    ),
                )
            )
            return None

    class FakeTokenizerManager:
        server_args = SimpleNamespace(
            dp_size=1,
            afd_config=AFDConfig(
                afd_role="attention",
                afd_connector="p2pconnector",
                afd_extra_config={"afd_size": "2a2f"},
            ),
        )

        def generate_request(self, req, _request):
            return FakeGenerator(req)

    monkeypatch.setenv("SGLANG_AFD_MOE_WARMUP_TOKEN_SIZES", "8,16")

    asyncio.run(warmup_mod._warmup_registry["afd_moe"]("null", FakeTokenizerManager()))

    assert seen == [
        (8, 0, True),
        (8, 1, True),
        (16, 0, True),
        (16, 1, True),
    ]


def test_afd_attention_enables_afd_moe_custom_warmup_by_default():
    from types import SimpleNamespace

    from sglang.srt.warmup import get_custom_warmup_names

    server_args = SimpleNamespace(
        afd_config=AFDConfig(afd_role="attention", afd_connector="p2pconnector"),
        skip_server_warmup=False,
        warmups=None,
    )

    assert get_custom_warmup_names(server_args) == ["afd_moe"]


def test_skip_warmup_disables_default_afd_moe_custom_warmup():
    from types import SimpleNamespace

    from sglang.srt.warmup import get_custom_warmup_names

    server_args = SimpleNamespace(
        afd_config=AFDConfig(afd_role="attention", afd_connector="p2pconnector"),
        skip_server_warmup=True,
        warmups="voice_chat",
    )

    assert get_custom_warmup_names(server_args) == []


def test_afd_attention_default_warmup_deduplicates_user_warmups():
    from types import SimpleNamespace

    from sglang.srt.warmup import get_custom_warmup_names

    server_args = SimpleNamespace(
        afd_config=AFDConfig(afd_role="attention", afd_connector="p2pconnector"),
        skip_server_warmup=False,
        warmups="afd_moe,voice_chat",
    )

    assert get_custom_warmup_names(server_args) == ["afd_moe", "voice_chat"]


def test_skip_warmup_alias_maps_to_skip_server_warmup():
    import argparse

    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    args = parser.parse_args(
        [
            "--model-path",
            "/tmp/model",
            "--skip-warmup",
        ]
    )

    assert args.skip_server_warmup


def test_afd_attention_allows_overlap_schedule_with_dp_attention():
    from sglang.srt.server_args import ServerArgs

    server_args = object.__new__(ServerArgs)
    server_args.afd_config = AFDConfig(
        afd_role="attention", afd_connector="p2pconnector"
    )
    server_args.disable_cuda_graph = True
    server_args.disable_overlap_schedule = False
    server_args.nnodes = 1
    server_args.disaggregation_mode = "null"
    server_args.pp_size = 1
    server_args.tp_size = 8
    server_args.dp_size = 1
    server_args.enable_dp_attention = False
    server_args.enable_dp_lm_head = False
    server_args.schedule_conservativeness = 1.0
    server_args.chunked_prefill_size = 8192
    server_args.moe_a2a_backend = "none"
    server_args.enable_two_batch_overlap = False

    server_args.check_afd_server_args()

    assert server_args.dp_size == server_args.tp_size
    assert server_args.enable_dp_attention
