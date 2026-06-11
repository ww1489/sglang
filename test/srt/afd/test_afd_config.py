import json
import pytest
from sglang.srt.afd.afd_config import AFDConfig


def test_default_config():
    cfg = AFDConfig()
    assert cfg.afd_role == "attention"
    assert cfg.afd_connector == "p2pconnector"
    assert cfg.afd_host == "127.0.0.1"
    assert cfg.afd_port == 1239
    assert cfg.num_afd_stages == 2
    assert cfg.enable_afd_ubatching
    assert cfg.afd_ubatch_decode_token_threshold == 2
    assert cfg.afd_ubatch_prefill_token_threshold == 12


def test_ffn_role():
    cfg = AFDConfig(afd_role="ffn")
    assert cfg.is_ffn_server
    assert not cfg.is_attention_server


def test_attention_role():
    cfg = AFDConfig(afd_role="attention")
    assert cfg.is_attention_server
    assert not cfg.is_ffn_server


def test_from_json_string():
    json_str = '{"afd_role": "ffn", "afd_connector": "p2pconnector", "afd_host": "10.0.0.1", "afd_port": 2345}'
    cfg = AFDConfig.from_json(json_str)
    assert cfg.afd_role == "ffn"
    assert cfg.afd_connector == "p2pconnector"
    assert cfg.afd_host == "10.0.0.1"
    assert cfg.afd_port == 2345


def test_extra_config():
    cfg = AFDConfig(afd_extra_config={"afd_size": "4a2f"})
    assert cfg.afd_extra_config["afd_size"] == "4a2f"


def test_invalid_role():
    with pytest.raises(ValueError):
        AFDConfig(afd_role="invalid")
