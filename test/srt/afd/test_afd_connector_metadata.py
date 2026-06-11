import pytest
import torch
from sglang.srt.afd.connector.metadata import AFDConnectorMetadata


def test_create_attention_metadata():
    meta = AFDConnectorMetadata.create_attention_metadata(
        layer_idx=0,
        stage_idx=0,
        seq_len=128,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    assert meta.layer_idx == 0
    assert meta.stage_idx == 0
    assert meta.total_tokens == 128
    assert meta.is_single_sequence


def test_create_ffn_metadata():
    meta = AFDConnectorMetadata.create_ffn_metadata(
        layer_idx=1,
        stage_idx=0,
        seq_lens=[64, 32, 16],
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    assert meta.total_tokens == 112
    assert meta.num_sequences == 3
    assert meta.is_multi_sequence


def test_get_split_indices():
    meta = AFDConnectorMetadata.create_ffn_metadata(
        layer_idx=0,
        stage_idx=0,
        seq_lens=[64, 32, 16],
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    assert meta.get_split_indices() == [64, 96]


def test_validate_tensor_shape():
    meta = AFDConnectorMetadata.create_attention_metadata(
        layer_idx=0,
        stage_idx=0,
        seq_len=128,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )
    assert meta.validate_tensor_shape((128, 4096))
    assert not meta.validate_tensor_shape((64, 4096))


def test_empty_seq_lens_raises():
    with pytest.raises(ValueError):
        AFDConnectorMetadata(
            layer_idx=0,
            stage_idx=0,
            seq_lens=[],
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )


def test_zero_seq_len_is_valid_for_idle_afd_rank():
    meta = AFDConnectorMetadata.create_attention_metadata(
        layer_idx=0,
        stage_idx=0,
        seq_len=0,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
    )

    assert meta.total_tokens == 0
    assert meta.validate_tensor_shape((0, 4096))


def test_negative_seq_len_raises():
    with pytest.raises(ValueError, match="non-negative"):
        AFDConnectorMetadata(
            layer_idx=0,
            stage_idx=0,
            seq_lens=[-1],
            dtype=torch.bfloat16,
            device=torch.device("cpu"),
        )
