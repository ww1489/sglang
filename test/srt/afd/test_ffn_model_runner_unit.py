"""Unit tests for FFNModelRunner class interface (no GPU required)."""


def test_ffn_model_runner_class_exists():
    from sglang.srt.afd.ffn_model_runner import FFNModelRunner
    assert FFNModelRunner is not None


def test_make_graph_key():
    """Test the static method for creating CUDA graph lookup keys."""
    from sglang.srt.afd.ffn_model_runner import FFNModelRunner
    import torch

    # Simulate dp_metadata_list structure
    class FakeDPMeta:
        def __init__(self, tokens):
            self.num_tokens_across_dp_cpu = torch.tensor(tokens)

    dp_metadata_list = {
        0: FakeDPMeta([128]),
        1: FakeDPMeta([64]),
    }
    key = FFNModelRunner._make_graph_key(dp_metadata_list)
    assert isinstance(key, tuple)
    assert key == ((0, (128,)), (1, (64,)))
