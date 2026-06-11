"""Test that the Qwen3MoE model has the required AFD methods."""


def test_forward_with_afd_method_exists():
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    assert hasattr(Qwen3MoeModel, "forward_with_afd")


def test_compute_ffn_output_on_causal_lm():
    from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM

    assert hasattr(Qwen3MoeForCausalLM, "compute_ffn_output")


def test_compute_ffn_output_on_decoder_layer():
    from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer

    assert hasattr(Qwen3MoeDecoderLayer, "compute_ffn_output")


def test_compute_ffn_output_on_model():
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    assert hasattr(Qwen3MoeModel, "compute_ffn_output")


def test_afd_attention_decoder_layer_uses_mlp_proxy(monkeypatch):
    from types import SimpleNamespace

    import torch
    from torch import nn

    from sglang.srt.afd.afd_model import AFDProxyMLP
    from sglang.srt.afd.afd_type import AFDRole
    from sglang.srt.managers.schedule_batch import global_server_args_dict
    import sglang.srt.models.qwen3_moe as qwen3_moe

    class DummyAttention(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, positions, hidden_states, forward_batch):
            return hidden_states

    class DummyLayerCommunicator(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class ExplodingMoEBlock(nn.Module):
        def __init__(self, *args, **kwargs):
            raise AssertionError("AFD attention should not construct real MoE block")

    config = SimpleNamespace(
        hidden_size=4096,
        num_attention_heads=64,
        num_key_value_heads=4,
        num_hidden_layers=1,
        rms_norm_eps=1e-6,
        attention_bias=False,
        num_experts=128,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        moe_intermediate_size=1536,
    )

    old_role = global_server_args_dict.get("afd_role")
    try:
        global_server_args_dict["afd_role"] = AFDRole.AFD_ROLE_ATTN
        monkeypatch.setattr(qwen3_moe, "Qwen3MoeAttention", DummyAttention)
        monkeypatch.setattr(qwen3_moe, "LayerCommunicator", DummyLayerCommunicator)
        monkeypatch.setattr(qwen3_moe, "Qwen3MoeSparseMoeBlock", ExplodingMoEBlock)
        monkeypatch.setattr(qwen3_moe, "get_attention_tp_size", lambda: 1)
        monkeypatch.setattr(qwen3_moe, "get_attention_tp_rank", lambda: 0)

        layer = qwen3_moe.Qwen3MoeDecoderLayer(
            config=config,
            layer_id=0,
            quant_config=None,
        )

        assert isinstance(layer.mlp, AFDProxyMLP)
    finally:
        global_server_args_dict["afd_role"] = old_role


def test_forward_with_afd_sends_and_receives_only_current_stage(monkeypatch):
    import torch

    import sglang.srt.afd.forward_info as afd_fi
    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    class DummyLayerCommunicator:
        def postprocess_layer(self, ffn_output, residual, forward_batch):
            return ffn_output, residual

    class DummyLayer:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.layer_communicator = DummyLayerCommunicator()

        def forward_attn_only(self, positions, hidden_states, forward_batch, residual):
            return hidden_states + (self.layer_id + 1), residual

    class RecordingConnector:
        def __init__(self):
            self.sent = []
            self.recv_stages = []
            self.a2e_pynccl = None
            self.e2a_pynccl = None

        def send_attn_output(self, hidden_states, metadata):
            self.sent.append(
                (metadata.layer_idx, metadata.stage_idx, hidden_states.shape[0])
            )

        def recv_ffn_output(self, ref_tensor=None, handle=None):
            stage_idx = afd_fi._current_afd_stage_idx
            self.recv_stages.append(stage_idx)
            return torch.full_like(ref_tensor, float(stage_idx + 10))

    model = object.__new__(Qwen3MoeModel)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [DummyLayer(0), DummyLayer(1)]

    connector = RecordingConnector()
    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 3],
        afd_reqs_start_loc=[0, 1],
        afd_stage_idx=1,
        afd_connector=connector,
        afd_tokens_lens=[3, 2],
        num_of_stages=2,
    )

    hidden_states = torch.zeros((5, 4))
    positions = torch.arange(5)

    model.forward_with_afd(
        hidden_states=hidden_states,
        residual=None,
        positions=positions,
        forward_batch=object(),
        afd_forward_info=afd_info,
    )

    assert connector.sent == [(0, 1, 5), (1, 1, 5)]
    assert connector.recv_stages == [1, 1]


def test_forward_with_afd_drives_all_stages_in_vllm_layer_order(monkeypatch):
    from types import SimpleNamespace

    import torch

    import sglang.srt.afd.forward_info as afd_fi
    import sglang.srt.afd.ubatching as ubatching
    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.afd.ubatch_utils import UBatchSlice
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    class DummyLayerCommunicator:
        def postprocess_layer(self, ffn_output, residual, forward_batch):
            return ffn_output, residual

    class DummyLayer:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.layer_communicator = DummyLayerCommunicator()

        def forward_attn_only(self, positions, hidden_states, forward_batch, residual):
            return hidden_states + (self.layer_id + 1), residual

    class RecordingConnector:
        def __init__(self):
            self.sent = []
            self.recv_stages = []
            self.send_stream_states = []
            self.recv_stream_states = []
            self.a2e_pynccl = None
            self.e2a_pynccl = None

        def send_attn_output(self, hidden_states, metadata):
            self.send_stream_states.append(stream_state["current"])
            self.sent.append(
                (metadata.layer_idx, metadata.stage_idx, hidden_states.shape[0])
            )

        def recv_ffn_output(self, ref_tensor=None, handle=None):
            self.recv_stream_states.append(stream_state["current"])
            stage_idx = afd_fi._current_afd_stage_idx
            self.recv_stages.append(stage_idx)
            return torch.full_like(ref_tensor, float(stage_idx + 10))

    model = object.__new__(Qwen3MoeModel)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [DummyLayer(0), DummyLayer(1)]

    connector = RecordingConnector()
    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 3],
        afd_reqs_start_loc=[0, 1],
        afd_stage_idx=0,
        afd_connector=connector,
        afd_tokens_lens=[3, 2],
        num_of_stages=2,
    )

    hidden_states = torch.zeros((5, 4))
    positions = torch.arange(5)
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(5),
        positions=positions,
        req_pool_indices=torch.tensor([0, 1]),
        afd_ubatch_slices_padded=[
            UBatchSlice(slice(0, 1), slice(0, 3)),
            UBatchSlice(slice(1, 2), slice(3, 5)),
        ],
    )
    yield_stages = []
    stream_state = {"current": "compute"}

    def switch_to_comm_sync():
        stream_state["current"] = "comm"

    def switch_to_compute_sync():
        stream_state["current"] = "compute"

    def yield_and_switch_to_compute():
        yield_stages.append(ubatching.dbo_current_ubatch_id())
        ubatching.dbo_yield()
        stream_state["current"] = "compute"

    monkeypatch.setattr(ubatching, "dbo_switch_to_comm_sync", switch_to_comm_sync)
    monkeypatch.setattr(ubatching, "dbo_switch_to_compute_sync", switch_to_compute_sync)
    monkeypatch.setattr(
        ubatching,
        "dbo_yield_and_switch_from_comm_to_compute",
        yield_and_switch_to_compute,
    )

    model.forward_with_afd(
        hidden_states=hidden_states,
        residual=None,
        positions=positions,
        forward_batch=forward_batch,
        afd_forward_info=afd_info,
    )

    assert connector.sent == [(0, 0, 3), (0, 1, 2), (1, 0, 3), (1, 1, 2)]
    assert connector.recv_stages == [0, 1, 0, 1]
    assert yield_stages == [0, 1, 0, 1]
    assert connector.send_stream_states == ["comm", "comm", "comm", "comm"]
    assert connector.recv_stream_states == ["comm", "comm", "comm", "comm"]


def test_forward_with_afd_does_not_reinit_attention_metadata_for_idle_child():
    from types import SimpleNamespace

    import torch

    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    class IdleForwardMode:
        def is_idle(self):
            return True

    class ExplodingAttnBackend:
        def init_forward_metadata(self, forward_batch):
            raise AssertionError(
                "idle AFD child should not initialize attention metadata"
            )

    class DummyLayerCommunicator:
        def postprocess_layer(self, ffn_output, residual, forward_batch):
            return ffn_output, residual

    class DummyLayer:
        def __init__(self, layer_id):
            self.layer_id = layer_id
            self.layer_communicator = DummyLayerCommunicator()

        def forward_attn_only(self, positions, hidden_states, forward_batch, residual):
            return hidden_states + (self.layer_id + 1), residual

    class RecordingConnector:
        a2e_pynccl = None
        e2a_pynccl = None

        def __init__(self):
            self.sent = []

        def send_attn_output(self, hidden_states, metadata):
            self.sent.append((metadata.stage_idx, hidden_states.shape[0]))

        def recv_ffn_output(self, ref_tensor=None, handle=None):
            return torch.zeros_like(ref_tensor)

    model = object.__new__(Qwen3MoeModel)
    model.start_layer = 0
    model.end_layer = 1
    model.layers = [DummyLayer(0)]

    connector = RecordingConnector()
    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 16],
        afd_reqs_start_loc=[0, 0],
        afd_stage_idx=0,
        afd_connector=connector,
        afd_tokens_lens=[16, 16],
        num_of_stages=2,
    )
    forward_batch = SimpleNamespace(
        forward_mode=IdleForwardMode(),
        attn_backend=ExplodingAttnBackend(),
    )

    model.forward_with_afd(
        hidden_states=torch.zeros((32, 4)),
        residual=None,
        positions=torch.arange(32),
        forward_batch=forward_batch,
        afd_forward_info=afd_info,
    )

    assert connector.sent == [(0, 16), (1, 16)]


def test_forward_with_afd_restores_per_stage_attention_metadata(monkeypatch):
    from types import SimpleNamespace

    import torch

    import sglang.srt.afd.ubatching as ubatching
    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.afd.ubatch_utils import UBatchSlice
    from sglang.srt.models.qwen3_moe import Qwen3MoeModel

    class FakeForwardMode:
        def is_idle(self):
            return False

    class RecordingAttnBackend:
        def __init__(self):
            self.forward_metadata = None

        def init_forward_metadata(self, forward_batch):
            stage_id = int(forward_batch.input_ids[0].item())
            self.forward_metadata = f"metadata-{stage_id}"

    class DummyLayerCommunicator:
        def postprocess_layer(self, ffn_output, residual, forward_batch):
            return ffn_output, residual

    class DummyLayer:
        def __init__(self, layer_id, seen_metadata):
            self.layer_id = layer_id
            self.layer_communicator = DummyLayerCommunicator()
            self.seen_metadata = seen_metadata

        def forward_attn_only(self, positions, hidden_states, forward_batch, residual):
            self.seen_metadata.append(
                (
                    self.layer_id,
                    ubatching.dbo_current_ubatch_id(),
                    forward_batch.attn_backend.forward_metadata,
                )
            )
            return hidden_states + (self.layer_id + 1), residual

    class RecordingConnector:
        a2e_pynccl = None
        e2a_pynccl = None

        def send_attn_output(self, hidden_states, metadata):
            pass

        def recv_ffn_output(self, ref_tensor=None, handle=None):
            return torch.zeros_like(ref_tensor)

    def record_yield(tensor):
        ubatching.dbo_yield()
        return tensor

    monkeypatch.setattr(ubatching, "apply_dbo_yield", record_yield)

    seen_metadata = []
    model = object.__new__(Qwen3MoeModel)
    model.start_layer = 0
    model.end_layer = 2
    model.layers = [DummyLayer(0, seen_metadata), DummyLayer(1, seen_metadata)]

    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 2],
        afd_reqs_start_loc=[0, 1],
        afd_stage_idx=0,
        afd_connector=RecordingConnector(),
        afd_tokens_lens=[2, 2],
        num_of_stages=2,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(4),
        positions=torch.arange(4),
        req_pool_indices=torch.tensor([0, 1]),
        afd_ubatch_slices_padded=[
            UBatchSlice(slice(0, 1), slice(0, 2)),
            UBatchSlice(slice(1, 2), slice(2, 4)),
        ],
        forward_mode=FakeForwardMode(),
        attn_backend=RecordingAttnBackend(),
    )

    model.forward_with_afd(
        hidden_states=torch.zeros((4, 4)),
        residual=None,
        positions=torch.arange(4),
        forward_batch=forward_batch,
        afd_forward_info=afd_info,
    )

    assert seen_metadata == [
        (0, 0, "metadata-0"),
        (0, 1, "metadata-2"),
        (1, 0, "metadata-0"),
        (1, 1, "metadata-2"),
    ]
