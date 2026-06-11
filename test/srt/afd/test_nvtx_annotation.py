import torch
from torch import nn


def test_global_forward_nvtx_annotation_wraps_sglang_model_and_layer_classes(
    monkeypatch,
):
    from sglang.srt.afd.nvtx_annotation import install_sglang_forward_nvtx_annotation

    events = []

    class FakeRecordFunction:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(("record_enter", self.name))

        def __exit__(self, exc_type, exc_val, exc_tb):
            events.append(("record_exit", self.name))

    class FakeNvtxRange:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            events.append(("nvtx_enter", self.name))

        def __exit__(self, exc_type, exc_val, exc_tb):
            events.append(("nvtx_exit", self.name))

    class TargetLayer(nn.Module):
        def forward(self, x):
            events.append(("forward", "target"))
            return x + 1

    class TargetModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = TargetLayer()

        def forward(self, x):
            events.append(("forward", "model"))
            return self.layer(x)

    class OtherLayer(nn.Module):
        def forward(self, x):
            events.append(("forward", "other"))
            return x + 1

    TargetLayer.__module__ = "sglang.srt.layers.fake_nvtx_test"
    TargetModel.__module__ = "sglang.srt.models.fake_nvtx_test"
    OtherLayer.__module__ = "other_package.fake_nvtx_test"

    monkeypatch.setattr(torch.profiler, "record_function", FakeRecordFunction)
    monkeypatch.setattr(torch.cuda.nvtx, "range", FakeNvtxRange)

    model = TargetModel()
    other = OtherLayer()

    installed = install_sglang_forward_nvtx_annotation(model, enabled=True)

    assert installed == 2
    assert model(torch.tensor(1)).item() == 2
    assert other(torch.tensor(1)).item() == 2
    assert ("record_enter", "TargetModel.forward") in events
    assert ("nvtx_enter", "TargetModel.forward") in events
    assert ("record_enter", "TargetLayer.forward") in events
    assert ("nvtx_enter", "TargetLayer.forward") in events
    assert ("record_enter", "OtherLayer.forward") not in events
    assert ("nvtx_enter", "OtherLayer.forward") not in events


def test_global_forward_nvtx_annotation_does_not_wrap_when_disabled():
    from sglang.srt.afd.nvtx_annotation import install_sglang_forward_nvtx_annotation

    class TargetLayer(nn.Module):
        def forward(self, x):
            return x + 1

    TargetLayer.__module__ = "sglang.srt.layers.fake_disabled_nvtx_test"
    model = TargetLayer()

    assert install_sglang_forward_nvtx_annotation(model, enabled=False) == 0
    assert not getattr(TargetLayer.forward, "__sglang_nvtx_annotated__", False)
