from types import SimpleNamespace

import torch


def test_afd_ubatch_wrapper_runs_stages_with_per_stage_metadata():
    import sglang.srt.afd.ubatching as ubatching
    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.afd.ubatch_utils import UBatchSlice
    from sglang.srt.afd.ubatch_wrapper import (
        AFDUBatchWrapper,
        restore_afd_attn_backend_metadata,
    )

    class FakeForwardMode:
        def is_idle(self):
            return False

    class RecordingAttnBackend:
        def __init__(self):
            self.forward_metadata = None

        def init_forward_metadata(self, forward_batch):
            self.forward_metadata = f"metadata-{int(forward_batch.input_ids[0])}"

    class RecordingConnector:
        pass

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
    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 2],
        afd_reqs_start_loc=[0, 1],
        afd_stage_idx=0,
        afd_connector=RecordingConnector(),
        afd_tokens_lens=[2, 2],
        num_of_stages=2,
    )

    seen = []

    def run_stage(stage_input):
        seen.append(
            (
                ubatching.dbo_current_ubatch_id(),
                stage_input.forward_batch.attn_backend.forward_metadata,
            )
        )
        ubatching.dbo_yield()
        return stage_input.hidden_states + stage_input.stage_idx, None

    wrapper = AFDUBatchWrapper()
    merged_hidden_states, merged_residual = wrapper.run(
        hidden_states=torch.zeros((4, 3)),
        residual=None,
        positions=torch.arange(4),
        forward_batch=forward_batch,
        afd_forward_info=afd_info,
        run_stage=run_stage,
    )

    assert seen == [(0, "metadata-0"), (1, "metadata-2")]
    assert merged_residual is None
    assert torch.equal(
        merged_hidden_states,
        torch.cat([torch.zeros((2, 3)), torch.ones((2, 3))], dim=0),
    )


def test_ubatch_context_restores_forward_context_on_enter_and_yield():
    import threading

    from sglang.srt.afd.ubatching import dbo_yield, make_ubatch_contexts

    restored = []

    class ForwardContext:
        def __init__(self, idx):
            self.idx = idx

        def _afd_restore_context(self):
            restored.append(self.idx)

    ready_barrier = threading.Barrier(3)
    contexts = make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=None,
        comm_stream=None,
        forward_contexts=[ForwardContext(0), ForwardContext(1)],
        ready_barrier=ready_barrier,
    )

    def run_context(ctx):
        with ctx:
            dbo_yield()

    threads = [threading.Thread(target=run_context, args=(ctx,)) for ctx in contexts]
    for thread in threads:
        thread.start()

    ready_barrier.wait()
    contexts[0].cpu_wait_event.set()

    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    assert restored == [0, 1, 0, 1]
