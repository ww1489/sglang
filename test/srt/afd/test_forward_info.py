import pytest
import numpy as np
import torch
from sglang.srt.afd.forward_info import AFDForwardInfo


def test_afd_forward_info_creation():
    info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 64],
        afd_reqs_start_loc=[0, 4],
        afd_stage_idx=0,
        afd_connector=None,
        afd_tokens_lens=[64, 48],
        num_of_stages=2,
    )
    assert info.num_of_stages == 2
    assert info.afd_tokens_lens == [64, 48]


def test_afd_forward_info_clone():
    info = AFDForwardInfo(
        afd_tokens_start_loc=[0],
        afd_reqs_start_loc=[0],
        afd_stage_idx=0,
        afd_connector=None,
        afd_tokens_lens=[128],
        num_of_stages=1,
    )
    cloned = info.clone()
    cloned.afd_stage_idx = 1
    assert info.afd_stage_idx == 0


def _slice_tuple(s):
    return (s.start, s.stop)


def test_maybe_create_ubatch_slices_matches_vllm_padding_semantics():
    from sglang.srt.afd.ubatch_utils import maybe_create_ubatch_slices

    ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
        should_ubatch=True,
        num_scheduled_tokens=np.array([3, 2, 4], dtype=np.int32),
        num_tokens_padded=12,
        num_reqs_padded=5,
        num_ubatches=2,
    )

    assert [
        (_slice_tuple(ub.request_slice), _slice_tuple(ub.token_slice))
        for ub in ubatch_slices
    ] == [((0, 3), (0, 6)), ((2, 3), (6, 9))]
    assert [
        (_slice_tuple(ub.request_slice), _slice_tuple(ub.token_slice))
        for ub in ubatch_slices_padded
    ] == [((0, 3), (0, 6)), ((2, 5), (6, 12))]


def test_maybe_create_ubatch_slices_disabled_returns_none():
    from sglang.srt.afd.ubatch_utils import maybe_create_ubatch_slices

    assert maybe_create_ubatch_slices(
        should_ubatch=False,
        num_scheduled_tokens=np.array([1, 1], dtype=np.int32),
        num_tokens_padded=2,
        num_reqs_padded=2,
        num_ubatches=2,
    ) == (None, None)


def test_slice_forward_batch_for_ubatch_slices_token_and_request_fields():
    from types import SimpleNamespace

    from sglang.srt.afd.forward_info import AFDForwardInfo
    from sglang.srt.afd.ubatch_inputs import slice_forward_batch_for_ubatch
    from sglang.srt.afd.ubatch_utils import UBatchSlice

    afd_info = AFDForwardInfo(
        afd_tokens_start_loc=[0, 3],
        afd_reqs_start_loc=[0, 1],
        afd_stage_idx=1,
        afd_connector=None,
        afd_tokens_lens=[3, 2],
        num_of_stages=2,
    )
    batch = SimpleNamespace(
        input_ids=torch.arange(5),
        positions=torch.arange(5),
        out_cache_loc=torch.arange(10, 15),
        req_pool_indices=torch.arange(3),
        seq_lens_cpu=torch.tensor([3, 2, 4]),
        afd_forward_info=None,
    )

    child = slice_forward_batch_for_ubatch(
        batch,
        UBatchSlice(request_slice=slice(1, 3), token_slice=slice(3, 5)),
        afd_forward_info=afd_info,
    )

    assert child.input_ids.tolist() == [3, 4]
    assert child.positions.tolist() == [3, 4]
    assert child.out_cache_loc.tolist() == [13, 14]
    assert child.req_pool_indices.tolist() == [1, 2]
    assert child.seq_lens_cpu.tolist() == [2, 4]
    assert child.afd_forward_info is afd_info


def test_slice_forward_batch_for_ubatch_adjusts_split_request_metadata():
    from types import SimpleNamespace

    from sglang.srt.afd.ubatch_inputs import slice_forward_batch_for_ubatch
    from sglang.srt.afd.ubatch_utils import UBatchSlice

    batch = SimpleNamespace(
        input_ids=torch.arange(32),
        positions=torch.arange(32),
        out_cache_loc=torch.arange(100, 132),
        req_pool_indices=torch.tensor([7]),
        seq_lens=torch.tensor([32], dtype=torch.int32, device="cpu"),
        seq_lens_cpu=torch.tensor([32], dtype=torch.int32),
        extend_seq_lens=torch.tensor([32], dtype=torch.int32, device="cpu"),
        extend_prefix_lens=torch.tensor([0], dtype=torch.int32, device="cpu"),
        extend_start_loc=torch.tensor([0], dtype=torch.int32, device="cpu"),
        extend_seq_lens_cpu=[32],
        extend_prefix_lens_cpu=[0],
        extend_logprob_start_lens_cpu=[0],
        extend_num_tokens=32,
        seq_lens_sum=32,
        batch_size=1,
    )

    child = slice_forward_batch_for_ubatch(
        batch,
        UBatchSlice(request_slice=slice(0, 1), token_slice=slice(16, 32)),
    )

    assert child.input_ids.tolist() == list(range(16, 32))
    assert child.req_pool_indices.tolist() == [7]
    assert child.extend_seq_lens_cpu == [16]
    assert child.extend_prefix_lens_cpu == [16]
    assert child.seq_lens_cpu.tolist() == [32]
    assert child.extend_seq_lens.tolist() == [16]
    assert child.extend_prefix_lens.tolist() == [16]
    assert child.seq_lens.tolist() == [32]
    assert child.extend_start_loc.tolist() == [0]
    assert child.extend_num_tokens == 16
    assert child.seq_lens_sum == 32


def test_slice_forward_batch_for_ubatch_assigns_dp_padding_to_last_request():
    from types import SimpleNamespace

    from sglang.srt.afd.ubatch_inputs import slice_forward_batch_for_ubatch
    from sglang.srt.afd.ubatch_utils import UBatchSlice

    batch = SimpleNamespace(
        input_ids=torch.arange(80),
        positions=torch.arange(80),
        out_cache_loc=torch.arange(200, 280),
        req_pool_indices=torch.tensor([3, 4]),
        seq_lens=torch.tensor([32, 32], dtype=torch.int32, device="cpu"),
        seq_lens_cpu=torch.tensor([32, 32], dtype=torch.int32),
        extend_seq_lens=torch.tensor([32, 32], dtype=torch.int32, device="cpu"),
        extend_prefix_lens=torch.tensor([0, 0], dtype=torch.int32, device="cpu"),
        extend_start_loc=torch.tensor([0, 32], dtype=torch.int32, device="cpu"),
        extend_seq_lens_cpu=[32, 32],
        extend_prefix_lens_cpu=[0, 0],
        extend_logprob_start_lens_cpu=[0, 0],
        extend_num_tokens=64,
        seq_lens_sum=64,
        batch_size=2,
    )

    child = slice_forward_batch_for_ubatch(
        batch,
        UBatchSlice(request_slice=slice(1, 2), token_slice=slice(32, 80)),
    )

    assert child.input_ids.tolist() == list(range(32, 80))
    assert child.req_pool_indices.tolist() == [4]
    assert child.extend_seq_lens_cpu == [48]
    assert child.seq_lens_cpu.tolist() == [48]
    assert child.extend_seq_lens.tolist() == [48]
    assert child.seq_lens.tolist() == [48]
    assert child.extend_num_tokens == 48
    assert child.seq_lens_sum == 48


def test_prepare_afd_forward_info_builds_multi_stage_dp_metadata():
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner import ModelRunner

    class FakeForwardMode:
        def is_decode(self):
            return False

        def is_extend(self):
            return True

        def is_idle(self):
            return False

    class FakeConnector:
        world_rank = 2

        def __init__(self):
            self.updated_dp_metadata_list = None
            self.sent_dp_metadata_list = None

        def update_state_from_dp_metadata(self, dp_metadata_list, **kwargs):
            self.updated_dp_metadata_list = dp_metadata_list

        def _is_attn_top_min_size_rank(self, world_rank):
            return True

        def send_dp_metadata_list(self, dp_metadata_list, **kwargs):
            self.sent_dp_metadata_list = dp_metadata_list

    connector = FakeConnector()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            dp_size=2,
            afd_config=SimpleNamespace(
                num_afd_stages=3,
                afd_ubatch_prefill_token_threshold=0,
            ),
        ),
        dp_rank=0,
        afd_connector=connector,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(9),
        forward_mode=FakeForwardMode(),
        extend_seq_lens_cpu=[3, 2, 4],
        batch_size=3,
        global_num_tokens_cpu=[torch.tensor(9), torch.tensor(6)],
        sampling_info=None,
    )

    ModelRunner._prepare_afd_forward_info(runner, forward_batch)

    assert forward_batch.afd_forward_info.num_of_stages == 3
    assert forward_batch.afd_forward_info.afd_tokens_start_loc == [0, 3, 6]
    assert forward_batch.afd_forward_info.afd_reqs_start_loc == [0, 1, 2]
    assert forward_batch.afd_forward_info.afd_tokens_lens == [3, 3, 3]
    assert [
        meta.num_tokens_across_dp_cpu.tolist()
        for meta in connector.updated_dp_metadata_list.values()
    ] == [[3, 3], [3, 3], [3, 3]]
    assert connector.sent_dp_metadata_list is connector.updated_dp_metadata_list


def test_prepare_afd_forward_info_assigns_dp_padding_to_last_scheduled_request():
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner import ModelRunner

    class FakeForwardMode:
        def is_decode(self):
            return False

        def is_extend(self):
            return True

        def is_idle(self):
            return False

    class FakeConnector:
        world_rank = 0

        def __init__(self):
            self.updated_dp_metadata_list = None

        def update_state_from_dp_metadata(self, dp_metadata_list, **kwargs):
            self.updated_dp_metadata_list = dp_metadata_list

        def _is_attn_top_min_size_rank(self, world_rank):
            return False

    connector = FakeConnector()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            dp_size=2,
            afd_config=SimpleNamespace(
                num_afd_stages=2,
                afd_ubatch_prefill_token_threshold=0,
            ),
        ),
        dp_rank=1,
        afd_connector=connector,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(80),
        forward_mode=FakeForwardMode(),
        extend_seq_lens_cpu=[32, 32],
        batch_size=2,
        global_num_tokens_cpu=[torch.tensor(80), torch.tensor(80)],
        sampling_info=None,
    )

    ModelRunner._prepare_afd_forward_info(runner, forward_batch)

    assert forward_batch.afd_forward_info.afd_tokens_start_loc == [0, 40]
    assert forward_batch.afd_forward_info.afd_tokens_lens == [40, 40]
    assert [
        (
            ubatch.request_slice.start,
            ubatch.request_slice.stop,
            ubatch.token_slice.start,
            ubatch.token_slice.stop,
        )
        for ubatch in forward_batch.afd_ubatch_slices_padded
    ] == [(0, 2, 0, 40), (1, 2, 40, 80)]


def test_prepare_afd_forward_info_does_not_treat_extend_tokens_as_decode_requests():
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner import ModelRunner

    class FakeForwardMode:
        def is_decode(self):
            return False

        def is_extend(self):
            return True

        def is_idle(self):
            return False

    class FakeConnector:
        world_rank = 0

        def __init__(self):
            self.updated_dp_metadata_list = None

        def update_state_from_dp_metadata(self, dp_metadata_list, **kwargs):
            self.updated_dp_metadata_list = dp_metadata_list

        def _is_attn_top_min_size_rank(self, world_rank):
            return False

    connector = FakeConnector()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            dp_size=2,
            afd_config=SimpleNamespace(
                num_afd_stages=2,
                afd_ubatch_prefill_token_threshold=0,
            ),
        ),
        dp_rank=0,
        afd_connector=connector,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(31),
        forward_mode=FakeForwardMode(),
        batch_size=31,
        global_num_tokens_cpu=[torch.tensor(31), torch.tensor(31)],
        sampling_info=None,
    )

    ModelRunner._prepare_afd_forward_info(runner, forward_batch)

    assert forward_batch.afd_forward_info.afd_tokens_start_loc == [0, 15]
    assert forward_batch.afd_forward_info.afd_reqs_start_loc == [0, 0]
    assert forward_batch.afd_forward_info.afd_tokens_lens == [15, 16]


def test_prepare_afd_forward_info_keeps_local_decode_stage_lengths_with_global_dp_counts():
    from types import SimpleNamespace

    from sglang.srt.model_executor.model_runner import ModelRunner

    class FakeForwardMode:
        def is_decode(self):
            return True

        def is_extend(self):
            return False

        def is_idle(self):
            return False

    class FakeConnector:
        world_rank = 0

        def __init__(self):
            self.updated_dp_metadata_list = None

        def update_state_from_dp_metadata(self, dp_metadata_list, **kwargs):
            self.updated_dp_metadata_list = dp_metadata_list

        def _is_attn_top_min_size_rank(self, world_rank):
            return False

    connector = FakeConnector()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            dp_size=2,
            afd_config=SimpleNamespace(
                num_afd_stages=2,
                afd_ubatch_decode_token_threshold=0,
            ),
        ),
        dp_rank=0,
        afd_connector=connector,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(8),
        forward_mode=FakeForwardMode(),
        batch_size=8,
        global_num_tokens_cpu=[torch.tensor(8), torch.tensor(8)],
        sampling_info=None,
    )

    ModelRunner._prepare_afd_forward_info(runner, forward_batch)

    assert forward_batch.afd_forward_info.afd_tokens_start_loc == [0, 4]
    assert forward_batch.afd_forward_info.afd_tokens_lens == [4, 4]
    assert [
        meta.num_tokens_across_dp_cpu.tolist()
        for meta in connector.updated_dp_metadata_list.values()
    ] == [[4, 4], [4, 4]]


def test_prepare_afd_forward_info_does_not_ubatch_small_decode_by_default():
    from types import SimpleNamespace

    from sglang.srt.afd.afd_config import AFDConfig
    from sglang.srt.model_executor.model_runner import ModelRunner

    class FakeForwardMode:
        def is_decode(self):
            return True

        def is_extend(self):
            return False

        def is_idle(self):
            return False

    class FakeConnector:
        world_rank = 0

        def __init__(self):
            self.updated_dp_metadata_list = None

        def update_state_from_dp_metadata(self, dp_metadata_list, **kwargs):
            self.updated_dp_metadata_list = dp_metadata_list

        def _is_attn_top_min_size_rank(self, world_rank):
            return False

    connector = FakeConnector()
    runner = SimpleNamespace(
        server_args=SimpleNamespace(
            dp_size=2,
            afd_config=AFDConfig(num_afd_stages=2),
        ),
        dp_rank=0,
        afd_connector=connector,
    )
    forward_batch = SimpleNamespace(
        input_ids=torch.arange(1),
        forward_mode=FakeForwardMode(),
        batch_size=1,
        global_num_tokens_cpu=[torch.tensor(1), torch.tensor(1)],
        sampling_info=None,
    )

    ModelRunner._prepare_afd_forward_info(runner, forward_batch)

    assert forward_batch.afd_forward_info.num_of_stages == 1
    assert forward_batch.afd_forward_info.afd_tokens_start_loc == [0]
    assert forward_batch.afd_forward_info.afd_tokens_lens == [1]
    assert [
        meta.num_tokens_across_dp_cpu.tolist()
        for meta in connector.updated_dp_metadata_list.values()
    ] == [[1, 1]]
