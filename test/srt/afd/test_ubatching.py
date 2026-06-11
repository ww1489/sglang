import logging
import threading


def test_ubatch_context_ping_pong_yield_enables_dbo(caplog):
    from sglang.srt.afd.ubatching import (
        dbo_current_ubatch_id,
        dbo_enabled,
        dbo_yield,
        make_ubatch_contexts,
    )

    caplog.set_level(logging.DEBUG)
    ready_barrier = threading.Barrier(3)
    contexts = make_ubatch_contexts(
        num_micro_batches=2,
        compute_stream=None,
        comm_stream=None,
        forward_contexts=[object(), object()],
        ready_barrier=ready_barrier,
    )
    events = []

    def run_context(ctx):
        with ctx:
            events.append(("enter", dbo_current_ubatch_id(), dbo_enabled()))
            dbo_yield()
            events.append(("after_yield", dbo_current_ubatch_id(), dbo_enabled()))

    threads = [threading.Thread(target=run_context, args=(ctx,)) for ctx in contexts]
    for thread in threads:
        thread.start()

    ready_barrier.wait()
    contexts[0].cpu_wait_event.set()

    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()

    assert events == [
        ("enter", 0, True),
        ("enter", 1, True),
        ("after_yield", 0, True),
        ("after_yield", 1, True),
    ]
    assert "[AFD-PHASE2] ubatch yield" in caplog.text
