"""Test FFN server entry point exists and is importable."""


def test_ffn_server_importable():
    from sglang.srt.afd.ffn_server import AFDFFNServer
    assert AFDFFNServer is not None


def test_ffn_server_main_importable():
    from sglang.srt.afd.ffn_server import main
    assert callable(main)
