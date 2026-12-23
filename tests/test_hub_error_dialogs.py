"""Hub error paths that report a worker-thread exception on the Tk thread."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from app_main_hub import MainHub
from src.hub import recording_analysis


def test_analysis_failure_dialog_shows_exception(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    hub = MainHub.__new__(MainHub)
    hub._analysis_cancel_event = threading.Event()
    hub._set_hub_controls_idle = lambda: None  # type: ignore[method-assign]
    hub._status = type("S", (), {"configure": lambda *a, **k: None})()
    queued: list = []
    hub.after = lambda _ms, fn: queued.append(fn)  # type: ignore[method-assign]
    messages: list[str] = []

    def fail(*_a, **_k):
        raise RuntimeError("boom")

    monkeypatch.setattr(recording_analysis, "analyze_screen_recording", fail)
    monkeypatch.setattr(
        recording_analysis,
        "show_ctk_message",
        lambda _parent, _title, message, **_k: messages.append(message),
    )

    MainHub._analyze_recording_worker(hub, tmp_path)
    for fn in queued:
        fn()

    assert messages == ["分析失敗：boom"]
