"""Recorder capture tests: press-time EFP probes, scroll reads, and pre-click shots."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DOUBLE_CLICK_INTERVAL_S,
    _HOLD_THRESHOLD_S,
    _apply_next_before_to_debug,
    _finalize_drag_end_screenshot,
    _merge_combo_into_signals,
)
from src.recorder.focus_point import TypingFocus
from src.recorder.window_snapshot import ClickWindowInfo, WindowInfo, window_verify_from_debug
from package_patch import patch_package_global
from package_patch import patch_package
from recorder_capture_support import (
    _default_capture_window_patches,
    _hydrated_event_debug,
    _is_event_screenshot,
    _left_click,
    _login_and_logo_windows,
    _mock_screenshot,
)


def test_press_with_failed_efp_latches_completed_read_over_stale_bar(
    tmp_path, monkeypatch
) -> None:
    """Empty press EFP: use the bar read just before the press, not the settle cache."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    now_wall = _time.time()
    verify_signals._scroll_obs.append(
        (now_wall - 0.5, (530, 415), {"horizontal": 1310.0}, "value_pattern", None)
    )
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {
            "foreground": {"title": "App"},
            "scroll": {"vertical": 3.0},
            "scroll_source": "value_pattern",
        }
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(523, 417),
            press_seq=2,
            action_monotonic=_time.monotonic(),
        ),
        {"element_from_point_s": 0.0},
    )
    held = session._left_press_signals[2]
    assert held["scroll"] == {"horizontal": 1310.0}
    assert held["foreground"]["title"] == "App"
    assert out is not None and out["scroll"] == {"horizontal": 1310.0}
    assert calls == []
    verify_signals._scroll_obs.clear()


def test_press_on_thumb_prefers_newer_read_over_same_axis_settle_value(
    tmp_path, monkeypatch
) -> None:
    """Settle cache kept the bar's value from before the previous drag."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    verify_signals._scroll_obs.append(
        (_time.time() - 0.5, (1248, 414), {"horizontal": 1933.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {
            "scroll": {"horizontal": 797.0},
            "scroll_source": "value_pattern",
        }
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1268, 414),
            press_seq=3,
            action_monotonic=_time.monotonic(),
        ),
        efp,
    )
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1933.0}
    verify_signals._scroll_obs.clear()


def test_press_latch_replaces_stale_idle_efp_scroll_with_newer_read(
    tmp_path, monkeypatch
) -> None:
    """Idle EFP read the bar before the previous drag moved it."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    verify_signals._scroll_obs.append(
        (_time.time() - 0.5, (1174, 414), {"horizontal": 1671.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "scroll": {"horizontal": 1378.0},
        "scroll_source": "value_pattern",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 1378.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1175, 413),
            press_seq=3,
            action_monotonic=_time.monotonic(),
        ),
        efp,
    )
    assert out is not None and out["scroll"] == {"horizontal": 1671.0}
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1671.0}
    verify_signals._scroll_obs.clear()


def test_press_latch_ignores_read_completed_after_mouse_down(
    tmp_path, monkeypatch
) -> None:
    """A late UIA read may have sampled the thumb mid-drag; use the pre-press one."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    press_mono = _time.monotonic() - 2.0
    press_wall = _time.time() - 2.0
    verify_signals._scroll_obs.append(
        (press_wall - 1.0, (1160, 414), {"horizontal": 1787.0}, "value_pattern", None)
    )
    verify_signals._scroll_obs.append(
        (press_wall + 0.1, (1166, 414), {"horizontal": 2181.0}, "value_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 1095.0}}
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1166, 414),
            press_seq=3,
            action_monotonic=press_mono,
        ),
        efp,
    )
    assert session._left_press_signals[3]["scroll"] == {"horizontal": 1787.0}
    verify_signals._scroll_obs.clear()


def test_press_with_failed_efp_adopts_scrollbar_target_from_completed_read(
    tmp_path, monkeypatch
) -> None:
    """A read near the press found the thumb; the step stays a scrollbar drag."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob
    from src.recorder.uia_probe import (
        efp_payload_is_scrollbar_part,
        efp_scrollbar_parent_bbox_xywh,
    )

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    target = {
        "name": "Position",
        "control_type": "thumb",
        "bbox": [850, 404, 60, 17],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    verify_signals.note_scroll_observation(
        (860, 411), {"horizontal": 1053.0}, "value_pattern", target
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    with session._lock:
        session._left_press_seq = 5
        session._left_press_signals[5] = {"scroll": {"horizontal": 2002.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(857, 411),
            press_seq=5,
            # Windows time.time() ticks ~15 ms; keep the press clearly later.
            action_monotonic=_time.monotonic() + 0.5,
        ),
        {"element_from_point_s": 0.0},
    )
    assert out is not None
    assert out["scroll"] == {"horizontal": 1053.0}
    assert out["control_type"] == "thumb" and out["name"] == "Position"
    assert out["bbox"] == [850, 404, 60, 17]
    assert efp_payload_is_scrollbar_part(out)
    assert efp_scrollbar_parent_bbox_xywh(out) == (406, 404, 1330, 17)
    verify_signals._scroll_obs.clear()


def test_press_on_groove_with_failed_efp_gets_bar_bbox_to_open_uia_hub(
    tmp_path, monkeypatch
) -> None:
    """Press off the thumb: the read's target has no bbox at the press."""
    import time as _time

    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob
    from src.recorder.uia_probe import efp_payload_opens_uia_hub

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    target = {
        "name": "Page left",
        "control_type": "button",
        "bbox": [406, 404, 300, 17],
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Horizontal scrollbar",
                "bbox": [406, 404, 1330, 17],
            }
        ],
    }
    verify_signals.note_scroll_observation(
        (1101, 411), {"horizontal": 1426.0}, "value_pattern", target
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    with session._lock:
        session._left_press_seq = 3
        session._left_press_signals[3] = {"scroll": {"horizontal": 5.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press",
            cursor_xy=(1101, 410),
            press_seq=3,
            action_monotonic=_time.monotonic() + 0.5,
        ),
        {"element_from_point_s": 0.0},
    )
    assert out is not None
    assert out["bbox"] == [406, 404, 1330, 17]
    assert efp_payload_opens_uia_hub(out)
    verify_signals._scroll_obs.clear()


def test_press_with_failed_efp_keeps_settle_scroll_without_completed_read(
    tmp_path, monkeypatch
) -> None:
    from src.recorder import verify_signals
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    verify_signals._scroll_obs.clear()
    session = RecordingSession(runs_root=tmp_path)
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: {"scroll": {"horizontal": 1.0}},
    )
    with session._lock:
        session._left_press_seq = 2
        session._left_press_signals[2] = {"scroll": {"vertical": 3.0}}
    session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press", cursor_xy=(523, 417), press_seq=2
        ),
        None,
    )
    assert session._left_press_signals[2]["scroll"] == {"vertical": 3.0}


def test_press_scroll_latch_keeps_matching_axis(tmp_path, monkeypatch) -> None:
    from src.recorder.capture import RecordingSession, _DeferredCaptureJob

    session = RecordingSession(runs_root=tmp_path)
    efp = {
        "name": "Position",
        "control_type": "thumb",
        "scroll": {"vertical": 7.0},
        "parents": [
            {
                "control_type": "scrollbar",
                "name": "Vertical scrollbar",
                "bbox": [1736, 90, 17, 314],
            }
        ],
    }
    calls: list[int] = []
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_k: calls.append(1) or {},
    )
    with session._lock:
        session._left_press_seq = 1
        session._left_press_signals[1] = {"scroll": {"vertical": 7.0}}
    out = session._latch_press_scroll_before(
        _DeferredCaptureJob(
            action="pending_left_press", cursor_xy=(1745, 172), press_seq=1
        ),
        efp,
    )
    assert out is efp
    assert calls == []
    assert session._left_press_signals[1]["scroll"] == {"vertical": 7.0}


def test_known_axes_from_efp_parent_ignores_stale_before() -> None:
    from src.recorder.capture import _known_scroll_axes_for_event
    from src.recorder.models import RecordedEvent

    event = RecordedEvent(
        index=2,
        timestamp_utc="t",
        kind="drag",
        element_from_point={
            "name": "Page left",
            "control_type": "button",
            "parents": [
                {
                    "control_type": "scrollbar",
                    "name": "Horizontal scrollbar",
                    "bbox": [406, 404, 1330, 17],
                }
            ],
        },
    )
    assert set(_known_scroll_axes_for_event(event)) == {"horizontal"}


def test_seal_does_not_adopt_next_bar_when_reread_misses(monkeypatch, tmp_path) -> None:
    from src.recorder.models import RecordedEvent

    event = RecordedEvent(
        index=1,
        timestamp_utc="t",
        kind="drag",
        cursor_xy=(1746, 153),
        end_xy=(1746, 267),
        element_from_point={"scroll": {"vertical": 20.0}},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.capture.read_scroll_sample",
        lambda **_kwargs: {},
    )
    session = RecordingSession(runs_root=tmp_path)
    session._events.append(event)
    session._after_owner_index = 1
    session._run_dir = tmp_path
    session._seal_open_after_cache(
        None,
        {
            "scroll": {"horizontal": 0.0},
            "scroll_source": "value_pattern",
            "foreground": {"title": "next"},
        },
    )
    assert session._window_step_threads
    session._window_step_threads[-1].join(2.0)
    with session._lock:
        seal = session._after_seals.get(1)
    assert seal is not None
    sealed = seal[1]
    assert sealed is not None
    assert "scroll" not in sealed
    assert "scroll_source" not in sealed
    assert sealed["foreground"]["title"] == "next"


def test_late_seal_does_not_overwrite_drag_after_with_next_settle_scroll(
    monkeypatch, tmp_path
) -> None:
    """Seal landed before the drag event existed; its scroll is the next bar's."""
    from src.recorder.capture import _apply_next_before_to_debug
    from src.recorder.models import RecordedEvent

    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    event = RecordedEvent(
        index=3,
        timestamp_utc="2026-12-02T05:00:00+00:00",
        kind="drag",
        cursor_xy=(1179, 412),
        end_xy=(870, 457),
    )
    session._events.append(event)
    session._after_seals[3] = (
        None,
        {"scroll": {"horizontal": 2002.0}, "scroll_source": "value_pattern"},
    )
    debug = {
        "signals_after": {
            "scroll": {"horizontal": 1053.0},
            "scroll_source": "value_pattern",
        }
    }
    with session._lock:
        seal = session._after_seals.pop(3)
    from src.recorder.capture import (
        _needs_scroll_reread,
        _replace_scroll_from_reread,
        _without_scroll_fields,
    )

    assert _needs_scroll_reread(event)
    seal = (
        seal[0],
        _replace_scroll_from_reread(
            _without_scroll_fields(seal[1]), event, allow_uia=False
        ),
    )
    _apply_next_before_to_debug(debug, seal[0], seal[1])
    assert debug["signals_after"]["scroll"] == {"horizontal": 1053.0}
    assert debug["signals_after"]["scroll_source"] == "value_pattern"


def test_merge_combo_into_signals_copies_value_and_name() -> None:
    merged = _merge_combo_into_signals(
        {"foreground": {"title": "App"}},
        {"combo_value": "音訊輸出與輸入", "combo_name": "Device"},
    )
    assert merged["combo_value"] == "音訊輸出與輸入"
    assert merged["combo_name"] == "Device"
    assert merged["foreground"]["title"] == "App"
    assert _merge_combo_into_signals({"a": 1}, {}) == {"a": 1}
    assert _merge_combo_into_signals(None, None) is None


def test_merge_combo_into_signals_strips_under_combolbox() -> None:
    """Next-before ComboLBox hover must not attach combo_value onto the seal."""
    host = {
        "point_window": {"class_name": "ComboLBox", "title": "", "process_name": "app"},
        "combo_value": "HoverPoison",
        "foreground": {"title": "App"},
    }
    merged = _merge_combo_into_signals(
        host,
        {"combo_value": "StillHover", "combo_name": "x"},
    )
    assert merged is not None
    assert "combo_value" not in merged
    assert "combo_name" not in merged
    assert merged["foreground"]["title"] == "App"


def test_apply_next_before_preserves_combo_when_seal_lacks_it() -> None:
    """Next-before settle seal must not wipe combo_value from a live click sample."""
    debug = {
        "signals_after": {
            "combo_value": "音訊輸出與輸入",
            "combo_name": "ist_DeviceClass",
            "point_window": {"class_name": "ComboLBox"},
            "foreground": {"title": "old"},
        }
    }
    _apply_next_before_to_debug(
        debug,
        None,
        {"foreground": {"title": "new"}},
    )
    assert debug["signals_after"]["combo_value"] == "音訊輸出與輸入"
    assert debug["signals_after"]["combo_name"] == "ist_DeviceClass"
    assert debug["signals_after"]["point_window"]["class_name"] == "ComboLBox"
    assert debug["signals_after"]["foreground"]["title"] == "new"


def test_stop_seals_last_drag_rereads_scroll_at_press_pin(tmp_path) -> None:
    """Last drag stop seal re-reads ScrollPercent at press xy, not release xy."""
    session = RecordingSession(runs_root=tmp_path)
    main = WindowInfo(
        hwnd=1,
        title="Folder",
        pid=10,
        left=0,
        top=0,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name="CabinetWClass",
        process_name="explorer.exe",
    )
    read_points: list[tuple[int, int]] = []

    def _snapshot() -> list[WindowInfo]:
        return [main]

    def _fast_signals(*_args, **_kwargs) -> dict:
        return {
            "foreground": {
                "class_name": main.class_name,
                "title": main.title,
                "process_name": main.process_name,
            }
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=main.hwnd,
            title=main.title,
            process_name=main.process_name,
            left=main.left,
            top=main.top,
            width=main.width,
            height=main.height,
            is_maximized=False,
            class_name=main.class_name,
        )

    def _read_scroll(*, cursor_xy=None):
        assert cursor_xy is not None
        read_points.append((int(cursor_xy[0]), int(cursor_xy[1])))
        return {
            "scroll": {"vertical": 95.0},
            "scroll_source": "scroll_pattern",
        }

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_fast_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=None,
    ), patch_package(
        "src.recorder.capture.read_scroll_sample",
        side_effect=_read_scroll,
    ), patch_package(
        "src.recorder.capture.canonicalize_scroll_percents",
        side_effect=lambda **kwargs: dict(kwargs.get("scroll") or {}),
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            assert session._settle_windows_ready.wait(2.0)
            session._last_settle_windows = (main,)
            session._last_settle_signals = _fast_signals()
            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(200, 719, Button.left, False)
            deadline = time.monotonic() + 3.0
            event_path = run_dir / "events" / "event_001.json"
            while time.monotonic() < deadline:
                if event_path.is_file():
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("drag event was not written")
        finally:
            session.stop()

    _raw, debug = _hydrated_event_debug(run_dir, 1)
    assert debug["signals_after"]["scroll"] == {"vertical": 95.0}
    assert (100, 100) in read_points
    assert (200, 719) not in read_points


def test_stop_seals_last_event_windows_after(tmp_path) -> None:
    """Last gesture keeps the 0.25s after until stop EnumWindows replaces it."""
    session = RecordingSession(runs_root=tmp_path)
    form_class = "WindowsForms10.Window.8.app.0.141b42a_r8_ad1"
    main = WindowInfo(
        hwnd=1,
        title="神網7",
        pid=10,
        left=0,
        top=0,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    dialog = WindowInfo(
        hwnd=2,
        title="編輯電腦資產",
        pid=10,
        left=92,
        top=67,
        width=1734,
        height=746,
        is_minimized=False,
        is_maximized=False,
        class_name=form_class,
        process_name="WM7Ldr.exe",
    )
    live_windows = {"value": [main, dialog]}

    def _snapshot() -> list[WindowInfo]:
        return list(live_windows["value"])

    def _fast_signals(*_args, **_kwargs) -> dict:
        top = live_windows["value"][0]
        return {
            "foreground": {
                "class_name": top.class_name,
                "title": top.title,
                "process_name": top.process_name,
            }
        }

    def _click_window(_x: int, _y: int) -> ClickWindowInfo:
        return ClickWindowInfo(
            hwnd=dialog.hwnd,
            title=dialog.title,
            process_name=dialog.process_name,
            left=dialog.left,
            top=dialog.top,
            width=dialog.width,
            height=dialog.height,
            is_maximized=False,
            class_name=dialog.class_name,
        )

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch_package(
        "src.recorder.capture.capture_fast_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.capture_step_signals",
        side_effect=_fast_signals,
    ), patch_package(
        "src.recorder.capture.resolve_click_window",
        side_effect=_click_window,
    ), patch_package(
        "src.recorder.capture.capture_final_after_screenshot",
        return_value=None,
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            session._last_settle_windows = (main, dialog)
            session._last_settle_signals = {
                "foreground": {
                    "class_name": dialog.class_name,
                    "title": dialog.title,
                    "process_name": dialog.process_name,
                }
            }
            _left_click(session, 1706, 192)
            deadline = time.monotonic() + 3.0
            event_path = run_dir / "events" / "event_001.json"
            while time.monotonic() < deadline:
                if event_path.is_file():
                    pending = json.loads(event_path.read_text(encoding="utf-8"))
                    debug = pending.get("window_snapshot_debug")
                    if isinstance(debug, dict) and isinstance(
                        debug.get("windows_after"), list
                    ):
                        titles = [
                            str(w.get("title") or "")
                            for w in debug["windows_after"]
                            if isinstance(w, dict)
                        ]
                        if "編輯電腦資產" in titles:
                            break
                time.sleep(0.02)
            else:
                raise AssertionError("click after sample still listing dialog was not written")
            # Dialog gone by stop; seal replaces the premature 0.25s after.
            live_windows["value"] = [main]
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    _raw, debug = _hydrated_event_debug(run_dir, 1)
    after_titles = [
        str(w.get("title") or "")
        for w in debug.get("windows_after") or []
        if isinstance(w, dict)
    ]
    assert after_titles == ["神網7"]
    assert "編輯電腦資產" not in after_titles
    verify = window_verify_from_debug(debug)
    disappeared = verify.get("disappeared") or []
    assert any(
        isinstance(item, dict) and item.get("title") == "編輯電腦資產"
        for item in disappeared
    )


def test_text_flushed_by_enter_does_not_inherit_key_windows(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    login, logo = _login_and_logo_windows()
    live_is_logo = {"value": False}

    def _snapshot() -> list[WindowInfo]:
        return [logo] if live_is_logo["value"] else [login]

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 900, "y": 400})(),
    ):
        run_dir = session.start()
        acquired = False
        try:
            assert session._settle_windows_ready.wait(2.0)
            acquired = session._window_refresh_lock.acquire(timeout=2.0)
            assert acquired
            from pynput.keyboard import Key, KeyCode

            session._on_key_press(KeyCode.from_char("a"))
            live_is_logo["value"] = True
            session._on_key_press(Key.enter)
        finally:
            if acquired:
                session._window_refresh_lock.release()
            session.stop()

    text_raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    key_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert key_raw["kind"] == "key_press"
    assert text_raw["window_snapshot_debug"]["windows_after"][0]["title"] == "登入系統"
    assert key_raw["window_snapshot_debug"]["windows_after"][0]["title"] == "wmcLogo"


def test_text_input_reuses_pre_type_screenshot_from_prior_click(tmp_path) -> None:
    """After a focusing click, typing before-shot comes from the pre-type frame."""
    session = RecordingSession(runs_root=tmp_path)
    captures: list[tuple[int, int, str]] = []

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        captures.append((x, y, name))
        dest.parent.mkdir(parents=True, exist_ok=True)
        # Distinct payload so we can prove the typing before-shot is the pre-type file.
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(555, 666), rect=(500, 600, 700, 720)),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            _left_click(session, 400, 300)
            # Wait for the click worker to finish refresh_pre_type before typing.
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                if (run_dir / "screenshots" / "_pending_pre_type.jpeg").is_file():
                    break
                time.sleep(0.02)
            else:
                raise AssertionError("pre-type screenshot was not prepared after click")
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(KeyCode.from_char("b"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    names = [
        name
        for _, _, name in captures
        if _is_event_screenshot(name)
    ]
    assert "_pending_pre_type.jpeg" in names
    # Typing before-shot must reuse the pending file (no live event_002.jpeg grab).
    assert "event_002.jpeg" not in names
    pre_type_points = [(x, y) for x, y, name in captures if name == "_pending_pre_type.jpeg"]
    assert pre_type_points == [(555, 666)]

    text_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "ab"
    before = Path(text_raw["screenshot_path"])
    assert before.name == "event_002.jpeg"
    assert before.read_bytes() == b"_pending_pre_type.jpeg"
    assert not (run_dir / "screenshots" / "_pending_pre_type.jpeg").exists()


def test_text_input_falls_back_to_live_before_without_pre_type(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    dests: list[str] = []

    def _track(x: int, y: int, dest):
        dests.append(Path(dest).name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"live")
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import KeyCode

            session._on_key_press(KeyCode.from_char("x"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    assert "_pending_pre_type.jpeg" not in dests
    event_dests = [name for name in dests if _is_event_screenshot(name)]
    assert event_dests[0] == "event_001.jpeg"
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert Path(raw["screenshot_path"]).read_bytes() == b"live"


def test_text_input_discards_pre_type_when_focus_moves(tmp_path) -> None:
    """Enter can leave a pre-type frame on the old UI; typing into a new field must live-capture."""
    session = RecordingSession(runs_root=tmp_path)
    focus_points = iter(
        [
            # Pre-type after click (search bar).
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Typing first burst still on search.
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Pre-type immediately after Enter (search still visible).
            TypingFocus(point=(160, 900), rect=(50, 880, 300, 920)),
            # Later typing into login account field (focus moved).
            TypingFocus(point=(917, 410), rect=(890, 400, 1040, 430)),
        ]
    )

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        side_effect=lambda **_kwargs: next(focus_points),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 160, 900)
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.enter)
            session._on_key_press(KeyCode.from_char("j"))
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    # event_001 click, event_002 type "a", event_003 Enter, event_004 type "j"
    text_raw = json.loads((run_dir / "events" / "event_004.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    assert text_raw["text"] == "j"
    before = Path(text_raw["screenshot_path"])
    assert before.name == "event_004.jpeg"
    # Must be a fresh live grab, not the stale post-Enter pre-type frame.
    assert before.read_bytes() == b"event_004.jpeg"
    assert not (run_dir / "screenshots" / "_pending_pre_type.jpeg").exists()


def test_key_press_reuses_settled_pre_key_before_shot(tmp_path) -> None:
    """Tab before-shot must be the settled pre-Tab frame, not a live post-Tab grab."""
    from src.recorder.capture import _PRE_KEY_SETTLE_S

    session = RecordingSession(runs_root=tmp_path)

    def _track(x: int, y: int, dest):
        name = Path(dest).name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(name.encode("utf-8"))
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_track,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(903, 410), rect=(890, 400, 920, 430)),
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 903, 410)
            session._on_key_press(KeyCode.from_char("j"))
            # Wait for debounced pre-key settle after typing.
            time.sleep(_PRE_KEY_SETTLE_S + 0.15)
            # Drain settle job before Tab.
            session.wait_for_deferred_work(timeout=2.0)
            session._on_key_press(Key.tab)
            session.stop()
        finally:
            if session.is_active():
                session.stop()

    tab_raw = json.loads((run_dir / "events" / "event_003.json").read_text(encoding="utf-8"))
    assert tab_raw["kind"] == "key_press"
    assert tab_raw["key"] == "tab"
    before = Path(tab_raw["screenshot_path"])
    assert before.name == "event_003.jpeg"
    assert before.read_bytes() == b"_pending_pre_key.jpeg"

    text_raw = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_raw["kind"] == "text_input"
    end = Path(text_raw["end_screenshot_path"])
    assert end.name == "event_002_end.jpeg"
    # Typing after-frame should also prefer the pre-Tab settle (not post-Tab live).
    assert end.read_bytes() == b"_pending_pre_key.jpeg"


def test_text_input_uses_focus_point_not_anchor_click(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 100, "y": 100})(),
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.resolve_typing_focus",
        return_value=TypingFocus(point=(555, 666), rect=(500, 600, 700, 720)),
    ) as resolve_mock:
        run_dir = session.start()
        try:
            from pynput.keyboard import Key, KeyCode

            _left_click(session, 400, 300)
            session._on_key_press(KeyCode.from_char("a"))
            session._on_key_press(Key.enter)
        finally:
            session.stop()

    text_event = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert text_event["kind"] == "text_input"
    assert text_event["cursor_xy"] == [555, 666]
    assert text_event["focus_rect"] == [500, 600, 700, 720]
    assert text_event["anchor_click_xy"] is None
    resolve_mock.assert_called()
    assert resolve_mock.call_args.kwargs["last_click_xy"] == (400, 300)


def test_pending_capture_paths_differ_per_press(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    pending_names: list[str] = []

    real_pending = __import__(
        "src.recorder.capture", fromlist=["_pending_capture_path"]
    )._pending_capture_path

    def _track_pending(run_dir, press_seq=None):
        path = real_pending(run_dir, press_seq)
        pending_names.append(path.name)
        return path

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._pending_capture_path",
        side_effect=_track_pending,
    ):
        session.start()
        try:
            _left_click(session, 100, 100)
            _left_click(session, 200, 200)
        finally:
            session.stop()

    assert len(pending_names) >= 2
    assert len(set(pending_names)) >= 2
    assert all(name.startswith("_pending_capture_") for name in pending_names)


def test_pointer_click_persists_debug_focus_rect_after_settle(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    focused = {
        "name": "Search",
        "value": "",
        "bbox": [10, 20, 100, 40],
        "control_type": "edit",
        "automation_id": "SearchBox",
    }
    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.sample_focused_element",
        return_value=focused,
    ), patch_package(
        "src.recorder.capture.sample_debug_focus_rect",
        return_value=(10, 20, 110, 60),
    ):
        run_dir = session.start()
        assert session._settle_windows_ready.wait(2.0)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(400, 300, Button.left, True)
            session._on_mouse_click(400, 300, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
            session._join_window_step_threads()
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["focus_rect"] == [10, 20, 110, 60]
    assert raw["focused_element"] == focused


def test_pointer_click_persists_window_change(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    before = (
        WindowInfo(
            hwnd=100,
            title="Google Chrome",
            pid=1,
            left=100,
            top=100,
            width=800,
            height=600,
            is_minimized=False,
            is_maximized=False,
        ),
    )
    after = [
        WindowInfo(
            hwnd=100,
            title="Google Chrome",
            pid=1,
            left=-32000,
            top=-32000,
            width=160,
            height=28,
            is_minimized=True,
            is_maximized=False,
        )
    ]

    pressed = threading.Event()

    def _snapshot_side_effect() -> list[WindowInfo]:
        # Pre-click refreshes keep returning the open window until mouse-down
        # has copied that cache. Later snapshots are the minimized after-state.
        if pressed.is_set():
            return after
        return list(before)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot_side_effect,
    ):
        run_dir = session.start()
        assert session._settle_windows_ready.wait(2.0)
        try:
            from pynput.mouse import Button

            session._on_mouse_click(400, 120, Button.left, True)
            pressed.set()
            session._on_mouse_click(400, 120, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["window_change"] == {
        "action": "minimize",
        "title": "Google Chrome",
        "confidence": "high",
    }
    assert raw["target_window_title"] == "Google Chrome"
    assert raw["window_snapshot_debug"]["windows_before_count"] == 1
    assert raw["window_snapshot_debug"]["target_hwnd"] == 100
    assert raw["window_snapshot_debug"]["detection_path"] == "target"
    assert raw["window_snapshot_debug"]["windows_before"][0]["title"] == "Google Chrome"
    assert raw["window_snapshot_debug"]["windows_after"][0]["is_minimized"] is True


def test_before_shot_grabs_while_context_refresh_blocks(tmp_path) -> None:
    """A stalled window or UI Automation refresh must not block before-shot grabs."""
    from src.recorder.capture import _RawBeforeShot

    session = RecordingSession(runs_root=tmp_path)
    blocked = threading.Event()
    release = threading.Event()
    before_shot_grabs: list[int] = []

    def _slow(*_args, **_kwargs):
        blocked.set()
        assert release.wait(3.0)
        return {}

    def _grab_raw(_self, _sct, monitor_index):
        mon = int(monitor_index)
        before_shot_grabs.append(mon)
        return _RawBeforeShot(
            frame_id=_self._alloc_before_shot_frame_id(),
            rgb=bytes([0, 180, 0]) * (16 * 12),
            size=(16, 12),
            monitor_index=mon,
            monitor_offset=(0, 0),
        )

    with _default_capture_window_patches(), patch(
        "pyautogui.position",
        return_value=type("P", (), {"x": 10, "y": 10})(),
    ), patch.object(
        RecordingSession,
        "_grab_raw_before_shot",
        _grab_raw,
    ), patch_package(
        "src.recorder.capture.capture_slow_signals",
        side_effect=_slow,
    ):
        session.start()
        try:
            assert blocked.wait(2.0)
            deadline = time.monotonic() + 1.5
            while time.monotonic() < deadline and not before_shot_grabs:
                time.sleep(0.05)
            assert before_shot_grabs
        finally:
            release.set()
            session.stop()


def test_recording_accepts_input_before_window_seed(tmp_path) -> None:
    """Hooks start before the first window scan, and an early click keeps that scan."""
    session = RecordingSession(runs_root=tmp_path)
    seed_entered = threading.Event()
    release_seed = threading.Event()
    open_window = WindowInfo(
        hwnd=100,
        title="Google Chrome",
        pid=1,
        left=100,
        top=100,
        width=800,
        height=600,
        is_minimized=False,
        is_maximized=False,
    )
    minimized = WindowInfo(
        hwnd=100,
        title="Google Chrome",
        pid=1,
        left=-32000,
        top=-32000,
        width=160,
        height=28,
        is_minimized=True,
        is_maximized=False,
    )

    def _snapshot() -> list[WindowInfo]:
        if not seed_entered.is_set():
            seed_entered.set()
            assert release_seed.wait(2.0)
            return [open_window]
        return [minimized]

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture.snapshot_top_level_windows",
        side_effect=_snapshot,
    ):
        run_dir = session.start()
        try:
            assert session.is_active()
            assert seed_entered.wait(2.0)
            assert not session._settle_windows_ready.is_set()
            _left_click(session, 400, 120)
            release_seed.set()
            session.wait_for_deferred_work()
        finally:
            release_seed.set()
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["window_snapshot_debug"]["windows_before"][0]["is_minimized"] is False
    assert raw["window_snapshot_debug"]["windows_after"][0]["is_minimized"] is True


def test_finalize_drag_end_screenshot_selects_release_monitor(tmp_path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "screenshots").mkdir()
    pending = {
        1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
        2: (str(run_dir / "screenshots" / "_pending_drag_end_mon2.jpeg"), 2, (1920, 0)),
    }
    for mon, (path, _, _) in pending.items():
        Path(path).write_bytes(f"monitor-{mon}".encode())

    with patch_package(
        "src.recorder.capture._monitor_at_point",
        return_value=(2, 1920, 0, 1920, 1080),
    ):
        end_path, end_mon_idx, end_offset = _finalize_drag_end_screenshot(
            run_dir,
            2,
            (2100, 500),
            pending,
            fallback_mon_idx=1,
            fallback_mon_offset=(0, 0),
        )

    assert end_path.endswith("event_002_end.jpeg")
    assert end_mon_idx == 2
    assert end_offset == (1920, 0)
    assert (run_dir / "screenshots" / "event_002_end.jpeg").read_bytes() == b"monitor-2"
    assert not Path(pending[1][0]).exists()
    assert not Path(pending[2][0]).exists()


def test_drag_prefers_pre_captured_monitor_on_release(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    capture_calls = {"all": 0, "end_point": 0}

    def _mock_capture_all(run_dir):
        capture_calls["all"] += 1
        pending = {
            1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
            2: (str(run_dir / "screenshots" / "_pending_drag_end_mon2.jpeg"), 2, (1920, 0)),
        }
        for mon, (path, _, _) in pending.items():
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            Path(path).write_bytes(f"monitor-{mon}".encode())
        return pending

    def _mock_capture_point(x, y, dest):
        if str(dest).endswith("_end.jpeg"):
            capture_calls["end_point"] += 1
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"fallback")
        return str(dest), 1, (0, 0)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_all_monitors_to_pending",
        side_effect=_mock_capture_all,
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_capture_point,
    ), patch_package(
        "src.recorder.capture._monitor_at_point",
        return_value=(2, 1920, 0, 1920, 1080),
    ), patch_package(
        "src.recorder.capture._release_monitor_index",
        return_value=2,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_move(150, 150)
            session._on_mouse_click(2100, 500, Button.left, False)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "drag"
    assert capture_calls["all"] >= 1
    assert capture_calls["end_point"] == 0
    assert (run_dir / "screenshots" / "event_001_end.jpeg").read_bytes() == b"monitor-2"
    assert raw["end_monitor_index"] == 2
    assert raw["end_monitor_offset"] == [1920, 0]


def test_same_monitor_drag_end_reuses_mouse_down_screenshot(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    capture_calls = {"all": 0}

    def _mock_capture_all(run_dir):
        capture_calls["all"] += 1
        pending = {
            1: (str(run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg"), 1, (0, 0)),
        }
        Path(pending[1][0]).parent.mkdir(parents=True, exist_ok=True)
        Path(pending[1][0]).write_bytes(b"mon1-mousedown-other")
        return pending

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_all_monitors_to_pending",
        side_effect=_mock_capture_all,
    ), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ), patch_package(
        "src.recorder.capture._release_monitor_index",
        return_value=1,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session.wait_for_deferred_work()
            assert capture_calls["all"] == 1
            session._on_mouse_move(150, 150)
            session._on_mouse_move(300, 300)
            session._on_mouse_move(450, 450)
            session._on_mouse_click(500, 500, Button.left, False)
        finally:
            session.stop()

    assert capture_calls["all"] == 1
    press = (run_dir / "screenshots" / "event_001.jpeg").read_bytes()
    end = (run_dir / "screenshots" / "event_001_end.jpeg").read_bytes()
    assert press == b"fake"
    assert end == press
    assert not (run_dir / "screenshots" / "_pending_drag_end_mon1.jpeg").exists()


def test_ctrl_click_records_modifiers(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key
            from pynput.mouse import Button

            session._on_key_press(Key.ctrl_l)
            _left_click(session, 120, 240)
            session._on_key_release(Key.ctrl_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "click"
    assert raw["modifiers"] == ["ctrl"]


def test_shift_double_click_records_modifiers(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.keyboard import Key
            from pynput.mouse import Button

            session._on_key_press(Key.shift_l)
            session._on_mouse_click(50, 60, Button.left, True)
            session._on_mouse_click(50, 60, Button.left, False)
            session._on_mouse_click(50, 60, Button.left, True)
            session._on_mouse_click(50, 60, Button.left, False)
            session._on_key_release(Key.shift_l)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "double_click"
    assert raw["modifiers"] == ["shift"]


def test_quick_second_click_elsewhere_keeps_both_clicks(tmp_path) -> None:
    """Deferred click A must flush when press B arrives before the double-click timer."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(100, 100, Button.left, True)
            session._on_mouse_click(100, 100, Button.left, False)
            # Second press far away inside the double-click deferral window.
            session._on_mouse_click(500, 400, Button.left, True)
            session._on_mouse_click(500, 400, Button.left, False)
            time.sleep(_DOUBLE_CLICK_INTERVAL_S + 0.05)
        finally:
            session.stop()

    assert session.event_count() == 2
    first = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    second = json.loads((run_dir / "events" / "event_002.json").read_text(encoding="utf-8"))
    assert first["kind"] == "click"
    assert first["cursor_xy"] == [100, 100]
    assert second["kind"] == "click"
    assert second["cursor_xy"] == [500, 400]


def test_left_hold_records_hold_event(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["button"] == "left"
    assert raw["duration_seconds"] >= _HOLD_THRESHOLD_S


def test_left_hold_with_small_move_keeps_release_point(tmp_path) -> None:
    """A move under the drag threshold stays a hold but keeps where it ended."""
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            session._on_mouse_move(120, 235)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 235, Button.left, False)
        finally:
            session.stop()

    assert session.event_count() == 1
    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw["cursor_xy"] == [120, 240]
    assert raw["end_xy"] == [120, 235]


def test_stationary_left_hold_has_no_release_point(tmp_path) -> None:
    session = RecordingSession(runs_root=tmp_path)

    with _default_capture_window_patches(), patch_package(
        "src.recorder.capture._capture_screenshot_at_point",
        side_effect=_mock_screenshot,
    ):
        run_dir = session.start()
        try:
            from pynput.mouse import Button

            session._on_mouse_click(120, 240, Button.left, True)
            time.sleep(_HOLD_THRESHOLD_S + 0.05)
            session._on_mouse_click(120, 240, Button.left, False)
        finally:
            session.stop()

    raw = json.loads((run_dir / "events" / "event_001.json").read_text(encoding="utf-8"))
    assert raw["kind"] == "hold"
    assert raw.get("end_xy") is None


def test_reread_prefers_observation_matching_before_source(monkeypatch) -> None:
    """The after value must use the same metric as the before value."""
    import time as _time
    from datetime import datetime, timezone

    from src.recorder import verify_signals
    from src.recorder.capture import _reread_event_scroll
    from src.recorder.models import RecordedEvent

    verify_signals._scroll_obs.clear()
    press = _time.time() - 5.0
    event = RecordedEvent(
        index=2,
        timestamp_utc=datetime.fromtimestamp(press, timezone.utc).isoformat(),
        kind="hold",
        cursor_xy=(220, 179),
        end_xy=(220, 172),
        element_from_point={
            "control_type": "thumb",
            "parents": [{"control_type": "scrollbar", "name": "垂直"}],
        },
        window_snapshot_debug={
            "signals_before": {"scroll": {"vertical": 5.0}, "scroll_source": "range_value"}
        },
    )
    # Older read with the before source, then a newer read with another one.
    verify_signals._scroll_obs.append(
        (press + 1.0, (220, 172), {"vertical": 0.0}, "range_value", None)
    )
    verify_signals._scroll_obs.append(
        (press + 2.0, (220, 175), {"vertical": 0.0}, "scroll_pattern", None)
    )
    patch_package_global(monkeypatch, "src.recorder.capture.read_scroll_sample", lambda **_k: {})
    sample, _point = _reread_event_scroll(event, allow_uia=False)
    assert sample["scroll_source"] == "range_value"
    verify_signals._scroll_obs.clear()
