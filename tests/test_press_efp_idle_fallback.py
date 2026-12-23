"""Pre-click idle ElementFromPoint fallback for recorded press name/value."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from src.recorder.capture import (
    RecordingSession,
    _DeferredCaptureJob,
    _IDLE_EFP_PRESS_MAX_DIST_PX,
)
from src.recorder.window_snapshot import ClickWindowInfo
from package_patch import patch_package


def test_resolve_press_efp_prefers_idle_when_live_differs() -> None:
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    idle = {
        "name": "[檔案] 索引標籤",
        "value": "",
        "bbox": [1924, 59, 67, 37],
        "control_type": "button",
        "element_from_point_s": 0.01,
    }
    live = {
        "name": "返回",
        "value": "",
        "bbox": [1920, 59, 175, 56],
        "control_type": "list_item",
        "element_from_point_s": 0.07,
    }
    chosen = session._resolve_press_element_from_point(live, idle)
    assert chosen is not None
    assert chosen["name"] == "[檔案] 索引標籤"
    assert chosen["bbox"] == [1924, 59, 67, 37]


def test_resolve_press_efp_prefers_idle_when_findall_empty_live_differs() -> None:
    """Empty FindAll must not block near-press idle fallback."""
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    idle = {"name": "[檔案] 索引標籤", "value": "", "bbox": [1, 1, 10, 10]}
    live = {"name": "返回", "value": "", "bbox": [0, 0, 100, 50]}
    chosen = session._resolve_press_element_from_point(live, idle)
    assert chosen is not None
    assert chosen["name"] == "[檔案] 索引標籤"


def test_resolve_press_efp_keeps_live_when_names_match() -> None:
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    idle = {"name": "儲存", "value": "", "bbox": [1, 1, 10, 10]}
    live = {
        "name": "儲存",
        "value": "",
        "bbox": [2, 2, 12, 12],
        "element_from_point_s": 0.02,
    }
    chosen = session._resolve_press_element_from_point(live, idle)
    assert chosen is not None
    assert chosen["bbox"] == [2, 2, 12, 12]
    assert chosen["element_from_point_s"] == 0.02


def test_resolve_press_efp_keeps_live_when_idle_empty() -> None:
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    live = {"name": "返回", "value": ""}
    chosen = session._resolve_press_element_from_point(live, None)
    assert chosen is not None
    assert chosen["name"] == "返回"


def test_resolve_press_efp_idle_only_when_live_empty() -> None:
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    idle = {"name": "[檔案] 索引標籤", "value": ""}
    chosen = session._resolve_press_element_from_point(
        {"element_from_point_s": 0.01},
        idle,
    )
    assert chosen is not None
    assert chosen["name"] == "[檔案] 索引標籤"


def test_idle_efp_latch_requires_near_press_xy(tmp_path: Path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    idle = {
        "name": "[檔案] 索引標籤",
        "value": "",
        "bbox": [10, 10, 20, 20],
        "control_type": "button",
    }
    session._idle_efp_payload = idle
    session._idle_efp_cursor_xy = (100, 100)
    with session._lock:
        near = session._idle_efp_payload_near_press_locked(100, 100)
        far = session._idle_efp_payload_near_press_locked(
            100 + _IDLE_EFP_PRESS_MAX_DIST_PX + 1,
            100,
        )
    assert near is not None
    assert near["name"] == "[檔案] 索引標籤"
    assert far is None


def test_idle_efp_latch_when_press_inside_leaf_bbox(tmp_path: Path) -> None:
    """Click can drift on a large button; latch if press stays in idle bbox."""
    session = RecordingSession(runs_root=tmp_path)
    idle = {
        "name": "儲存(S)",
        "value": "",
        "bbox": [2635, 613, 99, 28],
        "control_type": "button",
    }
    session._idle_efp_payload = idle
    # Probe near text center; press ~34px right still on the button.
    session._idle_efp_cursor_xy = (2660, 627)
    with session._lock:
        latched = session._idle_efp_payload_near_press_locked(2718, 631)
        outside = session._idle_efp_payload_near_press_locked(2800, 631)
    assert latched is not None
    assert latched["name"] == "儲存(S)"
    assert outside is None


def test_worker_idle_efp_stores_full_payload(tmp_path: Path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    session._accepting_input = True
    session._idle_efp_generation = 1
    click_win = ClickWindowInfo(
        hwnd=7,
        title="Word",
        process_name="WINWORD.EXE",
        left=0,
        top=0,
        width=100,
        height=100,
        is_maximized=False,
        class_name="OpusApp",
    )
    payload = {
        "element_from_point_s": 0.01,
        "name": "[檔案] 索引標籤",
        "value": "",
        "bbox": [30, 60, 67, 37],
        "control_type": "button",
    }
    with (
        patch_package(
            "src.recorder.uia_probe.element_from_point_name_value",
            return_value=payload,
        ),
        patch_package(
            "src.recorder.capture.resolve_click_window",
            return_value=click_win,
        ),
    ):
        session._worker_idle_efp(
            _DeferredCaptureJob(
                action="idle_efp",
                cursor_xy=(40, 70),
                meta={"generation": 1},
            )
        )
    assert session._idle_efp_payload is not None
    assert session._idle_efp_payload["name"] == "[檔案] 索引標籤"
    assert session._idle_efp_payload["bbox"] == [30, 60, 67, 37]
    assert session._idle_efp_cursor_xy == (40, 70)
    log_text = (tmp_path / "record.log").read_text(encoding="utf-8")
    assert "element_from_point idle generation=1 xy=(40,70)" in log_text
    assert "name='[檔案] 索引標籤'" in log_text
    assert "control_type='button'" in log_text


def test_worker_pending_left_press_idle_fallback(tmp_path: Path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    click_win = ClickWindowInfo(
        hwnd=1,
        title="Word",
        process_name="WINWORD.EXE",
        left=0,
        top=0,
        width=100,
        height=100,
        is_maximized=False,
        class_name="OpusApp",
    )
    idle = {
        "name": "[檔案] 索引標籤",
        "value": "",
        "bbox": [30, 60, 67, 37],
        "control_type": "button",
        "element_from_point_s": 0.01,
    }
    live = {
        "name": "返回",
        "value": "",
        "bbox": [0, 50, 175, 56],
        "control_type": "list_item",
        "element_from_point_s": 0.08,
    }
    session._idle_efp_payload = idle
    session._idle_efp_cursor_xy = (40, 70)
    with (
        patch_package(
            "src.recorder.capture.resolve_click_window",
            return_value=click_win,
        ),
        patch_package(
            "src.recorder.capture._finalize_screenshot",
            return_value=("shot.jpeg", 1, (0, 0)),
        ),
        patch_package(
            "src.recorder.uia_probe.element_from_point_name_value",
            return_value=live,
        ) as live_probe,
    ):
        session._capture_pending_left_press(tmp_path, 40, 70)
        assert session._left_press_efp_idle[1] is not None
        assert session._left_press_efp_idle[1]["name"] == "[檔案] 索引標籤"
        session._worker_pending_left_press(
            _DeferredCaptureJob(
                action="pending_left_press",
                cursor_xy=(40, 70),
                press_seq=1,
            )
        )
        live_probe.assert_not_called()
    recorded = session._left_press_efp[1]
    assert recorded is not None
    assert recorded["name"] == "[檔案] 索引標籤"
    assert recorded["bbox"] == [30, 60, 67, 37]


def test_idle_efp_reusable_for_press_rejects_behind_flyout() -> None:
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    flyout = ClickWindowInfo(
        hwnd=397742460,
        title="快顯主機",
        process_name="explorer.exe",
        left=600,
        top=406,
        width=287,
        height=388,
        is_maximized=False,
        is_flyout=True,
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
    )
    items_view = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "parents": [
            {
                "control_type": "pane",
                "name": "Shell 資料夾檢視",
                "automation_id": "listview",
            }
        ],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
    }
    menu_item = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [859, 519, 255, 37],
        "parents": [{"name": "快顯", "automation_id": "OverflowPopup"}],
    }
    normal = ClickWindowInfo(
        hwnd=1,
        title="圖片 - 檔案總管",
        process_name="explorer.exe",
        left=0,
        top=0,
        width=1000,
        height=800,
        is_maximized=False,
        is_flyout=False,
        class_name="CabinetWClass",
    )
    assert session._idle_efp_reusable_for_press(items_view, flyout) is False
    assert session._idle_efp_reusable_for_press(menu_item, flyout) is True
    assert session._idle_efp_reusable_for_press(items_view, normal) is True
    assert session._idle_efp_reusable_for_press(None, flyout) is False


def test_worker_pending_left_press_live_probe_on_flyout_stale_idle(
    tmp_path: Path,
) -> None:
    """Flyout press must not reuse Items View idle; live flyout EFP runs."""
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    flyout = ClickWindowInfo(
        hwnd=397742460,
        title="快顯主機",
        process_name="explorer.exe",
        left=600,
        top=406,
        width=287,
        height=388,
        is_maximized=False,
        is_flyout=True,
        class_name="Microsoft.UI.Content.PopupWindowSiteBridge",
    )
    idle = {
        "name": "項目檢視",
        "value": "",
        "control_type": "list",
        "bbox": [339, 128, 1101, 876],
        "parents": [
            {
                "control_type": "pane",
                "name": "Shell 資料夾檢視",
                "automation_id": "listview",
            }
        ],
        "efp_host": {
            "name": "項目檢視",
            "value": "",
            "control_type": "list",
            "bbox": [339, 128, 1101, 876],
        },
        "element_from_point_s": 0.038,
    }
    live = {
        "name": "新增",
        "value": "",
        "control_type": "menu_item",
        "bbox": [620, 580, 255, 37],
        "parents": [{"name": "快顯", "automation_id": "OverflowPopup"}],
        "element_from_point_s": 0.05,
    }
    session._left_press_efp_idle[1] = idle
    session._left_press_click_windows[1] = flyout
    session._left_press_captures[1] = (None, None)
    with (
        patch_package(
            "src.recorder.capture._finalize_screenshot",
            return_value=("shot.jpeg", 1, (0, 0)),
        ),
        patch_package(
            "src.recorder.uia_probe.element_from_point_name_value",
            return_value=live,
        ) as live_probe,
        patch.object(
            session,
            "_pending_screenshot_from_settle_or_capture",
            return_value=("shot.jpeg", 1, (0, 0)),
        ),
    ):
        session._worker_pending_left_press(
            _DeferredCaptureJob(
                action="pending_left_press",
                cursor_xy=(669, 593),
                press_seq=1,
            )
        )
        live_probe.assert_called_once()
    recorded = session._left_press_efp[1]
    assert recorded is not None
    assert recorded["name"] == "新增"
    assert recorded["control_type"] == "menu_item"


def test_worker_pending_left_press_keeps_live_when_idle_far(tmp_path: Path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    click_win = ClickWindowInfo(
        hwnd=1,
        title="Word",
        process_name="WINWORD.EXE",
        left=0,
        top=0,
        width=100,
        height=100,
        is_maximized=False,
        class_name="OpusApp",
    )
    idle = {
        "name": "[檔案] 索引標籤",
        "value": "",
        # Far from press (40, 70): outside bbox and >12px from probe cursor.
        "bbox": [200, 200, 20, 20],
    }
    live = {"name": "返回", "value": "", "bbox": [0, 50, 175, 56]}
    session._idle_efp_payload = idle
    session._idle_efp_cursor_xy = (210, 210)
    with (
        patch_package(
            "src.recorder.capture.resolve_click_window",
            return_value=click_win,
        ),
        patch_package(
            "src.recorder.capture._finalize_screenshot",
            return_value=("shot.jpeg", 1, (0, 0)),
        ),
        patch_package(
            "src.recorder.uia_probe.element_from_point_name_value",
            return_value=live,
        ),
    ):
        session._capture_pending_left_press(tmp_path, 40, 70)
        assert session._left_press_efp_idle[1] is None
        session._worker_pending_left_press(
            _DeferredCaptureJob(
                action="pending_left_press",
                cursor_xy=(40, 70),
                press_seq=1,
            )
        )
    recorded = session._left_press_efp[1]
    assert recorded is not None
    assert recorded["name"] == "返回"


def test_resolve_press_efp_keeps_live_when_uia_snapshot_ignored() -> None:
    """Phase 2: FindAll disagree gate removed; live usable EFP is kept."""
    session = RecordingSession(runs_root=None)  # type: ignore[arg-type]
    live = {
        "name": "K15",
        "value": "",
        "bbox": [2674, 630, 72, 22],
        "control_type": "data_item",
    }
    snapshot = {
        "window": [1920, -1, 941, 667],
        "texts": [
            {
                "bbox": [2635, 613, 2734, 641],
                "text": "儲存(S)",
                "control_type": "button",
            }
        ],
    }
    chosen = session._resolve_press_element_from_point(
        live,
        None,
        cursor_xy=(2718, 631),
        uia_snapshot=snapshot,
    )
    assert chosen is not None
    assert chosen["name"] == "K15"


def test_worker_pending_right_press_idle_fallback(tmp_path: Path) -> None:
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    click_win = ClickWindowInfo(
        hwnd=1,
        title="App",
        process_name="app.exe",
        left=0,
        top=0,
        width=100,
        height=100,
        is_maximized=False,
        class_name="App",
    )
    idle = {"name": "貼上", "value": "", "bbox": [10, 10, 20, 20]}
    live = {"name": "其他", "value": "", "bbox": [0, 0, 80, 80]}
    session._idle_efp_payload = idle
    session._idle_efp_cursor_xy = (15, 15)
    with (
        patch_package(
            "src.recorder.capture.resolve_click_window",
            return_value=click_win,
        ),
        patch_package(
            "src.recorder.capture._finalize_screenshot",
            return_value=("shot.jpeg", 1, (0, 0)),
        ),
        patch_package(
            "src.recorder.uia_probe.element_from_point_name_value",
            return_value=live,
        ) as live_probe,
    ):
        session._capture_pending_right_press(tmp_path, 15, 15)
        assert session._right_press_efp_idle[1] is not None
        session._worker_pending_right_press(
            _DeferredCaptureJob(
                action="pending_right_press",
                cursor_xy=(15, 15),
                press_seq=1,
            )
        )
        live_probe.assert_not_called()
    recorded = session._right_press_efp[1]
    assert recorded is not None
    assert recorded["name"] == "貼上"


def test_flush_pending_right_preserves_efp_for_emit(tmp_path: Path) -> None:
    """Right-click flush must not wipe press EFP before emit attaches it."""
    session = RecordingSession(runs_root=tmp_path)
    session._run_dir = tmp_path
    efp = {
        "name": "項目檢視",
        "value": "",
        "bbox": [339, 128, 1101, 876],
        "parents": [{"control_type": "input", "name": "Shell 資料夾檢視"}],
        "element_from_point_s": 0.03,
    }
    session._right_press_seq = 2
    session._pending_right_coords = (673, 248)
    session._pending_right_down_at = 0.0
    session._pending_right_timestamp_utc = "2026-11-27T09:01:02+00:00"
    session._right_press_captures[2] = (
        ("_pending_right_capture_2.jpeg", 2, (0, 0)),
        None,
    )
    session._right_press_efp[2] = dict(efp)
    session._right_press_efp_idle[2] = dict(efp)
    session._right_press_signals[2] = {"focused": {"name": "項目檢視"}}

    with (
        patch.object(session, "_recover_missed_text_before_flush"),
        patch.object(session, "_flush_pending_text_input"),
        patch.object(session, "_claim_after_owner"),
        patch.object(session, "_monitor_fields_at_point", return_value=(2, (0, 0))),
        patch.object(session, "_remember_pointer_cursor"),
        patch.object(session, "_enqueue") as enqueue,
    ):
        session._flush_pending_right(673, 248, kind="right_click")

    assert session._right_press_efp.get(2) is not None
    assert session._right_press_efp[2]["name"] == "項目檢視"
    assert session._right_press_efp_idle.get(2) is not None
    assert session._right_press_signals.get(2) is not None
    assert session._pending_right_coords is None
    enqueue.assert_called_once()
    job = enqueue.call_args.args[0]
    assert isinstance(job, _DeferredCaptureJob)
    assert job.action == "emit_right_gesture"
    assert job.press_seq == 2
    assert job.event_index == 1

    with patch_package(
        "src.recorder.capture._finalize_screenshot",
        return_value=("screenshots/event_001.jpeg", 2, (0, 0)),
    ):
        session._worker_emit_right_gesture(job)

    assert session._right_press_efp.get(2) is None
    assert len(session._events) == 1
    recorded = session._events[0].element_from_point
    assert isinstance(recorded, dict)
    assert recorded["name"] == "項目檢視"
    assert recorded.get("parents")
