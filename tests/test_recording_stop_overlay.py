from __future__ import annotations

from cua_mcp.select_mouse_target import (
    _notify_replay_phase,
    _replay_vision_path_label,
)
from src.recorder.stop_overlay import (
    RecordingStopOverlay,
    ReplayControlOverlay,
    ReplayMonitorFrameOverlay,
    _EDGE_TRIGGER_PX,
    _ERROR_SHOW_MS,
    _OVERLAY_MARGIN,
    _REPLAY_FRAME_BADGE_MARGIN,
    _REPLAY_FRAME_BADGE_MIN_WIDTH,
    _REPLAY_FRAME_THICKNESS,
    clip_step_snippet,
    replay_badge_slot_for_point,
    replay_control_slot_for_point,
    replay_frame_badge_origin,
    replay_frame_strip_geometries,
    resolve_replay_frame_monitors,
)
from src.common.run_control import (
    notify_pointer_target,
    reset_run_control,
    set_pointer_target_callback,
)
from package_patch import patch_package_global


def test_replay_vision_path_label_maps_uia_and_yolo() -> None:
    assert _replay_vision_path_label("uia") == "UIA"
    assert _replay_vision_path_label("uia_yolo_subtarget") == "UIA"
    assert _replay_vision_path_label("uia_yolo_constellation_efp") == "UIA"
    assert _replay_vision_path_label("yolo_ocr") == "YOLO+OCR"
    assert _replay_vision_path_label("") == ""
    assert _replay_vision_path_label(None) == ""
    assert _replay_vision_path_label("unknown") == ""


def test_notify_replay_phase_publishes_vision_path(monkeypatch) -> None:
    """Select phases under UIA / YOLO+OCR publish the amber path row immediately."""
    phases: list[str] = []
    paths: list[str] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.notify_step_progress",
        phases.append,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.notify_step_vision_path",
        paths.append,
    )

    _notify_replay_phase("選取 · EFP路徑", vision_path="uia")
    assert phases == ["選取 · EFP路徑"]
    assert paths == ["UIA"]

    _notify_replay_phase("選取 · OCR", vision_path="yolo_ocr")
    assert phases[-1] == "選取 · OCR"
    assert paths[-1] == "YOLO+OCR"

    _notify_replay_phase("執行中")
    assert phases[-1] == "執行中"
    assert paths == ["UIA", "YOLO+OCR"]


def test_finish_deferred_ocr_keeps_uia_path_on_amber_badge(monkeypatch) -> None:
    """Landmark/subtarget OCR under UIA-first keeps UIA; committed fallback paints YOLO+OCR."""
    from cua_mcp.select_mouse_target import _finish_deferred_ocr_pendings

    phases: list[str] = []
    paths: list[str] = []
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.notify_step_progress",
        phases.append,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target.notify_step_vision_path",
        paths.append,
    )
    patch_package_global(
        monkeypatch,
        "cua_mcp.select_mouse_target._finish_mouse_ocr_pending",
        lambda *_a, **_k: [],
    )

    class _Pending:
        coord_offset = (0, 0)
        ocr_cache_key = 1

    # Constellation / subtarget landmark labeling — still UIA path.
    _finish_deferred_ocr_pendings(
        [_Pending()],  # type: ignore[list-item]
        timing_base={"capture_s": 0.1},
        vision_path="uia",
    )
    assert phases == ["選取 · OCR"]
    assert paths == ["UIA"]

    _finish_deferred_ocr_pendings(
        [_Pending()],  # type: ignore[list-item]
        timing_base={"capture_s": 0.1},
        vision_path="uia_yolo_subtarget",
    )
    assert phases[-1] == "選取 · OCR"
    assert paths[-1] == "UIA"

    # Pure YOLO+OCR step (or after click-target commit) may paint YOLO+OCR.
    _finish_deferred_ocr_pendings(
        [_Pending()],  # type: ignore[list-item]
        timing_base={"capture_s": 0.1},
        vision_path="yolo_ocr",
    )
    assert phases[-1] == "選取 · OCR"
    assert paths[-1] == "YOLO+OCR"


def test_replay_vision_path_label_uia_covers_landmark_ocr_tokens() -> None:
    """Amber path treats UIA landmark-OCR tokens as UIA, not YOLO+OCR."""
    assert _replay_vision_path_label("uia") == "UIA"
    assert _replay_vision_path_label("uia_yolo_constellation_efp") == "UIA"
    assert _replay_vision_path_label("uia_yolo_subtarget") == "UIA"
    assert _replay_vision_path_label("yolo_ocr") == "YOLO+OCR"



def test_replay_overlay_uses_the_same_top_edge(monkeypatch) -> None:
    monitors = [
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": -200, "width": 1920, "height": 1080},
    ]
    monkeypatch.setattr(
        "src.recorder.stop_overlay.geometry._cached_monitors",
        lambda force=False: monitors,
    )
    overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)

    assert overlay._cursor_at_top_edge(100, _EDGE_TRIGGER_PX) is True
    assert overlay._cursor_at_top_edge(100, _EDGE_TRIGGER_PX + 1) is False
    assert overlay._cursor_at_top_edge(2000, -200) is True
    assert overlay._cursor_at_top_edge(2000, -200 + _EDGE_TRIGGER_PX + 1) is False


def test_clip_step_snippet_collapses_and_truncates() -> None:
    assert clip_step_snippet("  click   the button  ") == "click the button"
    clipped = clip_step_snippet("x" * 80)
    assert len(clipped) == 42
    assert clipped.endswith("…")


class _ErrorLabel:
    def __init__(self) -> None:
        self.text = ""
        self.mapped = False

    def configure(self, **kwargs: object) -> None:
        if "text" in kwargs:
            self.text = str(kwargs["text"])

    def winfo_ismapped(self) -> bool:
        return self.mapped

    def pack(self, **kwargs: object) -> None:
        del kwargs
        self.mapped = True

    def pack_forget(self) -> None:
        self.mapped = False


def test_error_overlay_stays_up_for_three_seconds(monkeypatch) -> None:
    overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)
    overlay._destroyed = False
    overlay._pinned = False
    overlay._visible = False
    overlay._shown_error = ""
    overlay._error_show_after_id = None
    overlay._countdown_active = False
    overlay._error_label = _ErrorLabel()
    overlay._nav_frame = object()
    overlay._cancel_hide = lambda: None
    scheduled: list[tuple[int, object]] = []

    def after(ms: int, callback: object) -> str:
        scheduled.append((ms, callback))
        return "timer"

    overlay._master = type("Master", (), {"after": staticmethod(after)})()
    overlay._apply_error("window missing")
    overlay._apply_error("window missing")

    assert overlay._pinned is True
    assert scheduled == [(_ERROR_SHOW_MS, overlay._end_error_show)]
    assert _ERROR_SHOW_MS == 3000

    hidden: list[bool] = []
    overlay._hide = lambda: hidden.append(True)
    monkeypatch.setattr(
        "src.recorder.stop_overlay.replay_control.pyautogui.position",
        lambda: type("Pos", (), {"x": 100, "y": 400})(),
    )
    overlay._cursor_at_top_edge = lambda x, y: False
    overlay._cursor_over_overlay = lambda x, y: False
    overlay._end_error_show()

    assert overlay._pinned is False
    assert hidden == [True]


def test_retry_countdown_pins_until_cleared(monkeypatch) -> None:
    overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)
    overlay._destroyed = False
    overlay._pinned = False
    overlay._visible = True
    overlay._countdown_active = False
    overlay._error_show_after_id = "error-timer"
    overlay._countdown_label = _ErrorLabel()
    overlay._hold_pause_btn = _ErrorLabel()
    overlay._stop_btn = None
    overlay._nav_frame = object()
    cancelled: list[str] = []
    overlay._master = type(
        "Master",
        (),
        {"after_cancel": staticmethod(lambda after_id: cancelled.append(after_id))},
    )()
    overlay._measure_and_hide_if_hidden = lambda: None
    overlay.reveal = lambda: None
    hidden: list[bool] = []
    overlay._hide = lambda: hidden.append(True)
    monkeypatch.setattr(
        "src.recorder.stop_overlay.replay_control.pyautogui.position",
        lambda: type("Pos", (), {"x": 100, "y": 400})(),
    )
    overlay._cursor_at_top_edge = lambda x, y: False
    overlay._cursor_over_overlay = lambda x, y: False

    overlay.set_countdown(30)

    assert overlay._pinned is True
    assert overlay._countdown_active is True
    assert overlay._countdown_label.text == "30 秒後繼續"
    assert overlay._hold_pause_btn.mapped is True
    assert cancelled == ["error-timer"]
    assert hidden == []

    overlay.set_countdown(None)

    assert overlay._pinned is False
    assert overlay._countdown_active is False
    assert overlay._hold_pause_btn.mapped is False
    assert hidden == [True]


def test_editing_keeps_overlay_pinned(monkeypatch) -> None:
    overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)
    overlay._destroyed = False
    overlay._pinned = True
    overlay._visible = True
    overlay._editing = True
    overlay._countdown_active = False
    overlay._error_show_after_id = None
    overlay._countdown_label = _ErrorLabel()
    overlay._hold_pause_btn = _ErrorLabel()
    overlay._hold_pause_btn.mapped = True
    overlay._stop_btn = None
    hidden: list[bool] = []
    overlay._hide = lambda: hidden.append(True)
    overlay._measure_and_hide_if_hidden = lambda: None
    monkeypatch.setattr(
        "src.recorder.stop_overlay.replay_control.pyautogui.position",
        lambda: type("Pos", (), {"x": 100, "y": 400})(),
    )
    overlay._cursor_at_top_edge = lambda x, y: False
    overlay._cursor_over_overlay = lambda x, y: False

    overlay._end_error_show()
    overlay.set_countdown(None)

    assert overlay._pinned is True
    assert hidden == []


def test_cursor_at_top_edge_uses_monitor_top(monkeypatch) -> None:
    monitors = [
        {"left": 0, "top": 0, "width": 1920, "height": 1080},
        {"left": 1920, "top": -200, "width": 1920, "height": 1080},
    ]
    monkeypatch.setattr(
        "src.recorder.stop_overlay.geometry._cached_monitors",
        lambda force=False: monitors,
    )
    overlay = RecordingStopOverlay.__new__(RecordingStopOverlay)

    assert overlay._cursor_at_top_edge(100, 0) is True
    assert overlay._cursor_at_top_edge(100, _EDGE_TRIGGER_PX) is True
    assert overlay._cursor_at_top_edge(100, _EDGE_TRIGGER_PX + 1) is False
    # Second monitor is shifted up; its own top edge should trigger.
    assert overlay._cursor_at_top_edge(2000, -200) is True
    assert overlay._cursor_at_top_edge(2000, -200 + _EDGE_TRIGGER_PX + 1) is False


def test_resolve_replay_frame_monitors_selected_and_fallback() -> None:
    monitors = [
        {"left": 0, "top": 0, "width": 800, "height": 600},
        {"left": 800, "top": 0, "width": 1024, "height": 768},
    ]
    assert resolve_replay_frame_monitors(None, monitors=monitors) == monitors
    assert resolve_replay_frame_monitors([], monitors=monitors) == monitors
    assert resolve_replay_frame_monitors([2], monitors=monitors) == [monitors[1]]
    assert resolve_replay_frame_monitors([1, 2, 2, 99], monitors=monitors) == monitors
    # Invalid-only selection falls back to all physical monitors.
    assert resolve_replay_frame_monitors([99], monitors=monitors) == monitors
    assert resolve_replay_frame_monitors([1], monitors=[]) == []


def test_replay_frame_strip_geometries_four_edges() -> None:
    mon = {"left": 100, "top": 50, "width": 200, "height": 100}
    strips = replay_frame_strip_geometries(mon, thickness=_REPLAY_FRAME_THICKNESS)
    assert strips == [
        (200, 4, 100, 50),
        (200, 4, 100, 146),
        (4, 92, 100, 54),
        (4, 92, 296, 54),
    ]
    assert replay_frame_badge_origin(mon) == (112, 62)
    assert replay_frame_badge_origin(mon, slot="center", width=40) == (
        100 + max(_REPLAY_FRAME_BADGE_MARGIN, (200 - 40) // 2),
        62,
    )


def test_replay_monitor_frame_overlay_destroy_is_idempotent() -> None:
    class _FakeWin:
        def __init__(self) -> None:
            self.destroyed = False

        def destroy(self) -> None:
            self.destroyed = True

    overlay = ReplayMonitorFrameOverlay.__new__(ReplayMonitorFrameOverlay)
    wins = [_FakeWin(), _FakeWin()]
    overlay._destroyed = False
    overlay._windows = wins
    overlay._badges = [{"win": wins[0]}]

    overlay.destroy()
    overlay.destroy()

    assert overlay._destroyed is True
    assert overlay._windows == []
    assert overlay._badges == []
    assert all(win.destroyed for win in wins)


def test_replay_monitor_frame_overlay_set_progress_updates_labels() -> None:
    class _Label:
        def __init__(self) -> None:
            self.text = ""
            self.mapped = False
            self.after_widget = None

        def configure(self, **kwargs: object) -> None:
            if "text" in kwargs:
                self.text = str(kwargs["text"])

        def winfo_ismapped(self) -> bool:
            return self.mapped

        def pack(self, **kwargs: object) -> None:
            self.mapped = True
            self.after_widget = kwargs.get("after")

        def pack_forget(self) -> None:
            self.mapped = False
            self.after_widget = None

    class _FakeWin:
        def __init__(self) -> None:
            self.geometry_calls: list[str] = []

        def update_idletasks(self) -> None:
            return None

        def winfo_reqwidth(self) -> int:
            return 140

        def winfo_reqheight(self) -> int:
            return 64

        def geometry(self, value: str) -> None:
            self.geometry_calls.append(value)

        def winfo_exists(self) -> bool:
            return True

        def attributes(self, *_args: object, **_kwargs: object) -> None:
            return None

        def lift(self) -> None:
            return None

    class _FakeFrame:
        def __init__(self) -> None:
            self.fg_color: object = None

        def configure(self, **kwargs: object) -> None:
            if "fg_color" in kwargs:
                self.fg_color = kwargs["fg_color"]

    overlay = ReplayMonitorFrameOverlay.__new__(ReplayMonitorFrameOverlay)
    overlay._destroyed = False
    win = _FakeWin()
    strip_frame = _FakeFrame()
    badge_frame = _FakeFrame()
    title = _Label()
    path = _Label()
    efp_target = _Label()
    yolo_ocr_target = _Label()
    phase = _Label()
    elapsed = _Label()
    overlay._windows = [win]
    overlay._colored_frames = [strip_frame, badge_frame]
    overlay._current_color = "#e6a700"
    overlay._badges = [
        {
            "win": win,
            "mon": {"left": 100, "top": 50, "width": 200, "height": 100},
            "title": title,
            "path": path,
            "efp_target": efp_target,
            "yolo_ocr_target": yolo_ocr_target,
            "phase": phase,
            "elapsed": elapsed,
        }
    ]
    overlay._step_text = "重播中"
    overlay._path_text = ""
    overlay._efp_target_text = ""
    overlay._yolo_ocr_target_text = ""
    overlay._phase_text = ""
    overlay._elapsed_text = ""
    overlay._harden_all = lambda: None  # type: ignore[method-assign]

    overlay.set_progress(
        step_text="重播中 · 步驟 4/12",
        path_text="UIA",
        efp_target="資產回報設定",
        yolo_ocr_target="資產回報",
        phase="選取 · FindAll",
        elapsed_text="00:07",
    )
    assert title.text == "重播中 · 步驟 4/12"
    assert path.text == "UIA"
    assert path.mapped is True
    assert path.after_widget is title
    assert efp_target.text == "EFP: 資產回報設定"
    assert efp_target.mapped is True
    assert efp_target.after_widget is path
    assert yolo_ocr_target.text == "YOLO+OCR: 資產回報"
    assert yolo_ocr_target.mapped is True
    assert yolo_ocr_target.after_widget is efp_target
    assert phase.text == "選取 · FindAll"
    assert phase.mapped is True
    assert phase.after_widget is yolo_ocr_target
    assert elapsed.text == "00:07"
    assert elapsed.mapped is True
    assert elapsed.after_widget is phase
    assert win.geometry_calls
    assert win.geometry_calls[-1].endswith("+112+62")

    overlay.set_progress(path_text="YOLO+OCR")
    assert path.text == "YOLO+OCR"
    assert path.mapped is True
    assert strip_frame.fg_color == ("#f472b6", "#f472b6")
    assert badge_frame.fg_color == ("#f472b6", "#f472b6")

    overlay.clear_progress()
    assert title.text == "重播中"
    assert path.text == ""
    assert path.mapped is False
    assert phase.text == ""
    assert phase.mapped is False
    assert elapsed.text == ""
    assert elapsed.mapped is False
    assert strip_frame.fg_color == ("#e6a700", "#e6a700")
    assert badge_frame.fg_color == ("#e6a700", "#e6a700")


def test_fill_verify_checks_does_not_stack_scroll_shells() -> None:
    """Rebuilding the checklist must destroy CTkScrollableFrame's packed parent."""
    import customtkinter as ctk

    root = ctk.CTk()
    root.withdraw()
    try:
        overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)
        overlay._destroyed = False
        overlay._window = root
        overlay._edit_frame = ctk.CTkFrame(root, fg_color="transparent")
        overlay._edit_frame.pack()
        overlay._checks_empty = ctk.CTkLabel(overlay._edit_frame, text="")
        overlay._edit_message = ctk.CTkLabel(overlay._edit_frame, text="")
        overlay._edit_message.pack(anchor="w")
        overlay._checks_scroll = None
        overlay._check_vars = []

        checks = [("title", None, "視窗標題", "Demo", True)]
        overlay._fill_verify_checks(checks)
        overlay._fill_verify_checks(checks)

        parents = [
            child
            for child in overlay._edit_frame.winfo_children()
            if isinstance(child, ctk.CTkFrame)
        ]
        assert len(parents) == 1
        assert overlay._checks_scroll is not None
        assert overlay._checks_scroll._parent_frame is parents[0]
    finally:
        root.destroy()


def test_replay_control_slot_stays_on_top_when_click_hits_center() -> None:
    mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    width, height = 620, 196
    assert replay_control_slot_for_point(mon, width, height, 960, 40) == "right"
    assert replay_control_slot_for_point(mon, width, height, 80, 40) == "center"
    assert replay_control_slot_for_point(mon, width, height, 960, 400) == "center"


def test_replay_badge_slot_moves_top_middle_when_click_hits_left_badge() -> None:
    mon = {"left": 0, "top": 0, "width": 1920, "height": 1080}
    width, height = _REPLAY_FRAME_BADGE_MIN_WIDTH, 40
    assert replay_badge_slot_for_point(mon, width, height, 20, 20) == "center"
    assert replay_badge_slot_for_point(mon, width, height, 400, 20) == "left"


def test_replay_control_avoid_pointer_keeps_visible_overlay_on_the_top_edge(
    monkeypatch,
) -> None:
    monitors = [{"left": 0, "top": 0, "width": 1920, "height": 1080}]
    monkeypatch.setattr(
        "src.recorder.stop_overlay.geometry._cached_monitors",
        lambda force=False: monitors,
    )

    class _Win:
        def __init__(self) -> None:
            self.geometry_calls: list[str] = []

        def geometry(self, value: str) -> None:
            self.geometry_calls.append(value)

        def attributes(self, *_args: object, **_kwargs: object) -> None:
            return None

    overlay = ReplayControlOverlay.__new__(ReplayControlOverlay)
    overlay._destroyed = False
    overlay._visible = True
    overlay._window = _Win()
    overlay._width = 620
    overlay._height = 196
    overlay._slot = "center"
    overlay.avoid_pointer(960, 40)
    assert overlay._slot == "right"
    assert overlay._window.geometry_calls
    geom = overlay._window.geometry_calls[-1]
    assert geom.startswith("620x196+")
    _size, ox, oy = geom.split("+")
    assert int(ox) == 1920 - 620 - _OVERLAY_MARGIN
    assert int(oy) == _OVERLAY_MARGIN

    overlay.avoid_pointer(80, 400)
    assert overlay._slot == "center"
    geom = overlay._window.geometry_calls[-1]
    _size, ox, oy = geom.split("+")
    assert int(ox) == max(_OVERLAY_MARGIN, (1920 - 620) // 2)
    assert int(oy) == _OVERLAY_MARGIN


def test_replay_badge_avoid_pointer_moves_to_top_middle() -> None:
    class _Win:
        def __init__(self) -> None:
            self.geometry_calls: list[str] = []

        def update_idletasks(self) -> None:
            return None

        def winfo_reqwidth(self) -> int:
            return 140

        def winfo_reqheight(self) -> int:
            return 40

        def geometry(self, value: str) -> None:
            self.geometry_calls.append(value)

    overlay = ReplayMonitorFrameOverlay.__new__(ReplayMonitorFrameOverlay)
    overlay._destroyed = False
    overlay._avoid_point = None
    overlay._avoid_until = 0.0
    win = _Win()
    overlay._badges = [
        {
            "win": win,
            "mon": {"left": 0, "top": 0, "width": 1920, "height": 1080},
            "slot": "left",
            "width": 140,
            "height": 40,
        }
    ]
    overlay.avoid_pointer(24, 24)
    assert overlay._badges[0]["slot"] == "center"
    expected_x = max(_REPLAY_FRAME_BADGE_MARGIN, (1920 - 140) // 2)
    assert win.geometry_calls[-1].endswith(
        f"+{expected_x}+{_REPLAY_FRAME_BADGE_MARGIN}"
    )


def test_pointer_target_callback_receives_click_point() -> None:
    reset_run_control()
    seen: list[tuple[int, int]] = []
    set_pointer_target_callback(lambda x, y: seen.append((x, y)))
    notify_pointer_target(12, 34)
    assert seen == [(12, 34)]
    reset_run_control()
    notify_pointer_target(1, 2)
    assert seen == [(12, 34)]
