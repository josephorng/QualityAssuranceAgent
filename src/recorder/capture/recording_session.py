"""``RecordingSession``: state, construction, and public accessors; behavior lives in the mixins."""

from __future__ import annotations

import queue
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

from pynput import keyboard, mouse

from src.common.settings import load_settings
from src.recorder.models import (
    RecordedEvent,
)
from src.recorder.window_snapshot import (
    ClickWindowInfo,
    WindowInfo,
)
from src.recorder.capture.records import (
    _PendingPreTypeShot,
    _RawBeforeShot,
    IgnoreRectProvider,
)
from src.recorder.capture.keys import (
    _HardwareKeySample,
)
from src.recorder.capture.lifecycle import LifecycleMixin
from src.recorder.capture.key_recovery import KeyRecoveryMixin
from src.recorder.capture.uia_status import UiaStatusMixin
from src.recorder.capture.idle_efp import IdleEfpMixin
from src.recorder.capture.event_cache import EventCacheMixin
from src.recorder.capture.press_capture import PressCaptureMixin
from src.recorder.capture.settle_frames import SettleFramesMixin
from src.recorder.capture.event_queue import EventQueueMixin
from src.recorder.capture.pre_key import PreKeyMixin
from src.recorder.capture.text_input import TextInputMixin
from src.recorder.capture.pending_gestures import PendingGesturesMixin
from src.recorder.capture.deferred_work import DeferredWorkMixin
from src.recorder.capture.press_efp import PressEfpMixin
from src.recorder.capture.mouse_workers import MouseWorkersMixin
from src.recorder.capture.typing_workers import TypingWorkersMixin
from src.recorder.capture.window_step import WindowStepMixin
from src.recorder.capture.mouse_callbacks import MouseCallbacksMixin
from src.recorder.capture.key_callbacks import KeyCallbacksMixin


class RecordingSession(
    LifecycleMixin,
    KeyRecoveryMixin,
    UiaStatusMixin,
    IdleEfpMixin,
    EventCacheMixin,
    PressCaptureMixin,
    SettleFramesMixin,
    EventQueueMixin,
    PreKeyMixin,
    TextInputMixin,
    PendingGesturesMixin,
    DeferredWorkMixin,
    PressEfpMixin,
    MouseWorkersMixin,
    TypingWorkersMixin,
    WindowStepMixin,
    MouseCallbacksMixin,
    KeyCallbacksMixin,
):
    """Capture desktop input events with per-event screenshots."""

    def __init__(self, runs_root: Path | None = None) -> None:
        settings = load_settings()
        self._runs_root = Path(runs_root or settings.recordings_dir)
        self._lock = threading.Lock()
        self._accepting_input = False
        self._run_dir: Path | None = None
        self._run_id: str | None = None
        self._events: list[RecordedEvent] = []
        self._next_index = 1
        self._started_at: str | None = None
        self._ignore_rect_provider: IgnoreRectProvider | None = None
        self._suppress_hotkey_keys = False
        self._mouse_listener: mouse.Listener | None = None
        self._keyboard_listener: keyboard.Listener | None = None
        self._pressed_modifiers: set[str] = set()
        self._hardware_key_presses: deque[_HardwareKeySample] = deque()
        self._pending_click_timer: threading.Timer | None = None
        self._pending_click_coords: tuple[int, int, str] | None = None
        self._pending_click_down_at: float | None = None
        self._pending_click_timestamp_utc: str | None = None
        self._pending_click_modifiers: list[str] | None = None
        # Reserved at mouse-down so keyboard events during the press sort after
        # the eventual click/hold/drag (index assigned at up used to invert order).
        self._pending_click_event_index: int | None = None
        self._left_button_down = False
        self._left_press_dragging = False
        self._last_move_xy: tuple[int, int] | None = None
        self._pending_screenshot: tuple[str, int, tuple[int, int]] | None = None
        self._pending_drag_end_captures: dict[int, tuple[str, int, tuple[int, int]]] | None = None
        self._pending_windows_before: tuple[WindowInfo, ...] | None = None
        self._pending_click_window: ClickWindowInfo | None = None
        # Generation tokens so deferred press captures stay tied to the gesture that
        # enqueued them (hook thread must not wait on mss/UIA).
        self._left_press_seq: int = 0
        self._right_press_seq: int = 0
        self._left_press_captures: dict[
            int, tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None]
        ] = {}
        self._right_press_captures: dict[
            int, tuple[tuple[str, int, tuple[int, int]] | None, tuple[WindowInfo, ...] | None]
        ] = {}
        self._left_press_click_windows: dict[int, ClickWindowInfo | None] = {}
        self._right_press_click_windows: dict[int, ClickWindowInfo | None] = {}
        # Press-time FindAll caches removed (Phase 2); slots stay None.
        self._left_press_uia: dict[int, dict[str, Any] | None] = {}
        self._right_press_uia: dict[int, dict[str, Any] | None] = {}
        # Feasibility: ElementFromPoint Name/Value probed on the capture worker
        # at pending press (never on the mouse hook).
        self._left_press_efp: dict[int, dict[str, Any] | None] = {}
        self._right_press_efp: dict[int, dict[str, Any] | None] = {}
        # Pre-click idle EFP latched on the press hook when near press xy.
        self._left_press_efp_idle: dict[int, dict[str, Any] | None] = {}
        self._right_press_efp_idle: dict[int, dict[str, Any] | None] = {}
        # Drag emit waits for window-step before notifying vision (end_uia unused).
        self._uia_notify_wait: dict[int, int] = {}
        self._drag_end_captures: dict[int, dict[int, tuple[str, int, tuple[int, int]]]] = {}
        self._pending_right_coords: tuple[int, int] | None = None
        self._pending_right_down_at: float | None = None
        self._pending_right_timestamp_utc: str | None = None
        self._pending_right_modifiers: list[str] | None = None
        self._pending_right_screenshot: tuple[str, int, tuple[int, int]] | None = None
        self._pending_right_windows_before: tuple[WindowInfo, ...] | None = None
        self._pending_right_click_window: ClickWindowInfo | None = None
        self._pending_text_chars: list[str] = []
        self._pending_text_caret: int = 0
        self._pending_text_meta: dict[str, Any] | None = None
        # Burst IME summary while buffering typed chars (None = not yet sampled).
        self._pending_ime_saw_chinese: bool | None = None
        self._pending_ime_lang_id: int | None = None
        # Last known IME 中/英 mode for the foreground thread (None = unknown).
        self._last_ime_chinese: bool | None = None
        self._last_ime_lang_id: int | None = None
        self._paste_seq: int = 0
        # Empty-field frame captured after focus settles (click/Tab/etc.), consumed
        # as the text_input before-shot so we do not race the first typed glyph.
        self._pending_pre_type_screenshot: _PendingPreTypeShot | None = None
        # Settled frame for the next key_press before-shot (cannot capture on LL hook).
        self._pending_pre_key_screenshot: _PendingPreTypeShot | None = None
        self._pending_pre_key_timer: threading.Timer | None = None
        # Chinese IME Enter: delay flush until composition commits, then seal.
        self._pending_ime_commit_timer: threading.Timer | None = None
        # Serialize settle ticks (timer thread) vs cancel/start (capture worker).
        self._before_shot_stop = threading.Event()
        self._before_shot_thread: threading.Thread | None = None
        # Event JSON is patched by the probe timer and by per-step window threads.
        self._event_file_lock = threading.Lock()
        self._window_step_threads: list[threading.Thread] = []
        # text_input vision notify waits until the window step writes signals_after.
        self._pending_text_notify: set[int] = set()
        # Latest event whose after-cache is still the 0.25s sample. The next
        # gesture replaces it with the settle cache copied as that gesture's before.
        self._after_owner_index: int | None = None
        self._after_seals: dict[
            int, tuple[tuple[WindowInfo, ...] | None, dict[str, Any] | None]
        ] = {}
        # Latest finished before-shot per physical monitor (raw RGB in memory).
        # The hook pins by frame_id; the worker JPEG-encodes on adopt.
        # ``_last_settle_frame`` is the most recently published entry (any monitor).
        # The settle probe does not write these.
        self._last_settle_frames: dict[int, _RawBeforeShot] = {}
        self._last_settle_frame: _RawBeforeShot | None = None
        self._before_shot_rr_index: int = 0
        self._settle_pins: dict[int, int] = {}
        self._before_shot_frame_id: int = 0
        # Monitor rectangles so a click can match a settle sample without grabbing.
        self._pre_click_monitors: tuple[tuple[int, int, int, int, int], ...] = ()
        self._pre_click_stop = threading.Event()
        # Window list and UI Automation. Separate from the settle-probe timer.
        self._pre_click_context_thread: threading.Thread | None = None
        self._context_epoch = 0
        self._window_refresh_lock = threading.Lock()
        # Top-level windows captured with that frame; mouse-down reuses this as
        # windows_before so EnumWindows never runs on the LL hook.
        self._last_settle_windows: tuple[WindowInfo, ...] | None = None
        self._last_settle_signals: dict[str, Any] | None = None
        # First scan of a recording. Hooks start before it finishes; an action
        # that latched an empty cache uses this list once the worker reaches it.
        self._settle_windows_ready = threading.Event()
        self._start_windows: tuple[WindowInfo, ...] | None = None
        self._start_signals: dict[str, Any] | None = None
        self._slow_signal_mono: float = 0.0
        self._left_press_signals: dict[int, dict[str, Any] | None] = {}
        # Wall time of each left press, so a step's after-read can be bounded by
        # the next press even before that next step is recorded.
        self._left_press_walls: list[float] = []
        # Wall time of each left release. A scroll read taken before the previous
        # release may predate that gesture's drag, so it is no "before" for the
        # next press.
        self._left_release_walls: list[float] = []
        self._right_press_signals: dict[int, dict[str, Any] | None] = {}
        self._pending_signals_before: dict[str, Any] | None = None
        self._pending_right_signals_before: dict[str, Any] | None = None
        self._last_pointer_cursor_xy: tuple[int, int] | None = None
        # UIA focused snapshot from the last gesture boundary; used to recover
        # typing when WH_KEYBOARD_LL silently stops delivering key callbacks.
        self._focus_baseline_signals: dict[str, Any] | None = None
        # Name of the list_item under the latest left press (idle EFP). A pick
        # rewrites the owning field's value without keystrokes.
        self._last_press_list_item_name: str | None = None
        self._focus_baseline_list_item_name: str | None = None
        # Cursor of the last combobox press, as seen by the window-step worker.
        self._popup_opener_combo_xy: tuple[int, int] | None = None
        # Cursor + Name of the last date-input press (its picker popup's opener).
        self._popup_opener_date: tuple[tuple[int, int], str] | None = None
        self._keys_seen_since_last_gesture: bool = False
        self._last_key_callback_monotonic: float | None = None
        self._keyboard_restart_mono: float | None = None
        self._event_queue: queue.Queue[object] = queue.Queue()
        self._worker_thread: threading.Thread | None = None
        self._on_event: Callable[[RecordedEvent], None] | None = None
        # Optional Esc handler (e.g. mid-replay re-record cancel) — no second hook.
        self._on_escape_cancel: Callable[[], None] | None = None
        # Settle-UIA LED + idle ElementFromPoint label (hub marshals to Tk).
        self._on_uia_status: Callable[[dict[str, Any]], None] | None = None
        self._uia_status_state: str = "red"
        self._uia_status_after_index: int | None = None
        self._uia_status_efp_name: str = ""
        self._uia_status_efp_value: str = ""
        self._uia_status_efp_control_type: str = ""
        self._uia_status_efp_scroll: str = ""
        self._uia_status_efp_pending: bool = False
        self._uia_status_efp_parent: str = ""
        # Active background UIA work for the LED strip (EFP).
        # Insertion-ordered; keys are short labels shown on the overlay.
        self._uia_bg_active: dict[str, bool] = {}
        self._idle_efp_generation: int = 0
        self._idle_efp_timer: threading.Timer | None = None
        # Last idle probe used to re-evaluate LED after EFP.
        self._idle_efp_cursor_xy: tuple[int, int] | None = None
        self._idle_efp_probed_name: str = ""
        self._idle_efp_probed_value: str = ""
        self._idle_efp_probed_control_type: str = ""
        # Full idle ElementFromPoint payload for press-time EFP fallback.
        self._idle_efp_payload: dict[str, Any] | None = None
        self._finalizing = False
        # True when ``start()`` created a new folder; empty stop may delete it.
        # Continue-into-existing recordings keep the folder even with no new steps.
        self._created_run_dir = False

    def set_on_event(self, callback: Callable[[RecordedEvent], None] | None) -> None:
        self._on_event = callback

    def set_on_escape_cancel(
        self, callback: Callable[[], None] | None
    ) -> None:
        """When set, Esc invokes ``callback`` instead of recording a key_press."""
        with self._lock:
            self._on_escape_cancel = callback

    def set_on_uia_status(
        self, callback: Callable[[dict[str, Any]], None] | None
    ) -> None:
        """Receive settle-UIA LED state and idle ElementFromPoint Name/Value."""
        self._on_uia_status = callback

    def is_active(self) -> bool:
        with self._lock:
            return self._accepting_input

    def is_finalizing(self) -> bool:
        with self._lock:
            return self._finalizing

    def event_count(self) -> int:
        with self._lock:
            return len(self._events)

    def run_dir(self) -> Path | None:
        with self._lock:
            return self._run_dir

    @staticmethod
    def _efp_name_value_pair(
        payload: dict[str, Any] | None,
    ) -> tuple[str, str]:
        if not isinstance(payload, dict):
            return "", ""
        return (
            str(payload.get("name") or "").strip(),
            str(payload.get("value") or "").strip(),
        )

    @staticmethod
    def _efp_payload_is_empty_leaf_sidecar(payload: dict[str, Any] | None) -> bool:
        """True for an empty-label concrete UIA leaf (e.g. WinForms icon button).

        Excludes containers (``group``/``pane``/``list``/``window``) so idle
        hover only latches an actual control leaf for YOLO+OCR verify sidecars.
        """
        if not isinstance(payload, dict):
            return False
        from src.recorder.uia_probe import efp_payload_screen_bbox_xywh
        from src.recorder.uia_probe.labels import _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES

        control_type = str(payload.get("control_type") or "").strip().lower()
        if control_type not in _EFP_USABLE_LABELED_LEAF_CONTROL_TYPES:
            return False
        return efp_payload_screen_bbox_xywh(payload) is not None

    @staticmethod
    def _efp_payload_usable(payload: dict[str, Any] | None) -> bool:
        name, value = RecordingSession._efp_name_value_pair(payload)
        if name or value:
            return True
        return RecordingSession._efp_payload_is_empty_leaf_sidecar(payload)

    @staticmethod
    def _idle_efp_reusable_for_press(
        idle: dict[str, Any] | None,
        click_window: ClickWindowInfo | None,
    ) -> bool:
        """True when near-press idle EFP may skip a live probe on this press.

        Usable Name/Value alone is not enough over a flyout: idle may still be
        Explorer Items View behind ``快顯主機`` (bbox covers the popup). Those
        leaves must not block the flyout-scoped live EFP probe.
        """
        if not RecordingSession._efp_payload_usable(idle):
            return False
        if click_window is None or not bool(click_window.is_flyout):
            return True
        from src.recorder.uia_probe import (
            efp_payload_belongs_to_flyout,
            efp_payload_is_behind_flyout_fallthrough,
        )

        hwnd = int(click_window.hwnd or 0)
        flyout_hwnd = hwnd if hwnd > 0 else None
        if efp_payload_is_behind_flyout_fallthrough(idle, flyout_hwnd):
            return False
        if not efp_payload_belongs_to_flyout(idle):
            return False
        return True



