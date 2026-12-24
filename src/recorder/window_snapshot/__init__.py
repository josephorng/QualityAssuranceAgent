"""Windows top-level window snapshots: enumerate, diff around pointer events, verify, and match click windows. The implementation is split across this package."""

from __future__ import annotations

from src.recorder.window_snapshot._constants import (
    _CAPTION_HIT_SLACK_PX,
    _SW_MAXIMIZE,
    _SW_RESTORE,
    WINDOW_SETTLE_DELAY_S,
    WINDOW_SETTLE_TITLE_BAR_DELAY_S,
)
from src.recorder.window_snapshot.caption_buttons import (
    caption_button_bounds_for_window,
    caption_button_role_at_point,
    click_hits_caption_buttons,
    dwm_caption_button_bounds,
    HTCLOSE,
    HTMAXBUTTON,
    HTMINBUTTON,
    _nchittest_coord_fits,
    _nchittest_lparam,
    sample_caption_nchittest,
)
from src.recorder.window_snapshot.click_window import (
    find_matching_click_window,
    is_desktop_shell_click_window,
    resolve_click_window,
    sample_foreground_click_window,
)
from src.recorder.window_snapshot.click_window_screen import (
    ensure_recorded_click_window_maximized,
    ensure_recorded_click_window_on_screen,
)
from src.recorder.window_snapshot.diff import (
    diff_snapshots,
    diff_snapshots_with_debug,
    settle_delay_for_click,
)
from src.recorder.window_snapshot.ocr_roi import (
    resolve_live_ocr_roi_local,
    resolve_ocr_roi_local,
    resolve_recorded_ocr_roi_local,
)
from src.recorder.window_snapshot.snapshot import (
    _attach_process_names,
    snapshot_top_level_windows,
    window_at_point,
    _window_info_from_hwnd,
)
from src.recorder.window_snapshot.title_bar_close import (
    close_click_is_title_bar,
    _from_title_bar_close,
)
from src.recorder.window_snapshot.types import (
    ClickWindowInfo,
    WindowInfo,
    WindowStateChange,
)
from src.recorder.window_snapshot.verify_entries import (
    is_agent_app_minimize,
    is_agent_app_restore,
    should_ignore_window_change,
)
from src.recorder.window_snapshot.verify_predicate import (
    analysis_uses_chrome_window_tool,
    build_window_verify_predicate,
    foreground_identities_from_debug,
    limit_appeared_to_later_foreground,
    limit_disappeared_absent_from_next_before,
    limit_state_to_step_windows,
    omit_click_window_for_chrome_tools,
    omit_foreground_when_structural,
    window_verify_from_debug,
    window_verify_has_assertions,
)
from src.recorder.window_snapshot.verify_satisfied import (
    disappeared_windows_still_present,
    omit_appeared_for_next_skip_on_fail,
    window_verify_satisfied,
)
from src.recorder.window_snapshot.verify_selectors import (
    click_window_identity_from_tool_calls,
    effective_window_verify_predicate,
    filter_disabled_window_verify,
    normalize_window_verify_disabled,
    omit_click_window_from_tool_calls,
    window_verify_condition_enabled,
)
from src.recorder.window_snapshot.win32 import _process_name_for_pid, _window_class_name
from src.recorder.window_snapshot.window_change import (
    expected_outcome_for_window_change,
    format_window_change_hint,
    instruction_for_window_change,
    reconcile_window_change_with_signals,
    resolve_window_change,
)

__all__ = [
    "analysis_uses_chrome_window_tool",
    "_attach_process_names",
    "build_window_verify_predicate",
    "caption_button_bounds_for_window",
    "caption_button_role_at_point",
    "_CAPTION_HIT_SLACK_PX",
    "click_hits_caption_buttons",
    "click_window_identity_from_tool_calls",
    "ClickWindowInfo",
    "close_click_is_title_bar",
    "diff_snapshots",
    "diff_snapshots_with_debug",
    "disappeared_windows_still_present",
    "dwm_caption_button_bounds",
    "effective_window_verify_predicate",
    "ensure_recorded_click_window_maximized",
    "ensure_recorded_click_window_on_screen",
    "expected_outcome_for_window_change",
    "filter_disabled_window_verify",
    "find_matching_click_window",
    "foreground_identities_from_debug",
    "format_window_change_hint",
    "_from_title_bar_close",
    "HTCLOSE",
    "HTMAXBUTTON",
    "HTMINBUTTON",
    "instruction_for_window_change",
    "is_agent_app_minimize",
    "is_agent_app_restore",
    "is_desktop_shell_click_window",
    "limit_appeared_to_later_foreground",
    "limit_disappeared_absent_from_next_before",
    "limit_state_to_step_windows",
    "_nchittest_coord_fits",
    "_nchittest_lparam",
    "normalize_window_verify_disabled",
    "omit_appeared_for_next_skip_on_fail",
    "omit_click_window_for_chrome_tools",
    "omit_click_window_from_tool_calls",
    "omit_foreground_when_structural",
    "_process_name_for_pid",
    "reconcile_window_change_with_signals",
    "resolve_click_window",
    "resolve_live_ocr_roi_local",
    "resolve_ocr_roi_local",
    "resolve_recorded_ocr_roi_local",
    "resolve_window_change",
    "sample_caption_nchittest",
    "sample_foreground_click_window",
    "settle_delay_for_click",
    "should_ignore_window_change",
    "snapshot_top_level_windows",
    "_SW_MAXIMIZE",
    "_SW_RESTORE",
    "window_at_point",
    "_window_class_name",
    "_window_info_from_hwnd",
    "WINDOW_SETTLE_DELAY_S",
    "WINDOW_SETTLE_TITLE_BAR_DELAY_S",
    "window_verify_condition_enabled",
    "window_verify_from_debug",
    "window_verify_has_assertions",
    "window_verify_satisfied",
    "WindowInfo",
    "WindowStateChange",
]
