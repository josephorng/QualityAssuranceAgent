"""Changed-only signals stored beside the window-list verify predicate.

Light reads (foreground, window under the cursor, clipboard, caret) run with
the window snapshot, off the mouse hook. UI Automation runs only for the click,
type, scroll, or drag step that needs it, and again on replay only when the
recorded predicate contains that field.

Scroll position prefers RangeValue raw ``Value`` on a ScrollBar host (stored
under ``scroll`` with ``scroll_source=range_value``, Min/Max ignored). When no
RangeValue is present, ValuePattern ``CurrentValue`` on the ScrollBar host is
used (``scroll_source=value_pattern``; old WinForms bars store position there).
When neither is present, ScrollPattern ``vertical`` / ``horizontal`` percents
are used (``scroll_source=scroll_pattern``).
"""

from __future__ import annotations

from src.recorder.verify_signals._constants import (
    CLICK_KINDS,
    _EXPAND_LEAF,
    SCROLL_POSITION_KINDS,
    SCROLL_SOURCE_RANGE_VALUE,
    SCROLL_SOURCE_SCROLL_PATTERN,
    SCROLL_SOURCE_VALUE_PATTERN,
    _STATE_SYSTEM_COLLAPSED,
    _UIA_EXPAND_COLLAPSE_PATTERN,
    _UIA_EXPAND_DO_COLLAPSE,
    _UIA_EXPAND_DO_EXPAND,
    _UIA_EXPAND_GET_STATE,
    _UIA_LEGACY_DO_DEFAULT_ACTION,
    _UIA_LEGACY_GET_STATE,
    _UIA_LEGACY_IACCESSIBLE_PATTERN,
    _UIA_SELECTION_GET_IS_SELECTED,
    _UIA_SELECTION_ITEM_PATTERN,
)
from src.recorder.verify_signals.assertions import (
    canonicalize_scroll_percents,
    _scroll_assertion_satisfied,
    signal_assertions_satisfied,
)
from src.recorder.verify_signals.capture_signals import (
    capture_fast_signals,
    capture_replay_after_signals,
    capture_slow_signals,
    capture_step_signals,
    _cursor_xy,
    read_uia_for_kind,
)
from src.recorder.verify_signals.combo_set import set_combo_value
from src.recorder.verify_signals.expand_set import (
    _apply_expand_state_set,
    set_expand_state,
)
from src.recorder.verify_signals.identity import (
    identity_from_click_window,
    identity_from_window,
    identity_matches_recorded,
    _point_identity,
    _root_hwnd,
    sample_debug_foreground_rect,
)
from src.recorder.verify_signals.pins import (
    last_combo_pin_xy,
    last_committed_combo_value,
    last_scroll_pin_xy,
    last_scroll_thumb_refresh_xy,
    note_committed_combo_from_signals,
    point_window_is_combolbox,
    remember_committed_combo_value,
    remember_scroll_pin,
    remember_scroll_thumb_refresh_xy,
    strip_combo_if_combolbox,
)
from src.recorder.verify_signals.samples import (
    combo_popup_open_at,
    read_combo_sample,
    read_scroll_percents,
    read_scroll_sample,
    scroll_target_xy,
)
from src.recorder.verify_signals.scroll_format import (
    format_scroll_percent_instruction_token,
    format_scroll_percent_label,
    _range_value_absolute_from_percent,
    recorded_scroll_axis_targets,
    scroll_percent_drag_endpoints,
    scroll_source_uses_absolute_value,
    scrollbar_drag_scroll_percent_instruction,
    scrollbar_drag_scroll_value_instruction,
)
from src.recorder.verify_signals.scroll_host import (
    _descend_scroll_host,
    latest_scroll_host,
    note_scroll_host_observation,
    resolve_scroll_host_bbox,
    _scroll_host_candidate_rows,
    _scroll_host_children,
    _scroll_host_obs,
    _scroll_host_supports,
    _search_scroll_host,
)
from src.recorder.verify_signals.scroll_observations import (
    latest_scroll_observation,
    note_scroll_observation,
    _scroll_obs,
)
from src.recorder.verify_signals.scroll_position import (
    _collect_scroll_position,
    _collect_scroll_position_host,
    _uia_is_scrollbar_control,
    _uia_range_value_axis_value,
    _uia_value_pattern_axis_value,
)
from src.recorder.verify_signals.scroll_set import set_scroll_percents
from src.recorder.verify_signals.scroll_thumb import (
    _click_scroll_thumb_refresh,
    _resolve_absolute_set_thumb_click,
)
from src.recorder.verify_signals.spin_edit import edit_value_at
from src.recorder.verify_signals.uia_patterns import (
    _uia_control_state,
    _uia_control_type_id,
    _uia_element_xywh,
    _uia_expand_state,
    _uia_focused_root_hwnd,
    _uia_focused_value,
    _uia_get_pattern,
    _uia_parent,
    _uia_range_value_raw,
    _uia_scroll_pattern_percents,
    _uia_value_pattern_current,
)
from src.recorder.verify_signals.uia_read import read_uia_fields
from src.recorder.verify_signals.verify_fields import (
    _combo_verify_field,
    focused_values_match,
    omit_focused_value_unrelated_to_typed_text,
    predicate_has_ready_assertions,
    predicate_has_signal_assertions,
    READY_FOCUSED_UNVERIFIED_KEY,
    signal_verify_fields,
    split_window_verify_ready,
    text_input_ready_fields,
)
from src.recorder.verify_signals.win32_reads import (
    _process_names_by_pid,
    _read_clipboard,
)

__all__ = [
    "_apply_expand_state_set",
    "canonicalize_scroll_percents",
    "capture_fast_signals",
    "capture_replay_after_signals",
    "capture_slow_signals",
    "capture_step_signals",
    "CLICK_KINDS",
    "_click_scroll_thumb_refresh",
    "_collect_scroll_position",
    "_collect_scroll_position_host",
    "combo_popup_open_at",
    "_combo_verify_field",
    "_cursor_xy",
    "_descend_scroll_host",
    "edit_value_at",
    "_EXPAND_LEAF",
    "focused_values_match",
    "format_scroll_percent_instruction_token",
    "format_scroll_percent_label",
    "identity_from_click_window",
    "identity_from_window",
    "identity_matches_recorded",
    "last_combo_pin_xy",
    "last_committed_combo_value",
    "last_scroll_pin_xy",
    "last_scroll_thumb_refresh_xy",
    "latest_scroll_host",
    "latest_scroll_observation",
    "note_committed_combo_from_signals",
    "note_scroll_host_observation",
    "note_scroll_observation",
    "omit_focused_value_unrelated_to_typed_text",
    "_point_identity",
    "point_window_is_combolbox",
    "predicate_has_ready_assertions",
    "predicate_has_signal_assertions",
    "_process_names_by_pid",
    "_range_value_absolute_from_percent",
    "_read_clipboard",
    "read_combo_sample",
    "read_scroll_percents",
    "read_scroll_sample",
    "read_uia_fields",
    "read_uia_for_kind",
    "READY_FOCUSED_UNVERIFIED_KEY",
    "recorded_scroll_axis_targets",
    "remember_committed_combo_value",
    "remember_scroll_pin",
    "remember_scroll_thumb_refresh_xy",
    "_resolve_absolute_set_thumb_click",
    "resolve_scroll_host_bbox",
    "_root_hwnd",
    "sample_debug_foreground_rect",
    "_scroll_assertion_satisfied",
    "_scroll_host_candidate_rows",
    "_scroll_host_children",
    "_scroll_host_obs",
    "_scroll_host_supports",
    "_scroll_obs",
    "scroll_percent_drag_endpoints",
    "SCROLL_POSITION_KINDS",
    "SCROLL_SOURCE_RANGE_VALUE",
    "SCROLL_SOURCE_SCROLL_PATTERN",
    "scroll_source_uses_absolute_value",
    "SCROLL_SOURCE_VALUE_PATTERN",
    "scroll_target_xy",
    "scrollbar_drag_scroll_percent_instruction",
    "scrollbar_drag_scroll_value_instruction",
    "_search_scroll_host",
    "set_combo_value",
    "set_expand_state",
    "set_scroll_percents",
    "signal_assertions_satisfied",
    "signal_verify_fields",
    "split_window_verify_ready",
    "_STATE_SYSTEM_COLLAPSED",
    "strip_combo_if_combolbox",
    "text_input_ready_fields",
    "_uia_control_state",
    "_uia_control_type_id",
    "_uia_element_xywh",
    "_UIA_EXPAND_COLLAPSE_PATTERN",
    "_UIA_EXPAND_DO_COLLAPSE",
    "_UIA_EXPAND_DO_EXPAND",
    "_UIA_EXPAND_GET_STATE",
    "_uia_expand_state",
    "_uia_focused_root_hwnd",
    "_uia_focused_value",
    "_uia_get_pattern",
    "_uia_is_scrollbar_control",
    "_UIA_LEGACY_DO_DEFAULT_ACTION",
    "_UIA_LEGACY_GET_STATE",
    "_UIA_LEGACY_IACCESSIBLE_PATTERN",
    "_uia_parent",
    "_uia_range_value_axis_value",
    "_uia_range_value_raw",
    "_uia_scroll_pattern_percents",
    "_UIA_SELECTION_GET_IS_SELECTED",
    "_UIA_SELECTION_ITEM_PATTERN",
    "_uia_value_pattern_axis_value",
    "_uia_value_pattern_current",
]
