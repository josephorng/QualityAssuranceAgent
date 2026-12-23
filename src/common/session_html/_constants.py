"""File names, labels, and CSV columns shared by the report pages."""

from __future__ import annotations

import re



_HTML_NAME = "session_steps.html"
_RECORDING_HTML_NAME = "recording_steps.html"
_INDEX_HTML_NAME = "index.html"
_RUN_FOLDER_TS_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}_(\d{8})_(\d{6})_\d+$")
_HAND_OP_PREFIX = "動作 "
_UNGROUPED_GOAL = "未分類動作"
_FALLBACK_GOAL = "手部動作"
_RECORDING_KIND_LABELS = {
    "click": "點擊",
    "double_click": "雙擊",
    "triple_click": "連按3下",
    "right_click": "右鍵點擊",
    "middle_click": "中鍵點擊",
    "hold": "按住",
    "drag": "拖曳",
    "scroll": "捲動",
    "text_input": "輸入文字",
    "key": "按鍵",
    "key_press": "按鍵",
    "hotkey": "快捷鍵",
    "wait": "等待",
    "condition": "條件",
    "manual": "自訂指令",
}
_RECORDING_LAST_STEP_WAIT_SECONDS = 3

# Column order written by ``src.hand.module`` via ``append_csv_row``; used as a fallback for
# older ``hand.csv`` files that were saved without a header row.
_HAND_CSV_FIELDS = [
    "timestamp",
    "action",
    "args",
    "ok",
    "screenshot_name",
    "screenshot_before_path",
    "screenshot_after_path",
    "message",
    # Trailing so headerless legacy rows still map ``message`` correctly.
    "focus_rect_after",
    "foreground_rect_after",
]
