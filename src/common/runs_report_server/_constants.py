"""API route patterns, field limits, and editable event kinds."""

from __future__ import annotations

import re
from pathlib import Path



# Allow Unicode folder names (CJK, spaces); reject path separators and Windows-illegal chars.
_RUN_ID_ILLEGAL_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]')
_RUN_ID_MAX_LEN = 191
_DELETE_PATH_RE = re.compile(r"^/api/runs/([^/]+)/delete/?$")
_BUG_PATH_RE = re.compile(r"^/api/runs/([^/]+)/bug/?$")
_RENAME_PATH_RE = re.compile(r"^/api/runs/([^/]+)/rename/?$")
_REBUILD_PATH_RE = re.compile(r"^/api/runs/([^/]+)/rebuild/?$")
_LANDMARKS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/landmarks/?$"
)
_EVENT_DELETE_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/delete/?$"
)
_EVENTS_BULK_DELETE_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/delete/?$"
)
_EVENT_TEXT_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/text/?$"
)
_EVENT_EXPECTED_OUTCOME_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/expected_outcome/?$"
)
_EVENT_VERIFY_CONDITIONS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/verify_conditions/?$"
)
_RECORDING_VERIFICATIONS_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/verifications/?$"
)
_EVENT_INSTRUCTION_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/instruction/?$"
)
_EVENT_CHAR_TARGET_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/char_target/?$"
)
_EVENT_STEP_FAIL_POLICY_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/step_fail_policy/?$"
)
_EVENT_YOLO_OCR_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/yolo_ocr/?$"
)
_EVENT_PICK_TARGET_PATH_RE = re.compile(
    r"^/api/runs/([^/]+)/events/(\d+)/pick_target/?$"
)
_EVENT_ADD_PATH_RE = re.compile(r"^/api/runs/([^/]+)/events/add/?$")
_TYPED_TEXT_MAX_LEN = 8192
_EXPECTED_OUTCOME_MAX_LEN = 8192
_INSTRUCTION_MAX_LEN = 8192
_ADDABLE_EVENT_KINDS = frozenset(
    {
        "click",
        "double_click",
        "right_click",
        "text_input",
        "key_press",
        "hotkey",
        "scroll",
        "wait",
        "condition",
        "manual",
    }
)
_CHAR_TARGET_EVENT_KINDS = frozenset(
    {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "hold",
    }
)

# Default destination for "report bug" zip copies (Windows UNC share).
BUG_REPORT_SHARE_DIR = Path(r"\\192.168.0.9\Joseph\CUA-BUG")
