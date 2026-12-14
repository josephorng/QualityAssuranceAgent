from __future__ import annotations

import ast
import csv
import json
import os
import re
from datetime import datetime, timezone
from difflib import SequenceMatcher
from html import escape, unescape
from math import ceil
from pathlib import Path
from typing import Any
from urllib.parse import quote

from src.common.run_state import parse_step_artifact_stem, step_filenames_are_one_based
from src.common.script_helper import (
    _load_json_dict,
    recording_event_json_paths,
    script_display_name,
)
from src.common.session_report import (
    _queue_script_name_from_run_log,
    _resolve_script_metadata,
    _resolve_started_at_utc,
)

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

_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
  margin: 0; padding: 2rem; line-height: 1.5;
  background: #f5f6f8; color: #1f2328;
}
h1 { font-size: 1.6rem; margin: 0 0 .25rem; }
.intro { color: #57606a; margin: 0 0 1.5rem; }
.nav {
  display: flex; flex-wrap: wrap; align-items: center; gap: .75rem;
  margin: 0 0 1rem;
}
.nav a { color: #0969da; text-decoration: none; font-weight: 600; }
.nav a:hover { text-decoration: underline; }
.nav-actions {
  display: inline-flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin-left: auto;
}
.rebuild-page {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .25rem .65rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.rebuild-page:hover:not(:disabled) { background: #ddf4ff; color: #0969da; border-color: #54aeff; }
.rebuild-page:disabled { opacity: .45; cursor: wait; }
.delete-page {
  appearance: none; border: 1px solid #ff8182; background: #ffebe9;
  cursor: pointer; border-radius: 6px; padding: .25rem .65rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #cf222e;
}
.delete-page:hover:not(:disabled) { background: #ffd7d5; }
.delete-page:disabled { opacity: .45; cursor: wait; }
.instruction-group {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  padding: 0; margin: 0 0 1.25rem;
  box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.instruction-group > summary {
  display: flex; align-items: flex-start; gap: .75rem;
  cursor: pointer; user-select: none; list-style: none;
  padding: 1rem 1.5rem; font-size: 1.05rem; font-weight: 600;
}
.instruction-group > summary::-webkit-details-marker { display: none; }
.instruction-group > summary::before {
  content: "▶"; flex: 0 0 auto; font-size: .7rem; color: #57606a;
  transition: transform .15s ease; margin-top: .35rem;
}
.instruction-group[open] > summary::before { transform: rotate(90deg); }
.instruction-group > summary .instruction-summary-main {
  flex: 1 1 auto; min-width: 0;
  display: flex; flex-direction: column; gap: .4rem;
}
.instruction-group > summary .instruction-summary-top {
  display: flex; flex-wrap: wrap; align-items: center; gap: .45rem .55rem;
}
.instruction-group > summary .instruction-summary-line {
  display: flex; align-items: flex-start; gap: .45rem; min-width: 0;
}
.instruction-group > summary .instruction-number {
  flex: 0 0 auto; color: #57606a; font-variant-numeric: tabular-nums;
  line-height: 1.4;
}
.instruction-group > summary .instruction-title {
  flex: 1 1 auto; min-width: 0; line-height: 1.4; word-break: break-word;
}
.instruction-group > summary .instruction-summary-text {
  display: flex; flex-direction: column; gap: .2rem; min-width: 0;
}
.instruction-group > summary .instruction-expected {
  font-size: .82rem; font-weight: 500; color: #57606a; line-height: 1.35;
}
.instruction-group > summary .instruction-yolo-twin {
  font-size: .82rem; font-weight: 500; color: #57606a; line-height: 1.35;
}
.instruction-group > summary .instruction-verify-miss {
  font-size: .82rem; font-weight: 700; color: #cf222e; line-height: 1.35;
}
.instruction-group > summary .instruction-expected-empty {
  color: #8c959f; font-style: italic;
}
.instruction-group > summary .instruction-badges {
  display: inline-flex; flex-wrap: wrap; gap: .35rem; align-items: center;
}
.instruction-group > summary .step-time {
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
  font-variant-numeric: tabular-nums;
  font-weight: 600;
}
.instruction-group > summary .instruction-summary-actions {
  display: inline-flex; flex-wrap: wrap; gap: .35rem; align-items: center;
  margin-left: auto;
}
.instruction-group[open] > summary { border-bottom: 1px solid #d0d7de; }
.copy-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.copy-instruction:hover { background: #eaeef2; color: #1f2328; }
.copy-instruction.copied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.delete-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.delete-instruction:hover { background: #ffebe9; color: #cf222e; border-color: #ff8182; }
.delete-instruction:disabled { opacity: .45; cursor: not-allowed; }
.add-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.add-instruction:hover { background: #ddf4ff; color: #0969da; border-color: #54aeff; }
.add-wait-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .2rem .55rem;
  font-size: .75rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a; flex: 0 0 auto;
}
.add-wait-instruction:hover { background: #fff8c5; color: #9a6700; border-color: #d4a72c; }
.add-wait-instruction:disabled { opacity: .45; cursor: not-allowed; }
.collapse-row {
  display: flex; justify-content: center; align-items: center;
  padding: 0 1.5rem .85rem;
}
.collapse-instruction {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .25rem .7rem;
  font-size: .7rem; line-height: 1; font-family: inherit;
  color: #57606a; flex: 0 0 auto;
}
.collapse-instruction:hover { background: #eaeef2; color: #1f2328; }
.recording-toolbar {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin: 0 0 1.25rem;
}
.recording-toolbar .select-all-steps-label {
  display: inline-flex; align-items: center; gap: .4rem;
  font-size: .85rem; font-weight: 600; color: #57606a; cursor: pointer;
  user-select: none; margin-right: .15rem;
}
.recording-toolbar .select-all-steps-label input { margin: 0; }
.recording-toolbar .bulk-step-count {
  color: #57606a; font-size: .85rem; min-width: 5rem;
}
.bulk-delete-steps {
  appearance: none; border: 1px solid #ff8182; background: #ffebe9;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #cf222e;
}
.bulk-delete-steps:hover:not(:disabled) { background: #ffd7d5; }
.bulk-delete-steps:disabled { opacity: .45; cursor: not-allowed; }
.instruction-group.selected {
  border-color: #0969da;
  box-shadow: 0 0 0 1px #0969da, 0 1px 2px rgba(0,0,0,.04);
}
.instruction-group > summary .select-step {
  flex: 0 0 auto; margin: 0; cursor: pointer;
}
.instruction-group > summary .verify-step {
  flex: 0 0 auto; display: inline-flex; align-items: center; gap: .3rem;
  margin: 0; font-size: .75rem; font-weight: 600; color: #57606a;
  cursor: pointer; user-select: none; white-space: nowrap;
}
.instruction-group > summary .verify-step input {
  margin: 0; cursor: pointer;
}
.instruction-group > summary .verify-step:hover { color: #1f2328; }
@media (max-width: 720px) {
  .instruction-group > summary .instruction-summary-actions {
    margin-left: 0; width: 100%;
  }
}
.copy-all-instructions {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.copy-all-instructions:hover:not(:disabled) { background: #eaeef2; color: #1f2328; }
.copy-all-instructions:disabled { opacity: .45; cursor: not-allowed; }
.copy-all-instructions.copied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.rename-recording {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #57606a;
}
.rename-recording:hover:not(:disabled) { background: #eaeef2; color: #1f2328; }
.add-recording-step {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.add-recording-step:hover { background: #b6e3ff; }
.landmarks {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.landmarks.is-dirty {
  border-color: #0969da; background: #f0f7ff;
}
.landmarks-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.landmarks-groups {
  display: flex; flex-wrap: wrap; align-items: flex-start;
  gap: .85rem 1.25rem; margin: 0 0 .65rem;
}
.landmarks-group {
  margin: 0; flex: 1 1 14rem; min-width: 12rem; max-width: 100%;
}
.landmarks-group-label {
  margin: 0 0 .35rem; font-size: .8rem; font-weight: 600; color: #8c959f;
}
.landmarks-side-groups {
  display: flex; flex-direction: column; gap: .35rem;
}
.landmarks-side-group {
  margin: 0; border: 1px solid #d8dee4; border-radius: 6px; background: #fff;
}
.landmarks-side-group > summary {
  display: flex; align-items: center; gap: .35rem;
  cursor: pointer; user-select: none; list-style: none;
  margin: 0; padding: .3rem .45rem;
  font-size: .75rem; font-weight: 700; color: #57606a;
}
.landmarks-side-group > summary::-webkit-details-marker { display: none; }
.landmarks-side-group > summary::before {
  content: "▶"; flex: 0 0 auto; font-size: .65rem; color: #8c959f;
  transition: transform .15s ease;
}
.landmarks-side-group[open] > summary::before { transform: rotate(90deg); }
.landmarks-side-group > summary .landmarks-side-count {
  margin-left: auto; font-weight: 600; color: #8c959f;
}
.landmarks-side-group > summary .landmarks-side-count.has-selected {
  color: #0969da;
}
.landmarks-side-group .landmarks-list {
  padding: 0 .45rem .4rem;
}
.landmarks-list {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: .25rem;
}
.landmarks-list label {
  display: flex; align-items: flex-start; gap: .45rem;
  font-size: .85rem; font-weight: 500; cursor: pointer; color: #1f2328;
}
.landmarks-list input { margin-top: .2rem; flex: 0 0 auto; }
.apply-landmarks {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.apply-landmarks:hover:not(:disabled) { background: #b6e3ff; }
.apply-landmarks:disabled { opacity: .45; cursor: not-allowed; }
.apply-landmarks.dirty:not(:disabled) {
  box-shadow: 0 0 0 2px rgba(9, 105, 218, 0.28);
}
.apply-landmarks.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.landmarks-status {
  display: inline-block; margin-left: .5rem;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.landmarks-status.pending { color: #0969da; }
.landmarks-status.error { color: #cf222e; }
.vision-retry {
  margin: 0 1.5rem 1rem; padding: .75rem .9rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.vision-retry.failed { border-color: #eac54f; background: #fff8c5; }
.vision-retry-title { font-weight: 600; margin: 0 0 .35rem; }
.vision-retry-note { margin: 0 0 .6rem; color: #57606a; font-size: .85rem; }
.rerun-yolo-ocr {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.rerun-yolo-ocr:hover:not(:disabled) { background: #b6e3ff; }
.rerun-yolo-ocr:disabled { opacity: .45; cursor: not-allowed; }
.vision-retry-status {
  margin-left: .6rem; font-size: .8rem; font-weight: 600; color: #57606a;
}
.vision-retry-status.error { color: #cf222e; }
.pick-target {
  margin: 0 1.5rem 1rem; padding: .75rem .9rem;
  border: 1px solid #0969da; border-radius: 8px; background: #ddf4ff;
}
.pick-target-title { font-weight: 600; margin: 0 0 .35rem; }
.pick-target-note { margin: 0 0 .6rem; color: #57606a; font-size: .85rem; }
.pick-target-filter {
  display: block; width: 100%; max-width: 28rem; box-sizing: border-box;
  margin: 0 0 .6rem; padding: .35rem .55rem;
  border: 1px solid #d0d7de; border-radius: 6px; font: inherit;
}
.pick-target-list {
  list-style: none; margin: 0 0 .65rem; padding: 0;
  max-height: 16rem; overflow: auto;
  border: 1px solid #d0d7de; border-radius: 6px; background: #fff;
}
.pick-target-list li { margin: 0; padding: 0; border-bottom: 1px solid #eaeef2; }
.pick-target-list li:last-child { border-bottom: 0; }
.pick-target-list label {
  display: flex; gap: .5rem; align-items: flex-start;
  padding: .4rem .55rem; cursor: pointer; font-size: .85rem;
}
.pick-target-list label:hover { background: #f6f8fa; }
.pick-target-list input { margin-top: .2rem; flex: 0 0 auto; }
.pick-target-list li[hidden] { display: none; }
.apply-pick-target {
  appearance: none; border: 1px solid #0969da; background: #fff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da;
}
.apply-pick-target:hover:not(:disabled) { background: #b6e3ff; }
.apply-pick-target:disabled { opacity: .45; cursor: not-allowed; }
.pick-target-status {
  margin-left: .6rem; font-size: .8rem; font-weight: 600; color: #57606a;
}
.pick-target-status.error { color: #cf222e; }
.typed-text {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.typed-text-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.typed-text-choices {
  display: flex; flex-wrap: wrap; gap: .5rem; margin: 0 0 .5rem;
}
.typed-text-choice {
  appearance: none; border: 1px solid #d0d7de; background: #fff;
  cursor: pointer; border-radius: 6px; padding: .25rem .55rem;
  font-size: .8rem; line-height: 1.3; font-family: inherit; color: #1f2328;
}
.typed-text-choice:hover { border-color: #0969da; background: #f6f8fa; }
.typed-text-choice.selected {
  border-color: #0969da; background: #ddf4ff; font-weight: 600; color: #0969da;
}
.typed-text-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.typed-text-input {
  flex: 1 1 16rem; min-width: 12rem;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-typed-text {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-typed-text:hover:not(:disabled) { background: #b6e3ff; }
.apply-typed-text:disabled { opacity: .45; cursor: not-allowed; }
.apply-typed-text.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.typed-text-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.typed-text-status.error { color: #cf222e; }
.instruction-edit-panels {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 1rem; padding: 0 1.5rem; margin: 0 0 1rem;
}
.expected-outcome {
  margin: 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.expected-outcome-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.expected-outcome-row {
  display: flex; flex-wrap: wrap; align-items: flex-start; gap: .5rem;
}
.expected-outcome-row label {
  display: inline-flex; align-items: center; gap: .35rem;
  font-size: .85rem; color: #1f2328; font-weight: 600;
}
.expected-outcome-input {
  flex: 1 1 16rem; min-width: 12rem; min-height: 2.6rem; resize: vertical;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-expected-outcome {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-expected-outcome:hover:not(:disabled) { background: #b6e3ff; }
.apply-expected-outcome:disabled { opacity: .45; cursor: not-allowed; }
.apply-expected-outcome.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.expected-outcome-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.expected-outcome-status.error { color: #cf222e; }
.verify-conditions {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.verify-conditions-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.verify-conditions-status {
  font-size: .75rem; font-weight: 600; color: #57606a;
}
.verify-conditions-status.error { color: #cf222e; }
.verify-conditions-list {
  list-style: none; margin: 0; padding: 0;
  display: flex; flex-direction: column; gap: .35rem;
}
.verify-condition-row label {
  display: grid; grid-template-columns: auto 8.5rem minmax(0, 1fr);
  gap: .35rem .75rem; align-items: start; cursor: pointer; margin: 0;
}
.verify-condition-row input { margin: .15rem 0 0; cursor: pointer; }
.verify-condition-label {
  color: #57606a; font-size: .8rem; font-weight: 600;
}
.verify-condition-value {
  color: #1f2328; font-size: .9rem; word-break: break-word;
}
.verify-condition-value .mono { font-size: .85rem; }
.verify-condition-row.is-off .verify-condition-value { color: #8c959f; }
.verify-condition-row.is-mismatch {
  margin: 0 -.35rem; padding: .2rem .35rem; border-radius: 6px;
  background: #ffebe9; outline: 1px solid #ff8182;
}
.verify-condition-row.is-mismatch .verify-condition-label,
.verify-condition-row.is-mismatch .verify-condition-value { color: #cf222e; }
.verify-conditions.is-readonly .verify-condition-row.is-mismatch input { accent-color: #cf222e; }
.verify-conditions.is-readonly .verify-condition-row label,
.verify-conditions.is-readonly .verify-condition-row input { cursor: default; }
.verify-conditions-empty {
  margin: 0; color: #57606a; font-size: .9rem;
}
.cached-tool-calls {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.cached-tool-calls-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.cached-tool-calls-list {
  list-style: none; margin: 0; padding: 0;
}
.cached-tool-call {
  margin: 0 0 .75rem; padding: .6rem .75rem;
  border: 1px solid #d0d7de; border-radius: 6px; background: #fff;
}
.cached-tool-call:last-child { margin-bottom: 0; }
.cached-tool-call-title {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
  margin: 0 0 .4rem;
}
.cached-tool-call-name {
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
  font-size: .9rem; font-weight: 700; color: #1f2328;
}
.cached-tool-call .meta { margin: 0 0 .5rem; }
.cached-tool-call .meta dl {
  display: grid; grid-template-columns: 8.5rem minmax(0, 1fr);
  gap: .35rem .75rem; margin: 0;
}
.cached-tool-call .meta dt {
  margin: 0; color: #57606a; font-size: .8rem; font-weight: 600;
}
.cached-tool-call .meta dd {
  margin: 0; color: #1f2328; font-size: .9rem; word-break: break-word;
}
.cached-tool-call .args { margin: 0; }
.cached-tool-calls-empty {
  margin: 0; color: #57606a; font-size: .9rem;
}
.step-instruction {
  margin: 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.step-instruction-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.step-instruction-row {
  display: flex; flex-wrap: wrap; align-items: flex-start; gap: .5rem;
}
.step-instruction-input {
  flex: 1 1 16rem; min-width: 12rem; min-height: 2.6rem; resize: vertical;
  font-family: inherit; font-size: .9rem; line-height: 1.3;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.apply-step-instruction {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-step-instruction:hover:not(:disabled) { background: #b6e3ff; }
.apply-step-instruction:disabled { opacity: .45; cursor: not-allowed; }
.apply-step-instruction.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.step-instruction-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.step-instruction-status.error { color: #cf222e; }
.char-target {
  margin: 0 1.5rem 1rem; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.char-target-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.char-target-row {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem;
}
.char-target-row label {
  display: flex; align-items: flex-start; gap: .45rem;
  font-size: .85rem; font-weight: 500; cursor: pointer; color: #1f2328;
  flex: 1 1 16rem;
}
.char-target-row input { margin-top: .2rem; flex: 0 0 auto; }
.apply-char-target {
  appearance: none; border: 1px solid #0969da; background: #ddf4ff;
  cursor: pointer; border-radius: 6px; padding: .3rem .7rem;
  font-size: .8rem; line-height: 1.2; font-family: inherit;
  font-weight: 600; color: #0969da; flex: 0 0 auto;
}
.apply-char-target:hover:not(:disabled) { background: #b6e3ff; }
.apply-char-target:disabled { opacity: .45; cursor: not-allowed; }
.apply-char-target.applied {
  color: #116329; border-color: #4ac26b; background: #dafbe1;
}
.char-target-status {
  display: inline-block;
  font-size: .75rem; color: #57606a; font-weight: 600;
}
.char-target-status.error { color: #cf222e; }
.add-step-dialog-backdrop {
  display: none; position: fixed; inset: 0; z-index: 40;
  align-items: center; justify-content: center;
  background: rgba(31,35,40,.45); padding: 1.25rem;
}
.add-step-dialog-backdrop.open { display: flex; }
.add-step-dialog {
  width: min(34rem, 100%); max-height: 90vh; overflow: auto;
  background: #fff; color: #1f2328; border-radius: 10px;
  border: 1px solid #d0d7de; box-shadow: 0 8px 24px rgba(0,0,0,.12);
  padding: 1.15rem 1.35rem 1.25rem;
}
.add-step-dialog h2 {
  margin: 0 0 .85rem; font-size: 1.1rem;
}
.add-step-field { margin: 0 0 .75rem; }
.add-step-field label {
  display: block; margin: 0 0 .3rem;
  font-size: .8rem; font-weight: 700; color: #57606a;
}
.add-step-field input,
.add-step-field select,
.add-step-field textarea {
  width: 100%; font-family: inherit; font-size: .9rem;
  padding: .35rem .55rem; border: 1px solid #d0d7de; border-radius: 6px;
  background: #fff; color: #1f2328;
}
.add-step-field textarea { min-height: 4.2rem; resize: vertical; }
.add-step-actions {
  display: flex; justify-content: flex-end; gap: .5rem; margin-top: 1rem;
}
.add-step-actions button {
  appearance: none; border-radius: 6px; padding: .35rem .75rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit; font-weight: 600;
  cursor: pointer;
}
.add-step-cancel {
  border: 1px solid #d0d7de; background: #f6f8fa; color: #57606a;
}
.add-step-cancel:hover { background: #eaeef2; color: #1f2328; }
.add-step-submit {
  border: 1px solid #0969da; background: #ddf4ff; color: #0969da;
}
.add-step-submit:hover:not(:disabled) { background: #b6e3ff; }
.add-step-submit:disabled { opacity: .45; cursor: not-allowed; }
.add-step-status {
  margin: .25rem 0 0; font-size: .8rem; font-weight: 600; color: #57606a;
}
.add-step-status.error { color: #cf222e; }
.hand-ops {
  list-style: disc; margin: 0; padding: 1rem 1.5rem 1.25rem 2.5rem;
}
.hand-op { margin: 0 0 1.25rem; }
.hand-op:last-child { margin-bottom: 0; }
.hand-op-title {
  display: flex; align-items: center; gap: .5rem; flex-wrap: wrap;
  font-weight: 600; margin: 0 0 .75rem;
}
.hand-op-action {
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.smart-cycle-meta { padding: 1rem 1.5rem 0; }
.session-verify {
  margin: 1rem 1.5rem 0; padding: .75rem 1rem;
  border: 1px solid #d0d7de; border-radius: 8px; background: #f6f8fa;
}
.session-verify-title {
  margin: 0 0 .5rem; font-size: .9rem; font-weight: 700; color: #57606a;
}
.session-verify .meta { margin: 0; }
.session-verify .shots { margin-top: .75rem; }
.executed-tools { border-top: 1px solid #d0d7de; }
.executed-tools h3 { font-size: 1rem; margin: 0; padding: 1rem 1.5rem 0; }
.meta { margin: 0 0 1rem; }
.meta dl { display: grid; grid-template-columns: max-content 1fr; gap: .25rem 1rem; margin: 0; }
.meta dt { color: #57606a; font-weight: 600; }
.meta dd { margin: 0; word-break: break-word; white-space: pre-wrap; }
.badge { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.badge.ok { background: #dafbe1; color: #116329; }
.badge.fail { background: #ffebe9; color: #cf222e; }
.badge.neutral { background: #eaeef2; color: #57606a; }
.args { margin: 0 0 1rem; border: 1px solid #d0d7de; border-radius: 6px; background: #f6f8fa; }
.args > summary { cursor: pointer; padding: .5rem .8rem; font-weight: 600; color: #57606a; user-select: none; }
.args[open] > summary { border-bottom: 1px solid #d0d7de; }
.args-table { width: 100%; border-collapse: collapse; font-size: .85rem; }
.args-table th, .args-table td { text-align: left; vertical-align: top; padding: .35rem .8rem; border-top: 1px solid #eaeef2; }
.args-table tr:first-child th, .args-table tr:first-child td { border-top: none; }
.args-table th { width: 30%; color: #57606a; font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-weight: 600; word-break: break-word; }
.args-table td { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; word-break: break-word; white-space: pre-wrap; }
.args-empty { margin: 0; padding: .5rem .8rem; color: #8c959f; }
.shots { display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin-top: 1rem; }
.shot { min-width: 0; }
.shot .label { font-weight: 600; color: #57606a; margin: 0 0 .4rem; font-size: .9rem; }
.shot a { display: block; }
.shot img { width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; }
.shot .missing { color: #8c959f; font-style: italic; }
.playback-frame img { width: 100%; height: auto; border: 1px solid #d0d7de; border-radius: 6px; background: #fff; }
.playback-caption { margin: .75rem 0; font-weight: 600; }
.playback-controls { display: flex; flex-wrap: wrap; gap: .5rem; }
.playback-controls button {
  appearance: none; border: 1px solid #d0d7de; background: #fff;
  border-radius: 6px; padding: .4rem .8rem; font: inherit; font-weight: 600;
  color: #1f2328; cursor: pointer;
}
.playback-controls button:hover { background: #eaeef2; }
.playback-controls button:disabled { color: #8c959f; cursor: default; background: #fff; }
.tabs {
  display: flex; flex-wrap: wrap; gap: .35rem; margin: 0 0 1.25rem;
  border-bottom: 1px solid #d0d7de; padding-bottom: .35rem;
}
.tabs button {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px 6px 0 0; padding: .45rem .9rem;
  font-size: .95rem; font-family: inherit; color: #57606a; font-weight: 600;
}
.tabs button:hover { color: #1f2328; background: #eaeef2; }
.tabs button.active {
  color: #0969da; border-color: #d0d7de #d0d7de #f5f6f8; background: #fff;
  margin-bottom: -1px; border-bottom-color: #fff;
}
.tab-panel[hidden] { display: none; }
.time-profile { margin: 0 0 1.5rem; }
.time-profile-note {
  margin: 0 0 1rem; padding: .65rem .9rem; border-radius: 8px;
  border: 1px solid #d0d7de; background: #f6f8fa; color: #57606a; font-size: .9rem;
}
.time-profile-summary {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(9rem, 1fr));
  gap: .75rem; margin: 0 0 1.25rem;
}
.time-profile-card {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  padding: .85rem 1rem; box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.time-profile-card .label {
  margin: 0 0 .25rem; color: #57606a; font-size: .8rem; font-weight: 600;
}
.time-profile-card .value {
  margin: 0; font-size: 1.25rem; font-weight: 700; font-variant-numeric: tabular-nums;
}
.time-profile h2 {
  font-size: 1.1rem; margin: 0 0 .65rem;
}
.time-profile-table {
  width: 100%; border-collapse: collapse; background: #fff;
  border: 1px solid #d0d7de; border-radius: 10px; overflow: hidden;
  box-shadow: 0 1px 2px rgba(0,0,0,.04); margin: 0 0 1.25rem;
}
.time-profile-table th, .time-profile-table td {
  text-align: left; vertical-align: top; padding: .65rem .9rem;
  border-top: 1px solid #d0d7de; font-size: .9rem;
}
.time-profile-table thead th {
  border-top: none; background: #f6f8fa; color: #57606a; font-size: .8rem;
}
.time-profile-table td.num, .time-profile-table th.num {
  text-align: right; font-variant-numeric: tabular-nums;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.time-profile-bar {
  display: block; height: .55rem; border-radius: 999px; background: #eaeef2;
  overflow: hidden; min-width: 4.5rem;
}
.time-profile-bar > span {
  display: block; height: 100%; background: #0969da; border-radius: 999px;
}
.time-profile-step {
  background: #fff; border: 1px solid #d0d7de; border-radius: 10px;
  margin: 0 0 .75rem; box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.time-profile-step > summary {
  cursor: pointer; user-select: none; list-style: none;
  padding: .75rem 1rem; font-weight: 600; display: flex;
  align-items: center; justify-content: space-between; gap: .75rem; flex-wrap: wrap;
}
.time-profile-step > summary::-webkit-details-marker { display: none; }
.time-profile-step .step-meta {
  color: #57606a; font-weight: 500; font-size: .85rem;
  font-variant-numeric: tabular-nums;
}
.time-profile-step .phase-table { margin: 0; border: none; border-radius: 0; box-shadow: none; }
.time-profile-detail td { color: #656d76; font-size: 0.92em; }
.time-profile-detail .roi-meta {
  display: block; margin-top: .15rem; color: #8c959f;
  font-weight: 500; font-variant-numeric: tabular-nums; font-size: 0.92em;
}
.time-profile-gap {
  display: flex; align-items: center; justify-content: space-between; gap: .75rem;
  flex-wrap: wrap; margin: -.35rem 0 .75rem; padding: .45rem .9rem;
  border: 1px dashed #d0d7de; border-radius: 8px; background: #f6f8fa;
  color: #57606a; font-size: .85rem; font-weight: 600;
}
.time-profile-gap .gap-meta {
  font-weight: 500; font-variant-numeric: tabular-nums;
  font-family: ui-monospace, "Cascadia Code", Consolas, monospace;
}
.time-profile .empty { color: #8c959f; font-style: italic; }
@media (max-width: 720px) { .shots { grid-template-columns: 1fr; } }
""".strip()

_PAGE_TABS_SCRIPT = """
(function () {
  var buttons = Array.prototype.slice.call(document.querySelectorAll(".tabs button[data-tab]"));
  var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel[data-tab]"));
  if (!buttons.length || !panels.length) return;
  var allowed = {};
  buttons.forEach(function (btn) {
    var id = btn.getAttribute("data-tab");
    if (id) allowed[id] = true;
  });

  function activate(tabId) {
    var resolved = allowed[tabId] ? tabId : "steps";
    buttons.forEach(function (btn) {
      var active = btn.getAttribute("data-tab") === resolved;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    panels.forEach(function (panel) {
      var active = panel.getAttribute("data-tab") === resolved;
      if (active) panel.removeAttribute("hidden");
      else panel.setAttribute("hidden", "");
    });
    if (window.location.hash !== "#" + resolved) {
      try { history.replaceState(null, "", "#" + resolved); } catch (e) {}
    }
  }

  buttons.forEach(function (btn) {
    btn.addEventListener("click", function () {
      activate(btn.getAttribute("data-tab") || "steps");
    });
  });

  window.addEventListener("hashchange", function () {
    activate((window.location.hash || "#steps").replace(/^#/, ""));
  });
  activate((window.location.hash || "#steps").replace(/^#/, ""));
})();
""".strip()

_DELETE_PAGE_SCRIPT = """
(function () {
  var btn = document.querySelector("button.delete-page");
  if (!btn) return;
  btn.addEventListener("click", function () {
    if (window.location.protocol === "file:") {
      window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    var runId = btn.getAttribute("data-run-id") || "";
    if (!runId) {
      window.alert("缺少資料夾資訊。");
      return;
    }
    var kind = btn.getAttribute("data-kind-label") || "報告";
    var label = btn.getAttribute("data-run-label") || runId;
    if (!window.confirm("確定刪除" + kind + "「" + label + "」？\\n將刪除整個資料夾，且無法復原。")) {
      return;
    }
    btn.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/delete", { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {} };
        }).catch(function () {
          return { ok: false, payload: {} };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          btn.disabled = false;
          window.alert((result.payload && result.payload.error) || "刪除失敗");
          return;
        }
        var href = btn.getAttribute("data-index-href") || "../index.html";
        window.location.href = href;
      })
      .catch(function () {
        btn.disabled = false;
        window.alert("無法連線主程式，請確認主程式正在執行。");
      });
  });
})();
""".strip()

_REBUILD_PAGE_SCRIPT = """
(function () {
  var btn = document.querySelector("button.rebuild-page");
  if (!btn) return;
  btn.addEventListener("click", function () {
    if (window.location.protocol === "file:") {
      window.alert("無法重新產生報告：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    var runId = btn.getAttribute("data-run-id") || "";
    if (!runId) {
      window.alert("缺少資料夾資訊。");
      return;
    }
    btn.disabled = true;
    var deleteBtn = document.querySelector("button.delete-page");
    if (deleteBtn) deleteBtn.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/rebuild", { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {} };
        }).catch(function () {
          return { ok: false, payload: {} };
        });
      })
      .then(function (result) {
        if (!result.ok) {
          btn.disabled = false;
          if (deleteBtn) deleteBtn.disabled = false;
          window.alert((result.payload && result.payload.error) || "重新產生報告失敗");
          return;
        }
        window.location.reload();
      })
      .catch(function () {
        btn.disabled = false;
        if (deleteBtn) deleteBtn.disabled = false;
        window.alert("無法連線主程式，請確認主程式正在執行。");
      });
  });
})();
""".strip()

_RECORDING_SCRIPT = """
(function () {
  function copyText(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise(function (resolve, reject) {
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.left = "-9999px";
      document.body.appendChild(area);
      area.select();
      try {
        if (!document.execCommand("copy")) {
          reject(new Error("copy failed"));
          return;
        }
        resolve();
      } catch (err) {
        reject(err);
      } finally {
        document.body.removeChild(area);
      }
    });
  }

  function flashCopied(btn) {
    var previous = btn.textContent;
    btn.textContent = "已複製";
    btn.classList.add("copied");
    window.setTimeout(function () {
      btn.textContent = previous;
      btn.classList.remove("copied");
    }, 1200);
  }

  function instructionCopyText(btn) {
    var instruction = btn.getAttribute("data-instruction") || "";
    if (!instruction) return "";
    var useOutcome = btn.getAttribute("data-use-expected-outcome") === "1";
    var outcome = (btn.getAttribute("data-expected-outcome") || "").trim();
    if (!useOutcome || !outcome) return instruction;
    return instruction + "\\n# expected_outcome: " + outcome;
  }

  Array.prototype.slice.call(document.querySelectorAll("button.copy-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var text = instructionCopyText(btn);
      if (!text) return;
      copyText(text).then(function () {
        flashCopied(btn);
      }).catch(function () {
        window.alert("無法複製指令，請手動選取文字。");
      });
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.delete-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      if (!group) return;
      if (window.location.protocol === "file:") {
        window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      var titleEl = group.querySelector(".instruction-title");
      var label = titleEl ? (titleEl.textContent || "").trim() : "";
      if (!runId || !eventIndex) {
        window.alert("缺少事件資訊。");
        return;
      }
      var confirmText = label
        ? ("確定刪除指令「" + label + "」？\\n將無法復原。")
        : "確定刪除此筆指令？\\n將無法復原。";
      if (!window.confirm(confirmText)) return;
      btn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/delete", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "刪除失敗";
            window.alert(err);
            return;
          }
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  });

  (function initStepSelection() {
    var selectAll = document.querySelector("input.select-all-steps");
    var bulkCount = document.querySelector(".bulk-step-count");
    var bulkDelete = document.querySelector("button.bulk-delete-steps");
    var stepChecks = Array.prototype.slice.call(document.querySelectorAll("input.select-step"));
    var bulkBusy = false;

    function syncGroupSelected(checkbox) {
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      if (checkbox.checked) group.classList.add("selected");
      else group.classList.remove("selected");
    }

    function updateBulkBar() {
      var selected = stepChecks.filter(function (cb) { return cb.checked; });
      var count = selected.length;
      var total = stepChecks.length;
      if (bulkCount) bulkCount.textContent = "已選 " + count + " 筆";
      if (bulkDelete) bulkDelete.disabled = bulkBusy || count === 0;
      if (selectAll) {
        selectAll.disabled = bulkBusy || total === 0;
        selectAll.checked = total > 0 && count === total;
        selectAll.indeterminate = count > 0 && count < total;
      }
      stepChecks.forEach(function (cb) { cb.disabled = bulkBusy; });
    }

    function setBulkBusy(busy) {
      bulkBusy = busy;
      updateBulkBar();
      Array.prototype.slice.call(document.querySelectorAll("button.delete-instruction")).forEach(function (btn) {
        btn.disabled = busy;
      });
    }

    stepChecks.forEach(function (checkbox) {
      checkbox.addEventListener("click", function (event) {
        event.stopPropagation();
      });
      checkbox.addEventListener("change", function () {
        syncGroupSelected(checkbox);
        updateBulkBar();
      });
      syncGroupSelected(checkbox);
    });

    if (selectAll) {
      selectAll.addEventListener("change", function () {
        var checked = !!selectAll.checked;
        stepChecks.forEach(function (cb) {
          cb.checked = checked;
          syncGroupSelected(cb);
        });
        updateBulkBar();
      });
    }

    if (bulkDelete) {
      bulkDelete.addEventListener("click", function (event) {
        event.preventDefault();
        if (window.location.protocol === "file:") {
          window.alert("無法刪除：請從主程式的「報告列表」開啟此頁（需本機服務）。");
          return;
        }
        var selected = stepChecks.filter(function (cb) { return cb.checked; });
        if (!selected.length) return;
        var runId = toolbarRunId();
        if (!runId) {
          var firstGroup = selected[0].closest(".instruction-group");
          runId = firstGroup ? (firstGroup.getAttribute("data-run-id") || "") : "";
        }
        if (!runId) {
          window.alert("缺少事件資訊。");
          return;
        }
        var indices = [];
        var labels = [];
        selected.forEach(function (cb) {
          var group = cb.closest(".instruction-group");
          if (!group) return;
          var idx = parseInt(group.getAttribute("data-event-index") || "", 10);
          if (!Number.isFinite(idx)) return;
          indices.push(idx);
          var titleEl = group.querySelector(".instruction-title");
          var label = titleEl ? (titleEl.textContent || "").trim() : ("#" + idx);
          if (label) labels.push(label);
        });
        if (!indices.length) {
          window.alert("缺少事件資訊。");
          return;
        }
        var summary = labels.slice(0, 8).join("、");
        if (labels.length > 8) summary += "…等 " + labels.length + " 筆";
        var confirmText = "確定刪除選取的 " + indices.length + " 筆步驟？\\n"
          + summary + "\\n將無法復原。";
        if (!window.confirm(confirmText)) return;
        setBulkBusy(true);
        fetch("/api/runs/" + encodeURIComponent(runId) + "/events/delete", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ event_indices: indices })
        })
          .then(function (response) {
            return response.json().then(function (payload) {
              return { ok: response.ok, payload: payload };
            });
          })
          .then(function (result) {
            if (!result.ok || !result.payload || !result.payload.ok) {
              setBulkBusy(false);
              var err = (result.payload && result.payload.error) || "刪除失敗";
              window.alert(err);
              return;
            }
            window.location.reload();
          })
          .catch(function () {
            setBulkBusy(false);
            window.alert("無法連線主程式，請確認主程式正在執行。");
          });
      });
    }

    updateBulkBar();
  })();

  Array.prototype.slice.call(document.querySelectorAll("button.collapse-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      if (!group) return;
      group.open = false;
      var summary = group.querySelector("summary");
      if (summary && typeof summary.scrollIntoView === "function") {
        summary.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    });
  });

  var copyAll = document.querySelector("button.copy-all-instructions");
  if (copyAll) {
    copyAll.addEventListener("click", function () {
      var lines = Array.prototype.slice
        .call(document.querySelectorAll("button.copy-instruction[data-instruction]"))
        .map(function (btn) { return instructionCopyText(btn); })
        .filter(function (text) { return !!text; });
      if (!lines.length) return;
      copyText(lines.join("\\n")).then(function () {
        flashCopied(copyAll);
      }).catch(function () {
        window.alert("無法複製指令，請手動選取文字。");
      });
    });
  }

  var renameBtn = document.querySelector("button.rename-recording");
  if (renameBtn) {
    renameBtn.addEventListener("click", function () {
      if (window.location.protocol === "file:") {
        window.alert("無法重新命名：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var runId = toolbarRunId();
      if (!runId) {
        window.alert("缺少錄製資訊。");
        return;
      }
      var nextName = window.prompt("重新命名錄製資料夾：", runId);
      if (nextName == null) return;
      nextName = String(nextName).trim();
      if (!nextName || nextName === runId) return;
      renameBtn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/rename", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: nextName })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok && payload && payload.ok, payload: payload || {} };
          }).catch(function () {
            return { ok: false, payload: {} };
          });
        })
        .then(function (result) {
          renameBtn.disabled = false;
          if (!result.ok) {
            window.alert((result.payload && result.payload.error) || "重新命名失敗。");
            return;
          }
          var newId = (result.payload && result.payload.new_id) || nextName;
          window.location.href = "../" + encodeURIComponent(newId) + "/recording_steps.html";
        })
        .catch(function () {
          renameBtn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  }

  function setLandmarksStatus(panel, text, isError, isPending) {
    var status = panel.querySelector(".landmarks-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
    if (isPending) status.classList.add("pending");
    else status.classList.remove("pending");
  }

  function selectedHints(panel, group) {
    return Array.prototype.slice
      .call(panel.querySelectorAll('input[data-landmark-group="' + group + '"]:checked'))
      .map(function (input) {
        var side = input.getAttribute("data-side");
        return {
          label: input.getAttribute("data-label") || "",
          side: side === "" || side == null ? null : side
        };
      })
      .filter(function (item) { return !!item.label; });
  }

  function selectedPrimaryIndex(panel, group) {
    var checked = panel.querySelector(
      'input[type="radio"][data-primary-group="' + group + '"]:checked'
    );
    if (!checked) return null;
    var raw = checked.getAttribute("data-primary-index");
    if (raw == null || raw === "") return null;
    var value = parseInt(raw, 10);
    return Number.isFinite(value) ? value : null;
  }

  function landmarkSelectionSnapshot(panel, kind) {
    var snap = {
      selected: selectedHints(panel, "start"),
      primary_index: selectedPrimaryIndex(panel, "start")
    };
    if (kind === "drag") {
      snap.selected_end = selectedHints(panel, "end");
      snap.primary_end_index = selectedPrimaryIndex(panel, "end");
    }
    return JSON.stringify(snap);
  }

  function landmarksPanelKind(panel) {
    var group = panel.closest(".instruction-group");
    return group ? (group.getAttribute("data-kind") || "") : "";
  }

  function syncLandmarksDirty(panel, options) {
    options = options || {};
    var btn = panel.querySelector("button.apply-landmarks");
    var kind = landmarksPanelKind(panel);
    var baseline = panel.getAttribute("data-baseline") || "";
    var current = landmarkSelectionSnapshot(panel, kind);
    var dirty = current !== baseline;
    var applying = panel.getAttribute("data-applying") === "1";
    if (dirty) panel.classList.add("is-dirty");
    else panel.classList.remove("is-dirty");
    if (btn) {
      if (dirty) btn.classList.add("dirty");
      else btn.classList.remove("dirty");
      if (!applying) btn.disabled = !dirty;
    }
    if (options.skipStatus) return dirty;
    var status = panel.querySelector(".landmarks-status");
    var text = status ? (status.textContent || "") : "";
    if (status && status.classList.contains("error")) return dirty;
    if (text === "套用中…" || text === "已套用") return dirty;
    if (dirty) setLandmarksStatus(panel, "尚未套用", false, true);
    else if (text === "尚未套用") setLandmarksStatus(panel, "", false, false);
    return dirty;
  }

  function rememberLandmarksBaseline(panel) {
    var kind = landmarksPanelKind(panel);
    panel.setAttribute("data-baseline", landmarkSelectionSnapshot(panel, kind));
    syncLandmarksDirty(panel, { skipStatus: true });
  }

  function applyLandmarks(btn) {
      var panel = btn.closest(".landmarks");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      if (panel.getAttribute("data-applying") === "1") return;
      if (window.location.protocol === "file:") {
        setLandmarksStatus(panel, "請透過主程式開啟報告以套用地標。", true, false);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      var kind = group.getAttribute("data-kind") || "";
      if (!runId || !eventIndex) {
        setLandmarksStatus(panel, "缺少事件資訊。", true, false);
        return;
      }
      if (!syncLandmarksDirty(panel, { skipStatus: true })) return;
      var body = { selected: selectedHints(panel, "start") };
      if (kind === "drag") {
        body.selected_end = selectedHints(panel, "end");
      }
      var primaryIndex = selectedPrimaryIndex(panel, "start");
      if (primaryIndex != null) body.primary_index = primaryIndex;
      if (kind === "drag") {
        var primaryEndIndex = selectedPrimaryIndex(panel, "end");
        if (primaryEndIndex != null) body.primary_end_index = primaryEndIndex;
      }
      panel.setAttribute("data-applying", "1");
      btn.disabled = true;
      setLandmarksStatus(panel, "套用中…", false, false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/landmarks", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          panel.removeAttribute("data-applying");
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setLandmarksStatus(panel, err, true, false);
            syncLandmarksDirty(panel, { skipStatus: true });
            return;
          }
          if (result.payload.rebuilt) {
            window.location.reload();
            return;
          }
          var instruction = result.payload.instruction || "";
          var title = group.querySelector(".instruction-title");
          if (title) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn) copyBtn.setAttribute("data-instruction", instruction);
          rememberLandmarksBaseline(panel);
          btn.classList.add("applied");
          setLandmarksStatus(panel, "已套用", false, false);
          syncLandmarksDirty(panel, { skipStatus: true });
          window.setTimeout(function () {
            btn.classList.remove("applied");
            var status = panel.querySelector(".landmarks-status");
            if (status && status.textContent === "已套用") {
              setLandmarksStatus(panel, "", false, false);
            }
          }, 1200);
        })
        .catch(function () {
          panel.removeAttribute("data-applying");
          setLandmarksStatus(panel, "無法連線主程式，請確認主程式正在執行。", true, false);
          syncLandmarksDirty(panel, { skipStatus: true });
        });
  }

  Array.prototype.slice.call(document.querySelectorAll(".landmarks")).forEach(function (panel) {
    rememberLandmarksBaseline(panel);
    syncLandmarksDirty(panel);
    panel.addEventListener("change", function (event) {
      var target = event.target;
      if (!target || !target.matches) return;
      if (
        !target.matches('input[data-landmark-group]') &&
        !target.matches('input[data-primary-group]')
      ) {
        return;
      }
      syncLandmarksDirty(panel);
    });
    panel.addEventListener("keydown", function (event) {
      if (event.key !== "Enter" || !(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      event.stopPropagation();
      var btn = panel.querySelector("button.apply-landmarks");
      if (btn) applyLandmarks(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.apply-landmarks")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyLandmarks(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.rerun-yolo-ocr")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var panel = btn.closest(".vision-retry");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var status = panel.querySelector(".vision-retry-status");
      function setStatus(text, isError) {
        if (!status) return;
        status.textContent = text || "";
        if (isError) status.classList.add("error");
        else status.classList.remove("error");
      }
      if (window.location.protocol === "file:") {
        setStatus("請透過主程式開啟報告以重新偵測。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setStatus("缺少事件資訊。", true);
        return;
      }
      btn.disabled = true;
      setStatus("偵測中…可能需要數十秒。", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/yolo_ocr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}"
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "重新偵測失敗";
            setStatus(err, true);
            return;
          }
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          setStatus("無法連線主程式，請確認主程式正在執行。", true);
        });
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".pick-target")).forEach(function (panel) {
    var filter = panel.querySelector(".pick-target-filter");
    var list = panel.querySelector(".pick-target-list");
    var applyBtn = panel.querySelector("button.apply-pick-target");
    var status = panel.querySelector(".pick-target-status");
    function setPickStatus(text, isError) {
      if (!status) return;
      status.textContent = text || "";
      if (isError) status.classList.add("error");
      else status.classList.remove("error");
    }
    function selectedPickIndex() {
      var checked = panel.querySelector('input[type="radio"][name^="pick-target-"]:checked');
      if (!checked) return null;
      var raw = checked.getAttribute("data-primary-index");
      var index = parseInt(raw || "", 10);
      return Number.isFinite(index) ? index : null;
    }
    function syncPickApply() {
      if (!applyBtn || panel.getAttribute("data-applying") === "1") return;
      applyBtn.disabled = selectedPickIndex() == null;
    }
    if (filter && list) {
      filter.addEventListener("input", function () {
        var q = (filter.value || "").trim().toLowerCase();
        Array.prototype.slice.call(list.querySelectorAll("li")).forEach(function (li) {
          var label = (li.getAttribute("data-filter") || "").toLowerCase();
          li.hidden = Boolean(q) && label.indexOf(q) === -1;
        });
      });
    }
    panel.addEventListener("change", function (event) {
      var target = event.target;
      if (!target || !target.matches('input[type="radio"][name^="pick-target-"]')) return;
      syncPickApply();
      setPickStatus("", false);
    });
    syncPickApply();
    if (applyBtn) {
      applyBtn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var group = panel.closest(".instruction-group");
        if (!group) return;
        if (window.location.protocol === "file:") {
          setPickStatus("請透過主程式開啟報告以設定點擊目標。", true);
          return;
        }
        var runId = group.getAttribute("data-run-id") || "";
        var eventIndex = group.getAttribute("data-event-index") || "";
        var primaryIndex = selectedPickIndex();
        if (!runId || !eventIndex) {
          setPickStatus("缺少事件資訊。", true);
          return;
        }
        if (primaryIndex == null) {
          setPickStatus("請先選取一個目標。", true);
          return;
        }
        panel.setAttribute("data-applying", "1");
        applyBtn.disabled = true;
        setPickStatus("設定中…可能需要數十秒。", false);
        fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/pick_target", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ primary_index: primaryIndex })
        })
          .then(function (response) {
            return response.json().then(function (payload) {
              return { ok: response.ok, payload: payload };
            });
          })
          .then(function (result) {
            panel.removeAttribute("data-applying");
            if (!result.ok || !result.payload || !result.payload.ok) {
              syncPickApply();
              var err = (result.payload && result.payload.error) || "設定失敗";
              setPickStatus(err, true);
              return;
            }
            window.location.reload();
          })
          .catch(function () {
            panel.removeAttribute("data-applying");
            syncPickApply();
            setPickStatus("無法連線主程式，請確認主程式正在執行。", true);
          });
      });
    }
  });

  function setTypedTextStatus(panel, text, isError) {
    var status = panel.querySelector(".typed-text-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-typed-text")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyTypedText(btn);
    });
  });

  function syncTypedTextChoiceSelection(panel, text) {
    var matched = false;
    Array.prototype.slice.call(panel.querySelectorAll("button.typed-text-choice")).forEach(function (choice) {
      var choiceText = choice.getAttribute("data-text") || "";
      var selected = choiceText === text;
      if (selected) matched = true;
      if (selected) choice.classList.add("selected");
      else choice.classList.remove("selected");
    });
    if (matched) {
      var selectedBtn = panel.querySelector("button.typed-text-choice.selected");
      if (selectedBtn) {
        panel.setAttribute("data-selected-source", selectedBtn.getAttribute("data-source") || "");
      }
    }
    return matched;
  }

  function selectTypedTextChoice(panel, choice) {
    Array.prototype.slice.call(panel.querySelectorAll("button.typed-text-choice")).forEach(function (btn) {
      if (btn === choice) btn.classList.add("selected");
      else btn.classList.remove("selected");
    });
    if (choice) {
      panel.setAttribute("data-selected-source", choice.getAttribute("data-source") || "");
    }
  }

  function selectedTypedTextChoice(panel) {
    return panel.querySelector("button.typed-text-choice.selected");
  }

  function updateTypedTextChoiceLabel(choice, text) {
    if (!choice) return;
    var source = choice.getAttribute("data-source") || "";
    var label = source === "recorded" ? "鍵盤" : "OCR";
    choice.setAttribute("data-text", text);
    choice.textContent = label + "：" + text;
    choice.setAttribute("title", "使用" + label);
  }

  Array.prototype.slice.call(document.querySelectorAll("button.typed-text-choice")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var panel = btn.closest(".typed-text");
      if (!panel) return;
      var input = panel.querySelector(".typed-text-input");
      if (!input) return;
      input.value = btn.getAttribute("data-text") || "";
      selectTypedTextChoice(panel, btn);
      setTypedTextStatus(panel, "", false);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".typed-text-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (event.key !== "Enter") return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".typed-text");
      var btn = panel ? panel.querySelector("button.apply-typed-text") : null;
      if (btn) applyTypedText(btn);
    });
    input.addEventListener("input", function () {
      var panel = input.closest(".typed-text");
      if (!panel) return;
      // Keep OCR / 鍵盤 sticky selection while editing so Apply can update that source.
      setTypedTextStatus(panel, "", false);
    });
  });

  function applyTypedText(btn) {
      var panel = btn.closest(".typed-text");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var input = panel.querySelector(".typed-text-input");
      if (!input) return;
      if (window.location.protocol === "file:") {
        setTypedTextStatus(panel, "請透過主程式開啟報告以修改文字。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setTypedTextStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      var selected = selectedTypedTextChoice(panel);
      var source = selected
        ? (selected.getAttribute("data-source") || "")
        : (panel.getAttribute("data-selected-source") || "");
      var choiceText = selected ? (selected.getAttribute("data-text") || "") : "";
      var body = { text: text };
      if (source === "ocr" || source === "recorded") {
        body.source = source;
        if (choiceText) body.choice_text = choiceText;
      }
      btn.disabled = true;
      setTypedTextStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/text", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setTypedTextStatus(panel, err, true);
            return;
          }
          var instruction = result.payload.instruction || "";
          var saved = result.payload.text || "";
          input.value = saved;
          if (selected) {
            updateTypedTextChoiceLabel(selected, saved);
            selectTypedTextChoice(panel, selected);
          } else {
            syncTypedTextChoiceSelection(panel, saved);
          }
          var title = group.querySelector(".instruction-title");
          if (title && instruction) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && instruction) copyBtn.setAttribute("data-instruction", instruction);
          btn.classList.add("applied");
          setTypedTextStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setTypedTextStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setExpectedOutcomeStatus(panel, text, isError) {
    var status = panel.querySelector(".expected-outcome-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-expected-outcome")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyExpectedOutcome(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".expected-outcome-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (!(event.key === "Enter" && (event.ctrlKey || event.metaKey))) return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".expected-outcome");
      var btn = panel ? panel.querySelector("button.apply-expected-outcome") : null;
      if (btn) applyExpectedOutcome(btn);
    });
  });

  function verificationCheckboxes() {
    return Array.prototype.slice.call(document.querySelectorAll(
      "input.use-expected-outcome, input.use-verify-condition"
    ));
  }

  var verifyAllBusy = false;

  function syncVerifyAllSteps() {
    var master = document.querySelector("input.verify-all-steps");
    if (!master || verifyAllBusy) return;
    var boxes = verificationCheckboxes();
    var total = boxes.length;
    var count = 0;
    boxes.forEach(function (box) {
      if (box.checked) count += 1;
    });
    master.disabled = total === 0;
    master.checked = count > 0;
    master.indeterminate = count > 0 && count < total;
  }

  function syncExpectedOutcomeSummary(group, enabled) {
    if (!group) return;
    syncExpectedOutcomeVerifyRow(group, enabled);
    var copyBtn = group.querySelector("button.copy-instruction");
    var saved = copyBtn ? (copyBtn.getAttribute("data-expected-outcome") || "").trim() : "";
    if (copyBtn) copyBtn.setAttribute("data-use-expected-outcome", enabled ? "1" : "0");
    var summaryText = group.querySelector(".instruction-summary-text");
    var expectedEl = group.querySelector(".instruction-expected");
    if (enabled && saved) {
      if (!expectedEl && summaryText) {
        expectedEl = document.createElement("span");
        expectedEl.className = "instruction-expected";
        summaryText.appendChild(expectedEl);
      }
      if (expectedEl) {
        expectedEl.classList.remove("instruction-expected-empty");
        expectedEl.textContent = "預期結果：" + saved;
      }
    } else if (expectedEl) {
      expectedEl.remove();
    }
  }

  Array.prototype.slice.call(document.querySelectorAll("input.use-expected-outcome")).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      syncExpectedOutcomeVerifyRow(group, checkbox.checked);
      syncVerifyAllSteps();
      var panel = group.querySelector(".expected-outcome");
      var btn = panel ? panel.querySelector("button.apply-expected-outcome") : null;
      if (btn) {
        applyExpectedOutcome(btn, checkbox);
        return;
      }
      applyVerificationToggle(group, checkbox);
    });
  });

  function applyStepFailPolicy(group, changed) {
    var skipBox = group.querySelector("input.skip-on-fail");
    var continueBox = group.querySelector("input.continue-only-on-fail");
    if (!skipBox || !continueBox) return;
    var previousSkip = changed === skipBox ? !skipBox.checked : !!skipBox.checked;
    var previousContinue = changed === continueBox
      ? !continueBox.checked
      : !!continueBox.checked;
    if (changed === skipBox && skipBox.checked) continueBox.checked = false;
    if (changed === continueBox && continueBox.checked) skipBox.checked = false;
    if (window.location.protocol === "file:") {
      skipBox.checked = previousSkip;
      continueBox.checked = previousContinue;
      return;
    }
    var runId = group.getAttribute("data-run-id") || "";
    var eventIndex = group.getAttribute("data-event-index") || "";
    if (!runId || !eventIndex) {
      skipBox.checked = previousSkip;
      continueBox.checked = previousContinue;
      return;
    }
    var skipOnFail = !!skipBox.checked;
    var continueOnlyOnFail = !!continueBox.checked;
    skipBox.disabled = true;
    continueBox.disabled = true;
    fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/step_fail_policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        skip_on_fail: skipOnFail,
        continue_only_on_fail: continueOnlyOnFail
      })
    })
      .then(function (response) { return response.json().then(function (payload) {
        return { ok: response.ok, payload: payload };
      }); })
      .then(function (result) {
        skipBox.disabled = false;
        continueBox.disabled = false;
        if (!result.ok || !result.payload || !result.payload.ok) {
          skipBox.checked = previousSkip;
          continueBox.checked = previousContinue;
          return;
        }
        skipBox.checked = !!result.payload.skip_on_fail;
        continueBox.checked = !!result.payload.continue_only_on_fail;
      })
      .catch(function () {
        skipBox.disabled = false;
        continueBox.disabled = false;
        skipBox.checked = previousSkip;
        continueBox.checked = previousContinue;
      });
  }

  Array.prototype.slice.call(document.querySelectorAll(
    "input.skip-on-fail, input.continue-only-on-fail"
  )).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      applyStepFailPolicy(group, checkbox);
    });
  });

  function applyVerificationToggle(group, checkbox) {
      if (window.location.protocol === "file:") {
        checkbox.checked = !checkbox.checked;
        syncVerifyAllSteps();
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        checkbox.checked = !checkbox.checked;
        syncVerifyAllSteps();
        return;
      }
      var copyBtn = group.querySelector("button.copy-instruction");
      var text = (copyBtn && copyBtn.getAttribute("data-expected-outcome")) || "";
      var enabled = !!checkbox.checked;
      checkbox.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/expected_outcome", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_outcome: text, use_expected_outcome: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          checkbox.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            checkbox.checked = !enabled;
            syncExpectedOutcomeVerifyRow(group, checkbox.checked);
            syncVerifyAllSteps();
            return;
          }
          var saved = result.payload.expected_outcome;
          if (saved == null) saved = "";
          var savedEnabled = !!result.payload.use_expected_outcome;
          checkbox.checked = savedEnabled;
          syncExpectedOutcomeVerifyRow(group, savedEnabled);
          syncVerifyAllSteps();
          if (copyBtn) {
            if (savedEnabled && saved) {
              copyBtn.setAttribute("data-expected-outcome", saved);
              copyBtn.setAttribute("data-use-expected-outcome", "1");
            } else {
              if (!saved) copyBtn.removeAttribute("data-expected-outcome");
              copyBtn.setAttribute("data-use-expected-outcome", savedEnabled ? "1" : "0");
            }
          }
        })
        .catch(function () {
          checkbox.disabled = false;
          checkbox.checked = !enabled;
          syncExpectedOutcomeVerifyRow(group, checkbox.checked);
          syncVerifyAllSteps();
        });
  }

  function setVerifyConditionOff(checkbox, off) {
    var row = checkbox.closest(".verify-condition-row");
    if (row) row.classList.toggle("is-off", !!off);
  }

  function syncExpectedOutcomeVerifyRow(group, enabled) {
    if (!group) return;
    var box = group.querySelector('input.use-verify-condition[data-verify-key="expected_outcome"]');
    if (!box) return;
    box.checked = !!enabled;
    setVerifyConditionOff(box, !enabled);
  }

  function setVerifyConditionsStatus(group, text, isError) {
    var status = group.querySelector(".verify-conditions-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  function verifyConditionSelector(checkbox) {
    var key = checkbox.getAttribute("data-verify-key") || "";
    if (!key || key === "expected_outcome") return "";
    var index = checkbox.getAttribute("data-verify-index");
    if (index == null || index === "") return key;
    return key + ":" + index;
  }

  function collectDisabledVerifyConditions(group) {
    var disabled = [];
    Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
      if (box.checked) return;
      var selector = verifyConditionSelector(box);
      if (selector) disabled.push(selector);
    });
    return disabled;
  }

  function setWindowVerifyBusy(group, busy) {
    Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
      if (box.getAttribute("data-verify-key") === "expected_outcome") return;
      box.disabled = !!busy;
    });
  }

  function applyVerifyConditions(group, checkbox) {
    var previous = !checkbox.checked;
    if (window.location.protocol === "file:") {
      checkbox.checked = previous;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      setVerifyConditionsStatus(group, "請透過主程式開啟報告以修改驗證條件。", true);
      syncVerifyAllSteps();
      return;
    }
    var runId = group.getAttribute("data-run-id") || "";
    var eventIndex = group.getAttribute("data-event-index") || "";
    if (!runId || !eventIndex) {
      checkbox.checked = previous;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      setVerifyConditionsStatus(group, "缺少事件資訊。", true);
      syncVerifyAllSteps();
      return;
    }
    var disabled = collectDisabledVerifyConditions(group);
    setWindowVerifyBusy(group, true);
    setVerifyConditionsStatus(group, "儲存中…", false);
    fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/verify_conditions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ disabled: disabled })
    })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok, payload: payload };
        });
      })
      .then(function (result) {
        setWindowVerifyBusy(group, false);
        if (!result.ok || !result.payload || !result.payload.ok) {
          checkbox.checked = previous;
          setVerifyConditionOff(checkbox, !checkbox.checked);
          var err = (result.payload && result.payload.error) || "儲存失敗";
          setVerifyConditionsStatus(group, err, true);
          syncVerifyAllSteps();
          return;
        }
        var saved = result.payload.disabled;
        if (!Array.isArray(saved)) saved = [];
        var savedSet = {};
        saved.forEach(function (selector) { savedSet[selector] = true; });
        Array.prototype.slice.call(group.querySelectorAll("input.use-verify-condition")).forEach(function (box) {
          var selector = verifyConditionSelector(box);
          if (!selector) return;
          var on = !savedSet[selector];
          box.checked = on;
          setVerifyConditionOff(box, !on);
        });
        syncVerifyAllSteps();
        setVerifyConditionsStatus(group, "已儲存", false);
        window.setTimeout(function () {
          var status = group.querySelector(".verify-conditions-status");
          if (status && status.textContent === "已儲存") status.textContent = "";
        }, 1200);
      })
      .catch(function () {
        setWindowVerifyBusy(group, false);
        checkbox.checked = previous;
        setVerifyConditionOff(checkbox, !checkbox.checked);
        setVerifyConditionsStatus(group, "無法連線主程式，請確認主程式正在執行。", true);
        syncVerifyAllSteps();
      });
  }

  Array.prototype.slice.call(document.querySelectorAll("input.use-verify-condition")).forEach(function (checkbox) {
    checkbox.addEventListener("click", function (event) {
      event.stopPropagation();
    });
    checkbox.addEventListener("change", function (event) {
      event.stopPropagation();
      var group = checkbox.closest(".instruction-group");
      if (!group) return;
      setVerifyConditionOff(checkbox, !checkbox.checked);
      if (checkbox.getAttribute("data-verify-key") === "expected_outcome") {
        var summaryBox = group.querySelector(".verify-step input.use-expected-outcome");
        if (summaryBox) summaryBox.checked = checkbox.checked;
        syncVerifyAllSteps();
        var outcomePanel = group.querySelector(".expected-outcome");
        var outcomeBtn = outcomePanel ? outcomePanel.querySelector("button.apply-expected-outcome") : null;
        if (outcomeBtn) {
          applyExpectedOutcome(outcomeBtn, checkbox);
          return;
        }
        if (summaryBox) applyVerificationToggle(group, summaryBox);
        else applyVerificationToggle(group, checkbox);
        return;
      }
      syncVerifyAllSteps();
      applyVerifyConditions(group, checkbox);
    });
  });

  (function initVerifyAll() {
    var master = document.querySelector("input.verify-all-steps");
    if (!master) return;

    function restoreBoxes(boxes, previous) {
      boxes.forEach(function (box, index) {
        box.checked = previous[index];
        box.disabled = false;
        setVerifyConditionOff(box, !box.checked);
      });
      Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
        var summary = group.querySelector("input.use-expected-outcome");
        syncExpectedOutcomeSummary(group, summary ? summary.checked : false);
      });
    }

    master.addEventListener("change", function () {
      var enabled = !!master.checked;
      master.indeterminate = false;
      if (window.location.protocol === "file:") {
        syncVerifyAllSteps();
        window.alert("請透過主程式開啟報告以修改驗證條件。");
        return;
      }
      var runId = toolbarRunId();
      if (!runId) {
        syncVerifyAllSteps();
        window.alert("缺少事件資訊。");
        return;
      }
      var boxes = verificationCheckboxes();
      var previous = boxes.map(function (box) { return box.checked; });
      verifyAllBusy = true;
      master.disabled = true;
      boxes.forEach(function (box) {
        box.checked = enabled;
        box.disabled = true;
        setVerifyConditionOff(box, !enabled);
      });
      Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
        syncExpectedOutcomeSummary(group, enabled);
      });
      fetch("/api/runs/" + encodeURIComponent(runId) + "/verifications", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          verifyAllBusy = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            restoreBoxes(boxes, previous);
            syncVerifyAllSteps();
            var err = (result.payload && result.payload.error) || "儲存失敗";
            window.alert(err);
            return;
          }
          var savedEnabled = !!result.payload.enabled;
          boxes.forEach(function (box) {
            box.checked = savedEnabled;
            box.disabled = false;
            setVerifyConditionOff(box, !savedEnabled);
          });
          Array.prototype.slice.call(document.querySelectorAll(".instruction-group")).forEach(function (group) {
            syncExpectedOutcomeSummary(group, savedEnabled);
          });
          syncVerifyAllSteps();
        })
        .catch(function () {
          verifyAllBusy = false;
          restoreBoxes(boxes, previous);
          syncVerifyAllSteps();
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });

    syncVerifyAllSteps();
  })();

  function applyExpectedOutcome(btn, revertCheckbox) {
      var panel = btn.closest(".expected-outcome");
      var group = btn.closest(".instruction-group");
      function revertExpectedToggle() {
        if (!revertCheckbox || !group) return;
        revertCheckbox.checked = !revertCheckbox.checked;
        var summary = group.querySelector(".verify-step input.use-expected-outcome");
        if (summary && summary !== revertCheckbox) summary.checked = revertCheckbox.checked;
        syncExpectedOutcomeVerifyRow(group, summary ? summary.checked : revertCheckbox.checked);
        syncVerifyAllSteps();
      }
      if (!panel || !group) {
        revertExpectedToggle();
        return;
      }
      var input = panel.querySelector(".expected-outcome-input");
      var checkbox = group.querySelector("input.use-expected-outcome");
      if (!input) {
        revertExpectedToggle();
        return;
      }
      if (window.location.protocol === "file:") {
        revertExpectedToggle();
        setExpectedOutcomeStatus(panel, "請透過主程式開啟報告以修改預期結果。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        revertExpectedToggle();
        setExpectedOutcomeStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      var enabled = checkbox ? !!checkbox.checked : false;
      var outcomeBox = group.querySelector('input.use-verify-condition[data-verify-key="expected_outcome"]');
      btn.disabled = true;
      if (checkbox) checkbox.disabled = true;
      if (outcomeBox) outcomeBox.disabled = true;
      setExpectedOutcomeStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/expected_outcome", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ expected_outcome: text, use_expected_outcome: enabled })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (checkbox) checkbox.disabled = false;
          if (outcomeBox) outcomeBox.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            revertExpectedToggle();
            var err = (result.payload && result.payload.error) || "套用失敗";
            setExpectedOutcomeStatus(panel, err, true);
            return;
          }
          var saved = result.payload.expected_outcome;
          if (saved == null) saved = "";
          input.value = saved;
          var enabled = !!result.payload.use_expected_outcome;
          if (checkbox) checkbox.checked = enabled;
          syncExpectedOutcomeVerifyRow(group, enabled);
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn) {
            if (enabled && saved) {
              copyBtn.setAttribute("data-expected-outcome", saved);
              copyBtn.setAttribute("data-use-expected-outcome", "1");
            } else {
              if (!saved) copyBtn.removeAttribute("data-expected-outcome");
              copyBtn.setAttribute("data-use-expected-outcome", enabled ? "1" : "0");
            }
          }
          var summaryText = group.querySelector(".instruction-summary-text");
          var expectedEl = group.querySelector(".instruction-expected");
          if (enabled && saved) {
            if (!expectedEl && summaryText) {
              expectedEl = document.createElement("span");
              expectedEl.className = "instruction-expected";
              summaryText.appendChild(expectedEl);
            }
            if (expectedEl) {
              expectedEl.classList.remove("instruction-expected-empty");
              expectedEl.textContent = "預期結果：" + saved;
            }
          } else if (expectedEl) {
            expectedEl.remove();
          }
          syncVerifyAllSteps();
          btn.classList.add("applied");
          setExpectedOutcomeStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          if (checkbox) checkbox.disabled = false;
          if (outcomeBox) outcomeBox.disabled = false;
          revertExpectedToggle();
          setExpectedOutcomeStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setStepInstructionStatus(panel, text, isError) {
    var status = panel.querySelector(".step-instruction-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-step-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyStepInstruction(btn);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll(".step-instruction-input")).forEach(function (input) {
    input.addEventListener("keydown", function (event) {
      if (!(event.key === "Enter" && (event.ctrlKey || event.metaKey))) return;
      event.preventDefault();
      event.stopPropagation();
      var panel = input.closest(".step-instruction");
      var btn = panel ? panel.querySelector("button.apply-step-instruction") : null;
      if (btn) applyStepInstruction(btn);
    });
  });

  function applyStepInstruction(btn) {
      var panel = btn.closest(".step-instruction");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var input = panel.querySelector(".step-instruction-input");
      if (!input) return;
      if (window.location.protocol === "file:") {
        setStepInstructionStatus(panel, "請透過主程式開啟報告以修改指令。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setStepInstructionStatus(panel, "缺少事件資訊。", true);
        return;
      }
      var text = input.value || "";
      btn.disabled = true;
      setStepInstructionStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/instruction", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ instruction: text })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setStepInstructionStatus(panel, err, true);
            return;
          }
          var saved = result.payload.instruction || "";
          input.value = saved;
          var title = group.querySelector(".instruction-title");
          if (title && saved) title.textContent = saved;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && saved) copyBtn.setAttribute("data-instruction", saved);
          var charBox = group.querySelector("input.use-char-target");
          if (charBox && Object.prototype.hasOwnProperty.call(result.payload, "use_char_target")) {
            charBox.checked = !!result.payload.use_char_target;
          }
          btn.classList.add("applied");
          setStepInstructionStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setStepInstructionStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  function setCharTargetStatus(panel, text, isError) {
    var status = panel.querySelector(".char-target-status");
    if (!status) return;
    status.textContent = text || "";
    if (isError) status.classList.add("error");
    else status.classList.remove("error");
  }

  function applyCharTarget(btn) {
      var panel = btn.closest(".char-target");
      var group = btn.closest(".instruction-group");
      if (!panel || !group) return;
      var checkbox = panel.querySelector("input.use-char-target");
      if (!checkbox) return;
      if (window.location.protocol === "file:") {
        setCharTargetStatus(panel, "請透過主程式開啟報告以修改點擊字元。", true);
        return;
      }
      var runId = group.getAttribute("data-run-id") || "";
      var eventIndex = group.getAttribute("data-event-index") || "";
      if (!runId || !eventIndex) {
        setCharTargetStatus(panel, "缺少事件資訊。", true);
        return;
      }
      btn.disabled = true;
      setCharTargetStatus(panel, "套用中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/" + encodeURIComponent(eventIndex) + "/char_target", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ use_char_target: !!checkbox.checked })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          btn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "套用失敗";
            setCharTargetStatus(panel, err, true);
            return;
          }
          var instruction = result.payload.instruction || "";
          if (Object.prototype.hasOwnProperty.call(result.payload, "use_char_target")) {
            checkbox.checked = !!result.payload.use_char_target;
          }
          var title = group.querySelector(".instruction-title");
          if (title && instruction) title.textContent = instruction;
          var copyBtn = group.querySelector("button.copy-instruction");
          if (copyBtn && instruction) copyBtn.setAttribute("data-instruction", instruction);
          var instructionInput = group.querySelector(".step-instruction-input");
          if (instructionInput && instruction) instructionInput.value = instruction;
          btn.classList.add("applied");
          setCharTargetStatus(panel, "已套用", false);
          window.setTimeout(function () {
            btn.classList.remove("applied");
          }, 1200);
        })
        .catch(function () {
          btn.disabled = false;
          setCharTargetStatus(panel, "無法連線主程式，請確認主程式正在執行。", true);
        });
  }

  Array.prototype.slice.call(document.querySelectorAll("button.apply-char-target")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      applyCharTarget(btn);
    });
  });

  var addDialog = document.getElementById("add-step-dialog");
  var addForm = addDialog ? addDialog.querySelector("form") : null;
  var addStatus = addDialog ? addDialog.querySelector(".add-step-status") : null;
  var instructionDirty = false;

  function toolbarRunId() {
    var toolbar = document.querySelector(".recording-toolbar");
    return toolbar ? (toolbar.getAttribute("data-run-id") || "") : "";
  }

  function setAddStatus(text, isError) {
    if (!addStatus) return;
    addStatus.textContent = text || "";
    if (isError) addStatus.classList.add("error");
    else addStatus.classList.remove("error");
  }

  function fieldForKind(kind) {
    return addForm ? addForm.querySelector('[data-kind-field="' + kind + '"]') : null;
  }

  function suggestedInstruction(kind) {
    if (!addForm) return "";
    if (kind === "text_input") {
      var text = ((addForm.querySelector('[name="text"]') || {}).value || "").trim();
      return text ? ("輸入「" + text + "」") : "";
    }
    if (kind === "key_press") {
      var key = ((addForm.querySelector('[name="key"]') || {}).value || "").trim();
      return key ? ("按下 " + key + " 鍵") : "";
    }
    if (kind === "hotkey") {
      var combo = ((addForm.querySelector('[name="keys"]') || {}).value || "").trim();
      return combo ? ("按下 " + combo) : "";
    }
    if (kind === "scroll") {
      var delta = ((addForm.querySelector('[name="scroll_delta"]') || {}).value || "");
      if (delta === "1") return "向上捲動";
      if (delta === "-1") return "向下捲動";
      return "";
    }
    if (kind === "wait") {
      var seconds = ((addForm.querySelector('[name="duration_seconds"]') || {}).value || "").trim();
      return seconds ? ("等待 " + seconds + " 秒") : "";
    }
    if (kind === "condition") {
      var presence = ((addForm.querySelector('[name="presence"]') || {}).value || "has");
      var target = ((addForm.querySelector('[name="condition_target"]') || {}).value || "").trim();
      var thenAction = ((addForm.querySelector('[name="then_action"]') || {}).value || "").trim();
      if (!target) return "";
      var prefix = presence === "missing" ? "如果畫面上沒有" : "如果畫面上有";
      return thenAction ? (prefix + target + "，則" + thenAction) : (prefix + target);
    }
    return "";
  }

  function syncKindFields() {
    if (!addForm) return;
    var kind = (addForm.querySelector('[name="kind"]') || {}).value || "click";
    Array.prototype.slice.call(addForm.querySelectorAll("[data-kind-field]")).forEach(function (row) {
      var match = row.getAttribute("data-kind-field") === kind;
      row.hidden = !match;
      Array.prototype.slice.call(row.querySelectorAll("input, select, textarea")).forEach(function (el) {
        el.disabled = !match;
      });
    });
    if (!instructionDirty) {
      var instruction = addForm.querySelector('[name="instruction"]');
      if (instruction) instruction.value = suggestedInstruction(kind);
    }
  }

  function closeAddDialog() {
    if (!addDialog) return;
    addDialog.classList.remove("open");
    addDialog.setAttribute("hidden", "");
    setAddStatus("", false);
  }

  function openAddDialog(afterEventIndex, runId) {
    if (!addDialog || !addForm) return;
    if (window.location.protocol === "file:") {
      window.alert("無法新增：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return;
    }
    addForm.reset();
    instructionDirty = false;
    addForm.setAttribute("data-after-event-index", afterEventIndex == null ? "" : String(afterEventIndex));
    addForm.setAttribute("data-run-id", runId || toolbarRunId() || "");
    var kindSelect = addForm.querySelector('[name="kind"]');
    if (kindSelect) kindSelect.value = "click";
    syncKindFields();
    setAddStatus("", false);
    addDialog.removeAttribute("hidden");
    addDialog.classList.add("open");
    var first = addForm.querySelector('[name="kind"]');
    if (first && typeof first.focus === "function") first.focus();
  }

  Array.prototype.slice.call(document.querySelectorAll("button.add-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      var group = btn.closest(".instruction-group");
      var eventIndex = group ? group.getAttribute("data-event-index") : "";
      var parsed = eventIndex ? parseInt(eventIndex, 10) : NaN;
      var runId = group ? (group.getAttribute("data-run-id") || "") : "";
      openAddDialog(Number.isFinite(parsed) ? parsed : null, runId);
    });
  });

  Array.prototype.slice.call(document.querySelectorAll("button.add-wait-instruction")).forEach(function (btn) {
    btn.addEventListener("click", function (event) {
      event.preventDefault();
      event.stopPropagation();
      if (window.location.protocol === "file:") {
        window.alert("無法新增：請從主程式的「報告列表」開啟此頁（需本機服務）。");
        return;
      }
      var group = btn.closest(".instruction-group");
      var runId = (group && group.getAttribute("data-run-id")) || toolbarRunId();
      var afterRaw = btn.getAttribute("data-after-event-index") || "";
      var durationRaw = btn.getAttribute("data-duration-seconds") || "";
      var afterIndex = parseInt(afterRaw, 10);
      var duration = Number(durationRaw);
      if (!runId || !Number.isFinite(afterIndex) || !(duration > 0)) {
        window.alert("缺少等待資訊。");
        return;
      }
      var seconds = Math.ceil(duration);
      if (!window.confirm("確定在此步驟後加入等待 " + seconds + " 秒？")) return;
      btn.disabled = true;
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          kind: "wait",
          after_event_index: afterIndex,
          duration_seconds: seconds
        })
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (!result.ok || !result.payload || !result.payload.ok) {
            btn.disabled = false;
            var err = (result.payload && result.payload.error) || "新增失敗";
            window.alert(err);
            return;
          }
          var newIndex = result.payload.event_index;
          var hash = newIndex ? ("#event-" + newIndex) : "";
          window.location.hash = hash;
          window.location.reload();
        })
        .catch(function () {
          btn.disabled = false;
          window.alert("無法連線主程式，請確認主程式正在執行。");
        });
    });
  });

  var addToolbar = document.querySelector("button.add-recording-step");
  if (addToolbar) {
    addToolbar.addEventListener("click", function (event) {
      event.preventDefault();
      openAddDialog(null, toolbarRunId());
    });
  }

  if (addDialog) {
    addDialog.addEventListener("click", function (event) {
      if (event.target === addDialog) closeAddDialog();
    });
  }
  document.addEventListener("keydown", function (event) {
    if (event.key === "Escape" && addDialog && addDialog.classList.contains("open")) {
      closeAddDialog();
    }
  });
  if (addForm) {
    var kindSelect = addForm.querySelector('[name="kind"]');
    if (kindSelect) {
      kindSelect.addEventListener("change", function () {
        instructionDirty = false;
        syncKindFields();
      });
    }
    var instructionInput = addForm.querySelector('[name="instruction"]');
    if (instructionInput) {
      instructionInput.addEventListener("input", function () {
        instructionDirty = true;
      });
    }
    Array.prototype.slice.call(addForm.querySelectorAll("[data-kind-field] input, [data-kind-field] select")).forEach(function (el) {
      el.addEventListener("input", function () {
        if (!instructionDirty) syncKindFields();
      });
      el.addEventListener("change", function () {
        if (!instructionDirty) syncKindFields();
      });
    });
    var cancelBtn = addForm.querySelector("button.add-step-cancel");
    if (cancelBtn) {
      cancelBtn.addEventListener("click", function (event) {
        event.preventDefault();
        closeAddDialog();
      });
    }
    addForm.addEventListener("submit", function (event) {
      event.preventDefault();
      var runId = addForm.getAttribute("data-run-id") || toolbarRunId();
      if (!runId) {
        setAddStatus("缺少錄製資訊。", true);
        return;
      }
      var kind = (addForm.querySelector('[name="kind"]') || {}).value || "";
      var instruction = ((addForm.querySelector('[name="instruction"]') || {}).value || "").trim();
      var expectedOutcome = ((addForm.querySelector('[name="expected_outcome"]') || {}).value || "");
      var afterRaw = addForm.getAttribute("data-after-event-index") || "";
      var body = { kind: kind, instruction: instruction, expected_outcome: expectedOutcome };
      if (afterRaw !== "") {
        var afterIndex = parseInt(afterRaw, 10);
        if (Number.isFinite(afterIndex)) body.after_event_index = afterIndex;
      }
      if (kind === "text_input") {
        body.text = ((addForm.querySelector('[name="text"]') || {}).value || "");
      } else if (kind === "key_press") {
        body.key = ((addForm.querySelector('[name="key"]') || {}).value || "");
      } else if (kind === "hotkey") {
        body.keys = ((addForm.querySelector('[name="keys"]') || {}).value || "");
      } else if (kind === "scroll") {
        var scrollRaw = ((addForm.querySelector('[name="scroll_delta"]') || {}).value || "");
        body.scroll_delta = parseInt(scrollRaw, 10);
      } else if (kind === "wait") {
        var durationRaw = ((addForm.querySelector('[name="duration_seconds"]') || {}).value || "");
        body.duration_seconds = Number(durationRaw);
      } else if (kind === "condition") {
        body.presence = ((addForm.querySelector('[name="presence"]') || {}).value || "has");
        body.text = ((addForm.querySelector('[name="condition_target"]') || {}).value || "");
        body.then_action = ((addForm.querySelector('[name="then_action"]') || {}).value || "");
      }
      var submitBtn = addForm.querySelector("button.add-step-submit");
      if (submitBtn) submitBtn.disabled = true;
      setAddStatus("新增中…", false);
      fetch("/api/runs/" + encodeURIComponent(runId) + "/events/add", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body)
      })
        .then(function (response) {
          return response.json().then(function (payload) {
            return { ok: response.ok, payload: payload };
          });
        })
        .then(function (result) {
          if (submitBtn) submitBtn.disabled = false;
          if (!result.ok || !result.payload || !result.payload.ok) {
            var err = (result.payload && result.payload.error) || "新增失敗";
            setAddStatus(err, true);
            return;
          }
          var newIndex = result.payload.event_index;
          var hash = newIndex ? ("#event-" + newIndex) : "";
          window.location.hash = hash;
          window.location.reload();
        })
        .catch(function () {
          if (submitBtn) submitBtn.disabled = false;
          setAddStatus("無法連線主程式，請確認主程式正在執行。", true);
        });
    });
  }

  (function openHashedEvent() {
    var hash = window.location.hash || "";
    var match = hash.match(/^#event-(\\d+)$/);
    if (!match) return;
    var group = document.getElementById("event-" + match[1]);
    if (!group) {
      group = document.querySelector(
        '.instruction-group[data-event-index="' + match[1] + '"]'
      );
    }
    if (!group) return;
    group.open = true;
    if (typeof group.scrollIntoView === "function") {
      group.scrollIntoView({ block: "start" });
    }
  })();
})();
""".strip()

_RECORDING_PLAYBACK_SCRIPT = """
(function () {
  var panel = document.getElementById("tab-playback");
  var dataEl = document.getElementById("recording-playback-frames");
  var img = document.getElementById("playback-image");
  var caption = document.getElementById("playback-caption");
  var prevBtn = document.getElementById("playback-prev");
  var toggleBtn = document.getElementById("playback-toggle");
  var nextBtn = document.getElementById("playback-next");
  var gotoBtn = document.getElementById("playback-goto");
  if (!panel || !dataEl || !img || !caption || !prevBtn || !toggleBtn || !nextBtn || !gotoBtn) return;

  var frames = [];
  try { frames = JSON.parse(dataEl.textContent || "[]"); } catch (e) { frames = []; }
  if (!frames.length) return;

  var index = 0;
  var timer = null;
  var INTERVAL_MS = 800;

  function captionText(frame) {
    if (frame.step) return frame.step + ". " + (frame.label || "");
    return frame.label || "";
  }

  function show(nextIndex) {
    index = (nextIndex + frames.length) % frames.length;
    var frame = frames[index];
    img.src = frame.src || "";
    img.alt = captionText(frame);
    caption.textContent = captionText(frame);
    gotoBtn.disabled = !frame.anchor;
  }

  function setToggleLabel() {
    var playing = timer !== null;
    toggleBtn.textContent = playing ? "暫停" : "播放";
    toggleBtn.setAttribute("aria-label", playing ? "暫停" : "播放");
  }

  function play() {
    if (timer !== null) return;
    timer = setInterval(function () {
      show(index + 1);
    }, INTERVAL_MS);
    setToggleLabel();
  }

  function pause() {
    if (timer !== null) {
      clearInterval(timer);
      timer = null;
    }
    setToggleLabel();
  }

  function restartIfPlaying() {
    if (timer === null) return;
    pause();
    play();
  }

  prevBtn.addEventListener("click", function () {
    show(index - 1);
    restartIfPlaying();
  });
  nextBtn.addEventListener("click", function () {
    show(index + 1);
    restartIfPlaying();
  });
  toggleBtn.addEventListener("click", function () {
    if (timer !== null) pause();
    else play();
  });
  gotoBtn.addEventListener("click", function () {
    var frame = frames[index];
    if (!frame || !frame.anchor) return;
    var target = document.getElementById(frame.anchor);
    if (window.location.hash !== "#steps") {
      window.location.hash = "steps";
    }
    if (!target) return;
    if (target.tagName === "DETAILS") target.open = true;
    if (typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ block: "start" });
    }
  });

  function syncPlaying() {
    if (panel.hasAttribute("hidden")) pause();
    else play();
  }

  show(0);
  if (typeof MutationObserver === "function") {
    var observer = new MutationObserver(syncPlaying);
    observer.observe(panel, { attributes: true, attributeFilter: ["hidden"] });
  }
  syncPlaying();
})();
""".strip()

_INDEX_STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", "Microsoft JhengHei", system-ui, sans-serif;
  margin: 0; padding: 2rem; line-height: 1.5;
  background: #f5f6f8; color: #1f2328;
}
h1 { font-size: 1.6rem; margin: 0 0 .25rem; }
.intro { color: #57606a; margin: 0 0 .75rem; }
.bulk-bar {
  display: flex; flex-wrap: wrap; align-items: center; gap: .5rem .75rem;
  margin: 0 0 1.25rem; padding: .65rem .9rem;
  background: #fff; border: 1px solid #d0d7de; border-radius: 8px;
}
.bulk-bar .bulk-count { color: #57606a; font-size: .9rem; min-width: 5.5rem; }
.bulk-bar button {
  appearance: none; border: 1px solid #d0d7de; background: #f6f8fa;
  cursor: pointer; border-radius: 6px; padding: .35rem .7rem;
  font-size: .85rem; line-height: 1.2; font-family: inherit;
}
.bulk-bar button:hover:not(:disabled) { background: #eaeef2; }
.bulk-bar button:disabled { opacity: .45; cursor: not-allowed; }
.bulk-bar .bulk-bug { color: #9a6700; border-color: #d4a72c; background: #fff8c5; }
.bulk-bar .bulk-bug:hover:not(:disabled) { background: #fff1a8; }
.bulk-bar .bulk-delete { color: #cf222e; border-color: #ff8182; background: #ffebe9; }
.bulk-bar .bulk-delete:hover:not(:disabled) { background: #ffd7d5; }
.empty { color: #8c959f; font-style: italic; }
.reports {
  width: 100%; border-collapse: collapse; background: #fff;
  border: 1px solid #d0d7de; border-radius: 10px; overflow: hidden;
  box-shadow: 0 1px 2px rgba(0,0,0,.04);
}
.reports th, .reports td {
  text-align: left; vertical-align: top; padding: .75rem 1rem;
  border-top: 1px solid #d0d7de;
}
.reports thead th {
  border-top: none; background: #f6f8fa; color: #57606a; font-size: .85rem;
}
.reports thead th.sortable {
  cursor: pointer; user-select: none; white-space: nowrap;
}
.reports thead th.sortable:hover { color: #1f2328; background: #eaeef2; }
.reports thead th.sortable::after {
  content: "⇅"; display: inline-block; margin-left: .35rem;
  font-size: .7rem; opacity: .35; vertical-align: middle;
}
.reports thead th.sortable[aria-sort="ascending"]::after { content: "▲"; opacity: .85; }
.reports thead th.sortable[aria-sort="descending"]::after { content: "▼"; opacity: .85; }
.reports thead th.no-sort { width: 5.5rem; text-align: center; }
.reports thead th.select-col,
.reports td.select-col {
  width: 2.5rem; text-align: center; vertical-align: middle; padding-left: .75rem; padding-right: .5rem;
}
.reports td.actions { text-align: center; vertical-align: middle; white-space: nowrap; }
.select-run, .select-all {
  appearance: none; -webkit-appearance: none;
  width: 1rem; height: 1rem; cursor: pointer;
  margin: 0; vertical-align: middle;
  border: 1.5px solid #c9d1d9; border-radius: 3px;
  background: #f6f8fa; box-shadow: inset 0 0 0 1px #fff;
}
.select-run:hover, .select-all:hover { border-color: #96c8ff; background: #eef5ff; }
.select-run:checked, .select-all:checked {
  border-color: #54aeff; background: #54aeff;
  box-shadow: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.2' stroke-linecap='round' stroke-linejoin='round' d='M3.5 8.5l3 3 6-6'/%3E%3C/svg%3E");
  background-size: 100% 100%;
}
.select-run:indeterminate, .select-all:indeterminate {
  border-color: #54aeff; background: #54aeff;
  box-shadow: none;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Cpath fill='none' stroke='%23ffffff' stroke-width='2.2' stroke-linecap='round' d='M4 8h8'/%3E%3C/svg%3E");
  background-size: 100% 100%;
}
.select-run:disabled, .select-all:disabled { opacity: .45; cursor: wait; }
.delete-run, .bug-run {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px;
  padding: .2rem .4rem; font-size: 1rem; line-height: 1;
}
.delete-run { color: #cf222e; }
.delete-run:hover { background: #ffebe9; border-color: #ff8182; }
.delete-run:disabled { opacity: .45; cursor: wait; }
.bug-run { color: #9a6700; }
.bug-run:hover { background: #fff8c5; border-color: #d4a72c; }
.bug-run:disabled { opacity: .45; cursor: wait; }
.reports tbody tr:hover { background: #f6f8fa; }
.reports tbody tr.selected { background: #ddf4ff; }
.reports tbody tr.selected:hover { background: #cceafc; }
.reports a { color: #0969da; text-decoration: none; font-weight: 600; word-break: break-all; }
.reports a:hover { text-decoration: underline; }
.badge { display: inline-block; padding: .1rem .55rem; border-radius: 999px; font-size: .8rem; font-weight: 600; }
.badge.ok { background: #dafbe1; color: #116329; }
.badge.fail { background: #ffebe9; color: #cf222e; }
.badge.neutral { background: #eaeef2; color: #57606a; }
.mono { font-family: ui-monospace, "Cascadia Code", Consolas, monospace; font-size: .9rem; }
.tabs {
  display: flex; flex-wrap: wrap; gap: .35rem; margin: 0 0 1.25rem;
  border-bottom: 1px solid #d0d7de; padding-bottom: .35rem;
}
.tabs button {
  appearance: none; border: 1px solid transparent; background: transparent;
  cursor: pointer; border-radius: 6px 6px 0 0; padding: .45rem .9rem;
  font-size: .95rem; font-family: inherit; color: #57606a; font-weight: 600;
}
.tabs button:hover { color: #1f2328; background: #eaeef2; }
.tabs button.active {
  color: #0969da; border-color: #d0d7de #d0d7de #f5f6f8; background: #fff;
  margin-bottom: -1px; border-bottom-color: #fff;
}
.tab-panel[hidden] { display: none; }
@media (max-width: 720px) {
  .instruction-edit-panels { grid-template-columns: 1fr; }
  .reports, .reports thead, .reports tbody, .reports th, .reports td, .reports tr { display: block; }
  .reports thead { display: none; }
  .reports tr { border-top: 1px solid #d0d7de; padding: .5rem 0; }
  .reports td { border-top: none; padding: .25rem 1rem; }
  .reports td.select-col { padding-top: .5rem; }
  .reports td.select-col::before { display: none; }
  .reports td::before {
    content: attr(data-label); display: block; color: #57606a;
    font-size: .75rem; font-weight: 600; margin-bottom: .1rem;
  }
}
""".strip()

_INDEX_SCRIPT = """
(function () {
  function requireLocalServer() {
    if (!window.location.protocol || window.location.protocol === "file:") {
      window.alert("無法操作：請從主程式的「報告列表」開啟此頁（需本機服務）。");
      return false;
    }
    return true;
  }

  function postRunAction(runId, action) {
    return fetch("/api/runs/" + encodeURIComponent(runId) + "/" + action, { method: "POST" })
      .then(function (response) {
        return response.json().then(function (payload) {
          return { ok: response.ok && payload && payload.ok, payload: payload || {}, status: response.status };
        }).catch(function () {
          return { ok: false, payload: {}, status: response.status };
        });
      });
  }

  function formatSelectionSummary(items) {
    var labels = items.map(function (item) { return item.label; });
    var preview = labels.slice(0, 8).join("、");
    if (labels.length > 8) preview += "…（共 " + labels.length + " 筆）";
    return preview;
  }

  function initTabs() {
    var buttons = Array.prototype.slice.call(document.querySelectorAll(".tabs button[data-tab]"));
    var panels = Array.prototype.slice.call(document.querySelectorAll(".tab-panel[data-tab]"));
    if (!buttons.length || !panels.length) return;
    var allowed = { runs: true, smart: true, recordings: true };

    function activate(tabId) {
      var resolved = allowed[tabId] ? tabId : "runs";
      buttons.forEach(function (btn) {
        var active = btn.getAttribute("data-tab") === resolved;
        btn.classList.toggle("active", active);
        btn.setAttribute("aria-selected", active ? "true" : "false");
      });
      panels.forEach(function (panel) {
        var active = panel.getAttribute("data-tab") === resolved;
        if (active) panel.removeAttribute("hidden");
        else panel.setAttribute("hidden", "");
      });
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, "", "#" + resolved);
      } else {
        window.location.hash = resolved;
      }
    }

    buttons.forEach(function (btn) {
      btn.addEventListener("click", function () {
        activate(btn.getAttribute("data-tab") || "runs");
      });
    });

    var hash = (window.location.hash || "").replace(/^#/, "");
    activate(allowed[hash] ? hash : "runs");
  }

  function initPanel(panel) {
    var table = panel.querySelector("table.reports");
    if (!table || !table.tBodies.length) return;
    var tbody = table.tBodies[0];
    var headers = Array.prototype.slice.call(table.querySelectorAll("thead th"));
    var sortCol = -1;
    var sortAsc = true;
    var selectAll = panel.querySelector("input.select-all");
    var bulkCount = panel.querySelector(".bulk-count");
    var bulkBug = panel.querySelector("button.bulk-bug");
    var bulkDelete = panel.querySelector("button.bulk-delete");
    var intro = panel.querySelector("p.intro");
    var kind = panel.getAttribute("data-tab") || "runs";
    var bulkBusy = false;

    function cellValue(row, col) {
      var cell = row.cells[col];
      if (!cell) return "";
      if (cell.getAttribute("data-sort") != null) return cell.getAttribute("data-sort");
      return (cell.textContent || "").trim();
    }

    function isEmpty(value) {
      return value === "" || value === "—";
    }

    function compareRows(a, b, type) {
      var va = cellValue(a, sortCol);
      var vb = cellValue(b, sortCol);
      if (isEmpty(va) && isEmpty(vb)) return 0;
      if (isEmpty(va)) return 1;
      if (isEmpty(vb)) return -1;
      var cmp;
      if (type === "num") {
        cmp = parseFloat(va) - parseFloat(vb);
        if (isNaN(cmp)) cmp = 0;
      } else {
        cmp = va.localeCompare(vb, undefined, { numeric: true, sensitivity: "base" });
      }
      return sortAsc ? cmp : -cmp;
    }

    function applySort(col, ascending) {
      var th = headers[col];
      if (!th || th.classList.contains("no-sort")) return;
      var type = th.getAttribute("data-type") || "text";
      sortCol = col;
      sortAsc = ascending;
      headers.forEach(function (header) {
        header.removeAttribute("aria-sort");
      });
      th.setAttribute("aria-sort", sortAsc ? "ascending" : "descending");
      var rows = Array.prototype.slice.call(tbody.rows);
      rows.sort(function (a, b) { return compareRows(a, b, type); });
      rows.forEach(function (row) { tbody.appendChild(row); });
    }

    function isTimeColumn(th) {
      return (th.textContent || "").trim() === "時間";
    }

    headers.forEach(function (th, col) {
      if (th.classList.contains("no-sort")) return;
      th.classList.add("sortable");
      th.setAttribute("tabindex", "0");
      th.setAttribute("role", "columnheader");
      th.setAttribute("title", "點選排序");

      function sortByColumn() {
        if (sortCol === col) {
          applySort(col, !sortAsc);
        } else {
          // 時間：預設新→舊；其他欄位：預設升冪
          applySort(col, !isTimeColumn(th));
        }
      }

      th.addEventListener("click", sortByColumn);
      th.addEventListener("keydown", function (event) {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          sortByColumn();
        }
      });
    });

    // 預設依時間由新到舊
    var defaultTimeCol = -1;
    headers.forEach(function (th, col) {
      if (!th.classList.contains("no-sort") && isTimeColumn(th)) {
        defaultTimeCol = col;
      }
    });
    if (defaultTimeCol >= 0) {
      applySort(defaultTimeCol, false);
    }

    function introHelpText(count) {
      if (kind === "recordings") {
        return "共 " + count + " 筆錄製。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選錄製名稱開啟事件紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份錄製資料夾。";
      }
      if (kind === "smart") {
        return "共 " + count + " 筆智能模式報告。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選目標開啟步驟紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份報告資料夾。";
      }
      return "共 " + count + " 筆報告。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；點選執行名稱開啟步驟紀錄；點選欄位標題可排序；🐛 可回報 bug；垃圾桶可刪除整份報告資料夾。";
    }

    function updateIntroCount() {
      if (!intro) return;
      intro.textContent = introHelpText(tbody.rows.length);
    }

    function selectedCheckboxes() {
      return Array.prototype.slice.call(tbody.querySelectorAll("input.select-run:checked"));
    }

    function syncRowSelected(checkbox) {
      var row = checkbox.closest("tr");
      if (!row) return;
      if (checkbox.checked) row.classList.add("selected");
      else row.classList.remove("selected");
    }

    function updateBulkBar() {
      var selected = selectedCheckboxes();
      var count = selected.length;
      var total = tbody.querySelectorAll("input.select-run").length;
      if (bulkCount) bulkCount.textContent = "已選 " + count + " 筆";
      if (bulkBug) bulkBug.disabled = bulkBusy || count === 0;
      if (bulkDelete) bulkDelete.disabled = bulkBusy || count === 0;
      if (selectAll) {
        selectAll.checked = total > 0 && count === total;
        selectAll.indeterminate = count > 0 && count < total;
        selectAll.disabled = bulkBusy || total === 0;
      }
    }

    function setBulkBusy(busy) {
      bulkBusy = busy;
      Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
        cb.disabled = busy;
      });
      updateBulkBar();
    }

    function getSelectedItems() {
      return selectedCheckboxes().map(function (cb) {
        return {
          checkbox: cb,
          runId: cb.getAttribute("data-run-id") || "",
          label: cb.getAttribute("data-run-label") || cb.getAttribute("data-run-id") || "",
          row: cb.closest("tr"),
        };
      }).filter(function (item) { return !!item.runId; });
    }

    var rangeAnchor = null;

    function runCheckboxes() {
      return Array.prototype.slice.call(tbody.querySelectorAll("input.select-run"));
    }

    function setRunChecked(checkbox, checked) {
      if (!checkbox || checkbox.disabled) return;
      checkbox.checked = checked;
      syncRowSelected(checkbox);
    }

    function selectRunRange(fromCheckbox, toCheckbox, checked) {
      var boxes = runCheckboxes();
      var start = boxes.indexOf(fromCheckbox);
      var end = boxes.indexOf(toCheckbox);
      if (start < 0 || end < 0) return false;
      var lo = Math.min(start, end);
      var hi = Math.max(start, end);
      for (var i = lo; i <= hi; i++) setRunChecked(boxes[i], checked);
      updateBulkBar();
      return true;
    }

    table.addEventListener("selectstart", function (event) {
      if (event.shiftKey) event.preventDefault();
    });

    Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
      syncRowSelected(cb);
      cb.addEventListener("change", function () {
        syncRowSelected(cb);
        updateBulkBar();
      });
      cb.addEventListener("click", function (event) {
        event.stopPropagation();
        if (bulkBusy || cb.disabled) return;
        if (event.shiftKey && rangeAnchor && rangeAnchor !== cb && rangeAnchor.isConnected) {
          selectRunRange(rangeAnchor, cb, cb.checked);
        }
        rangeAnchor = cb;
      });
    });

    tbody.addEventListener("click", function (event) {
      if (!event.shiftKey || bulkBusy) return;
      if (event.target.closest("button, input")) return;
      var row = event.target.closest("tr");
      if (!row || !tbody.contains(row)) return;
      var checkbox = row.querySelector("input.select-run");
      if (!checkbox || checkbox.disabled) return;
      event.preventDefault();
      setRunChecked(checkbox, true);
      if (rangeAnchor && rangeAnchor !== checkbox && rangeAnchor.isConnected) {
        selectRunRange(rangeAnchor, checkbox, true);
      } else {
        updateBulkBar();
      }
      rangeAnchor = checkbox;
    });

    if (selectAll) {
      selectAll.addEventListener("click", function (event) {
        event.stopPropagation();
      });
      selectAll.addEventListener("change", function () {
        var checked = selectAll.checked;
        Array.prototype.slice.call(tbody.querySelectorAll("input.select-run")).forEach(function (cb) {
          if (cb.disabled) return;
          cb.checked = checked;
          syncRowSelected(cb);
        });
        updateBulkBar();
      });
    }

    if (bulkBug) {
      bulkBug.addEventListener("click", function (event) {
        event.preventDefault();
        var items = getSelectedItems();
        if (!items.length) return;
        var summary = formatSelectionSummary(items);
        if (!window.confirm("確定回報選取的 " + items.length + " 筆報告？\\n" + summary + "\\n將壓縮各執行資料夾並複製到 \\\\\\\\192.168.0.9\\\\Joseph\\\\CUA-BUG。")) {
          return;
        }
        if (!requireLocalServer()) return;
        setBulkBusy(true);
        var okCount = 0;
        var failures = [];
        var chain = Promise.resolve();
        items.forEach(function (item) {
          chain = chain.then(function () {
            return postRunAction(item.runId, "bug").then(function (result) {
              if (result.ok) {
                okCount += 1;
              } else {
                var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
                failures.push(item.label + "：" + message);
              }
            }).catch(function () {
              failures.push(item.label + "：無法連線本機服務");
            });
          });
        });
        chain.then(function () {
          setBulkBusy(false);
          var lines = ["成功 " + okCount + " / 失敗 " + failures.length];
          if (failures.length) lines = lines.concat(failures.slice(0, 10));
          if (failures.length > 10) lines.push("…其餘 " + (failures.length - 10) + " 筆略");
          window.alert(lines.join("\\n"));
        });
      });
    }

    if (bulkDelete) {
      bulkDelete.addEventListener("click", function (event) {
        event.preventDefault();
        var items = getSelectedItems();
        if (!items.length) return;
        var summary = formatSelectionSummary(items);
        if (!window.confirm("確定刪除選取的 " + items.length + " 筆報告？\\n" + summary + "\\n將刪除整個資料夾，且無法復原。")) {
          return;
        }
        if (!requireLocalServer()) return;
        setBulkBusy(true);
        var failures = [];
        var dropped = false;
        var chain = Promise.resolve();
        items.forEach(function (item) {
          chain = chain.then(function () {
            return postRunAction(item.runId, "delete").then(function (result) {
              if (result.ok) {
                if (item.row && item.row.parentNode) item.row.parentNode.removeChild(item.row);
              } else {
                var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
                failures.push(item.label + "：" + message);
              }
            }).catch(function () {
              dropped = true;
            });
          });
        });
        chain.then(function () {
          if (dropped || !tbody.rows.length) {
            window.location.reload();
            return;
          }
          setBulkBusy(false);
          updateIntroCount();
          updateBulkBar();
          if (failures.length) {
            var lines = ["部分刪除失敗（" + failures.length + " 筆）："].concat(failures.slice(0, 10));
            if (failures.length > 10) lines.push("…其餘 " + (failures.length - 10) + " 筆略");
            window.alert(lines.join("\\n"));
          }
        });
      });
    }

    Array.prototype.slice.call(panel.querySelectorAll("button.bug-run")).forEach(function (btn) {
      btn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var runId = btn.getAttribute("data-run-id") || "";
        if (!runId) return;
        var label = btn.getAttribute("data-run-label") || runId;
        if (!window.confirm("確定回報「" + label + "」？\\n將壓縮該執行資料夾並複製到 \\\\\\\\192.168.0.9\\\\Joseph\\\\CUA-BUG。")) {
          return;
        }
        if (!requireLocalServer()) return;
        btn.disabled = true;
        postRunAction(runId, "bug")
          .then(function (result) {
            btn.disabled = false;
            if (!result.ok) {
              var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
              window.alert("回報失敗：" + message);
              return;
            }
            var copied = (result.payload && result.payload.copied_to) || "";
            window.alert(copied ? ("已複製到：\\n" + copied) : "已壓縮並複製到 bug 分享資料夾。");
          })
          .catch(function () {
            window.alert("無法回報：請從主程式的「報告列表」開啟此頁（需本機服務）。");
            btn.disabled = false;
          });
      });
    });

    Array.prototype.slice.call(panel.querySelectorAll("button.delete-run")).forEach(function (btn) {
      btn.addEventListener("click", function (event) {
        event.preventDefault();
        event.stopPropagation();
        var runId = btn.getAttribute("data-run-id") || "";
        if (!runId) return;
        var label = btn.getAttribute("data-run-label") || runId;
        if (!window.confirm("確定刪除報告「" + label + "」？\\n將刪除整個資料夾，且無法復原。")) {
          return;
        }
        if (!requireLocalServer()) return;
        btn.disabled = true;
        postRunAction(runId, "delete")
          .then(function (result) {
            if (!result.ok) {
              var message = (result.payload && result.payload.error) || ("HTTP " + result.status);
              window.alert("刪除失敗：" + message);
              btn.disabled = false;
              return;
            }
            var row = btn.closest("tr");
            if (row && row.parentNode) row.parentNode.removeChild(row);
            if (!tbody.rows.length) {
              window.location.reload();
              return;
            }
            updateIntroCount();
            updateBulkBar();
          })
          .catch(function () {
            window.location.reload();
          });
      });
    });

    updateBulkBar();
  }

  initTabs();
  Array.prototype.slice.call(document.querySelectorAll(".tab-panel")).forEach(initPanel);
})();
""".strip()


def session_html_path(run_root: Path) -> Path:
    return run_root / _HTML_NAME


def recording_html_path(run_root: Path) -> Path:
    return run_root / _RECORDING_HTML_NAME


def runs_index_html_path(runs_root: Path) -> Path:
    return Path(runs_root) / _INDEX_HTML_NAME


def _hand_csv_path(run_root: Path) -> Path:
    return run_root / "hand.csv"


def _coerce_args(value: Any) -> Any:
    """Parse an args value that may be a JSON string, a Python ``repr`` dict, or already structured.

    ``hand.csv`` stores args via ``csv.DictWriter`` (Python repr with single quotes), so plain
    ``json.loads`` fails. Try JSON first, then ``ast.literal_eval``.
    """
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text:
        return {}
    try:
        return json.loads(text)
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def _flatten_args_pairs(args: Any, prefix: str = "") -> list[tuple[str, str]]:
    """Flatten nested args into ``(key, value)`` pairs for table rendering."""
    pairs: list[tuple[str, str]] = []

    if isinstance(args, dict):
        for key, value in args.items():
            full_key = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                pairs.extend(_flatten_args_pairs(value, full_key))
            elif isinstance(value, list):
                if not value:
                    pairs.append((full_key, "（空）"))
                else:
                    for index, item in enumerate(value):
                        item_key = f"{full_key}[{index}]"
                        if isinstance(item, (dict, list)):
                            pairs.extend(_flatten_args_pairs(item, item_key))
                        else:
                            pairs.append((item_key, str(item)))
            else:
                pairs.append((full_key, str(value)))
        return pairs

    if isinstance(args, list):
        for index, item in enumerate(args):
            item_key = f"{prefix}[{index}]" if prefix else f"[{index}]"
            if isinstance(item, (dict, list)):
                pairs.extend(_flatten_args_pairs(item, item_key))
            else:
                pairs.append((item_key, str(item)))
        return pairs

    if args is None:
        return []
    return [("值", str(args))]


_INSTRUCTION_ARG_KEYS = frozenset(
    {"instruction", "start_instruction", "destination_instruction"}
)
_INSTRUCTION_ARG_LABELS = {
    "instruction": "指令",
    "start_instruction": "起點指令",
    "destination_instruction": "終點指令",
}


def _instruction_meta_pairs(args: Any) -> list[tuple[str, str]]:
    """Return ``(label, value)`` pairs for instruction fields stored in tool args."""
    if not isinstance(args, dict):
        return []

    pairs: list[tuple[str, str]] = []
    for key in ("instruction", "start_instruction", "destination_instruction"):
        value = args.get(key)
        if isinstance(value, str) and value.strip():
            pairs.append((_INSTRUCTION_ARG_LABELS[key], value.strip()))
    return pairs


def _yolo_ocr_twin_instruction(analysis: Any, *, primary: str = "") -> str:
    """Return the durable YOLO+OCR twin instruction, if it differs from ``primary``."""
    if not isinstance(analysis, dict):
        return ""
    fallback = analysis.get("yolo_ocr_fallback")
    if not isinstance(fallback, dict):
        return ""
    twin = fallback.get("instruction")
    if not isinstance(twin, str):
        return ""
    text = twin.strip()
    if not text:
        return ""
    if primary.strip() and text == primary.strip():
        return ""
    return text


def _yolo_ocr_twin_summary_html(twin: str) -> str:
    """Muted summary line for the YOLO+OCR twin under the primary instruction."""
    if not twin:
        return ""
    return (
        f'<span class="instruction-yolo-twin">'
        f"YOLO+OCR 備援：{escape(twin)}"
        f"</span>"
    )


def _args_without_instructions(args: Any) -> Any:
    if not isinstance(args, dict):
        return args
    return {key: value for key, value in args.items() if key not in _INSTRUCTION_ARG_KEYS}


def _render_instruction_meta_html(pairs: list[tuple[str, str]]) -> str:
    if not pairs:
        return ""
    return "".join(
        f"<dt>{escape(label)}</dt><dd>{escape(value)}</dd>" for label, value in pairs
    )


def _render_args_html(args: dict[str, Any] | Any) -> str:
    """Render args as a key/value table inside a collapsed ``<details>`` block."""
    pairs = _flatten_args_pairs(args)
    if pairs:
        rows = "".join(
            f"<tr><th>{escape(key)}</th><td>{escape(value)}</td></tr>" for key, value in pairs
        )
        body = f'<table class="args-table"><tbody>{rows}</tbody></table>'
    else:
        body = '<p class="args-empty">（無）</p>'
    return f'<details class="args"><summary>參數</summary>{body}</details>'


def _timestamp_text(timestamp: datetime | str | None) -> str:
    """Format a timestamp for display, e.g. ``2026-07-17 14:30:32 (UTC+08:00)``.

    Parses ISO 8601 input, converts timezone-aware values to local time, and drops microseconds.
    Falls back to the raw string when it cannot be parsed.
    """
    if timestamp is None:
        return ""
    if isinstance(timestamp, datetime):
        dt: datetime | None = timestamp
    else:
        text = str(timestamp).strip()
        if not text:
            return ""
        try:
            dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return text

    if dt.tzinfo is not None:
        dt = dt.astimezone()
        offset = dt.strftime("%z")
        formatted = dt.strftime("%Y-%m-%d %H:%M:%S")
        if offset:
            return f"{formatted} (UTC{offset[:3]}:{offset[3:]})"
        return formatted
    return dt.strftime("%Y-%m-%d %H:%M:%S")


def _parse_aware_timestamp(timestamp: datetime | str | None) -> datetime | None:
    """Parse an ISO timestamp that carries a timezone. Naive values are dropped."""
    if isinstance(timestamp, datetime):
        return timestamp if timestamp.tzinfo is not None else None
    if not isinstance(timestamp, str):
        return None
    text = timestamp.strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed


def _timestamp_clock(timestamp: datetime | str | None) -> str:
    """Local clock with milliseconds, e.g. ``11:15:44.157``."""
    parsed = _parse_aware_timestamp(timestamp)
    if parsed is None:
        if isinstance(timestamp, str) and timestamp.strip():
            return timestamp.strip()
        return ""
    local = parsed.astimezone()
    return local.strftime("%H:%M:%S.") + f"{local.microsecond // 1000:03d}"


def _timestamp_detail(timestamp: datetime | str | None) -> str:
    """Local datetime with milliseconds and offset, for a tooltip."""
    parsed = _parse_aware_timestamp(timestamp)
    if parsed is None:
        return _timestamp_clock(timestamp)
    local = parsed.astimezone()
    clock = local.strftime("%Y-%m-%d %H:%M:%S.") + f"{local.microsecond // 1000:03d}"
    offset = local.strftime("%z")
    if offset:
        return f"{clock} (UTC{offset[:3]}:{offset[3:]})"
    return clock


def _recording_step_time_badge(
    event: dict[str, Any],
    next_event: dict[str, Any] | None,
    stopped_at_utc: str | None,
) -> str:
    """Start/end clocks for the checkboxes-and-badges row.

    Start is this step's ``timestamp_utc``. End is the next step's start, or
    the recording stop time when this is the last step.
    """
    start_raw = event.get("timestamp_utc")
    start = start_raw.strip() if isinstance(start_raw, str) and start_raw.strip() else None
    end: str | None = None
    end_note = ""
    if isinstance(next_event, dict):
        raw_next = next_event.get("timestamp_utc")
        if isinstance(raw_next, str) and raw_next.strip():
            end = raw_next.strip()
            end_note = "結束為下一步的開始時間"
    if end is None and isinstance(stopped_at_utc, str) and stopped_at_utc.strip():
        end = stopped_at_utc.strip()
        end_note = "結束為錄製停止時間"
    start_clock = _timestamp_clock(start) if start else "—"
    end_clock = _timestamp_clock(end) if end else "—"
    title_parts: list[str] = []
    if start:
        title_parts.append(f"開始 {_timestamp_detail(start)}")
    if end:
        title_parts.append(f"結束 {_timestamp_detail(end)}")
    if end_note:
        title_parts.append(end_note)
    title = "&#10;".join(escape(part, quote=True) for part in title_parts)
    label = escape(f"{start_clock} → {end_clock}")
    title_attr = f' title="{title}"' if title else ""
    return f'<span class="badge neutral step-time"{title_attr}>{label}</span>'


def _status_text(ok: bool) -> str:
    return "成功" if ok else "失敗"


def _parse_csv_bool(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().lower() in {"1", "true", "yes"}


def _resolve_run_screenshot(raw: str | None, run_root: Path) -> Path | None:
    """Resolve a ``hand.csv`` screenshot path to an existing file, regardless of cwd.

    Stored paths may be absolute or relative to the repo root (the app's working directory),
    e.g. ``runs/<run_id>/eye/<file>.png``. Returns ``None`` when no candidate exists.
    """
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute():
        if candidate.is_file():
            return candidate
        # Relocated run folders leave absolute paths to another machine/cwd.
        if candidate.name:
            remapped = run_root / "eye" / candidate.name
            if remapped.is_file():
                return remapped
        return None
    repo_root = run_root.parent.parent
    for resolved in (repo_root / candidate, run_root / "eye" / candidate.name):
        if resolved.is_file():
            return resolved
    return None


def _recording_roots_for_remap(run_root: Path) -> list[Path]:
    """Candidate ``recordings`` roots when remapping absolute paths from other machines."""
    roots: list[Path] = []
    parent = run_root.parent
    # Typical layout: <repo>/runs/<run_id> → <repo>/recordings
    roots.append(parent.parent / "recordings")
    # When runs and recordings are siblings under the same parent already named runs.
    if parent.name.lower() != "recordings":
        roots.append(parent / "recordings")
    try:
        from src.common.settings import resolve_recordings_dir

        roots.append(resolve_recordings_dir())
    except Exception:
        pass
    seen: set[str] = set()
    unique: list[Path] = []
    for root in roots:
        key = str(root)
        if key in seen:
            continue
        seen.add(key)
        unique.append(root)
    return unique


def _resolve_baseline_screenshot(raw: str | None, run_root: Path) -> Path | None:
    """Resolve a recording after-baseline path for session HTML.

    Handles absolute paths that still exist, paths under the run's ``eye/`` folder,
    and relocated machine paths that still contain ``recordings/<id>/screenshots/...``.
    """
    if not raw or not str(raw).strip():
        return None
    text = str(raw).strip()
    found = _resolve_run_screenshot(text, run_root)
    if found is not None:
        return found
    candidate = Path(text)
    if candidate.is_file():
        return candidate
    parts = candidate.parts
    for index, part in enumerate(parts):
        if part.lower() != "recordings" or index + 1 >= len(parts):
            continue
        relative = Path(*parts[index + 1 :])
        for recordings_root in _recording_roots_for_remap(run_root):
            mapped = recordings_root / relative
            if mapped.is_file():
                return mapped
        break
    if candidate.name:
        for recordings_root in _recording_roots_for_remap(run_root):
            if not recordings_root.is_dir():
                continue
            # Last resort: basename under any recording's screenshots folder.
            for shot in recordings_root.glob(f"*/screenshots/{candidate.name}"):
                if shot.is_file():
                    return shot
    return None


def _relative_img_src(screenshot: Path | None, run_root: Path) -> str | None:
    """Return an ``<img src>`` value relative to the HTML file (which lives in ``run_root``)."""
    if screenshot is None:
        return None
    resolved = screenshot.resolve()
    run_resolved = run_root.resolve()
    try:
        rel = resolved.relative_to(run_resolved)
        return str(rel).replace("\\", "/")
    except ValueError:
        pass
    # Prefer a relative path for siblings (e.g. ``../recordings/...``) so HTTP report
    # serving from the common parent works; fall back to file:// across drives.
    try:
        return Path(os.path.relpath(resolved, run_resolved)).as_posix()
    except ValueError:
        return resolved.as_uri()


def _parse_focus_rect(raw: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        return (int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3]))
    except (TypeError, ValueError):
        return None


def _local_screen_rect_from_event(
    event: dict[str, Any],
    rect: tuple[int, int, int, int],
    *,
    use_end: bool,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = rect
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    ox = oy = 0
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            ox, oy = int(offset[0]), int(offset[1])
        except (TypeError, ValueError):
            ox = oy = 0
    return left - ox, top - oy, right - ox, bottom - oy


def _local_focus_rect_from_event(
    event: dict[str, Any],
    *,
    use_end: bool,
) -> tuple[int, int, int, int] | None:
    parsed = _parse_focus_rect(event.get("focus_rect"))
    if parsed is None:
        return None
    return _local_screen_rect_from_event(event, parsed, use_end=use_end)


def _rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    rect: tuple[int, int, int, int] | None,
    *,
    use_end: bool = False,
) -> tuple[int, int, int, int] | None:
    """Map a screen LTRB into the screenshot's pixel space."""
    if event is None or screenshot is None or rect is None:
        return None
    if "screenshots" in {part.lower() for part in screenshot.parts}:
        return _local_screen_rect_from_event(event, rect, use_end=use_end)
    return rect


def _focus_rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    use_end: bool = False,
) -> tuple[int, int, int, int] | None:
    """Map ``focus_rect`` into the screenshot's pixel space.

    Recording monitor shots use monitor-local coords. Live eye / full-desktop
    shots keep screen coords so a dual-monitor capture still lines up.
    """
    if event is None:
        return None
    return _rect_for_screenshot(
        event,
        screenshot,
        _parse_focus_rect(event.get("focus_rect")),
        use_end=use_end,
    )


def _foreground_rect_from_event_signals(
    event: dict[str, Any] | None,
    *,
    after: bool,
    run_root: Path | None = None,
) -> tuple[int, int, int, int] | None:
    """Display-only foreground window LTRB from ``window_snapshot_debug`` signals."""
    if event is None:
        return None
    debug = event.get("window_snapshot_debug")
    if not isinstance(debug, dict):
        return None
    if run_root is not None:
        from src.recorder.models import hydrate_window_snapshot_debug

        raw_index = event.get("index")
        if isinstance(raw_index, int):
            hydrated = hydrate_window_snapshot_debug(run_root, raw_index, debug)
            if isinstance(hydrated, dict):
                debug = hydrated
    signals = debug.get("signals_after" if after else "signals_before")
    if not isinstance(signals, dict):
        return None
    return _parse_focus_rect(signals.get("foreground_rect"))


def _foreground_rect_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    after: bool,
    use_end: bool = False,
    run_root: Path | None = None,
) -> tuple[int, int, int, int] | None:
    return _rect_for_screenshot(
        event,
        screenshot,
        _foreground_rect_from_event_signals(event, after=after, run_root=run_root),
        use_end=use_end,
    )


def _landmark_overlay_cache_key(landmarks: list[dict[str, Any]] | None) -> str:
    if not landmarks:
        return ""
    parts: list[str] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        parts.append(
            f"{item.get('label')}|{item.get('side')}|{rect}"
        )
    return ";".join(parts)


def _peer_rects_cache_key(
    peer_rects: list[tuple[int, int, int, int]] | None,
) -> str:
    if not peer_rects:
        return ""
    return ";".join(str(rect) for rect in peer_rects)


def _ensure_focus_rect_annotated_image(
    screenshot: Path,
    focus_rect: tuple[int, int, int, int] | None = None,
    *,
    run_root: Path,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect: tuple[int, int, int, int] | None = None,
    target_rect: tuple[int, int, int, int] | None = None,
    peer_rects: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path | None:
    """Bake focus / foreground / target / peer / landmark overlays under ``focus_rect_debug``."""
    import hashlib

    from src.common.io_utils import imread_bgr, imwrite_bgr
    from src.recorder.text_resolve import draw_focus_rect_bgr

    if (
        focus_rect is None
        and foreground_rect is None
        and target_rect is None
        and not peer_rects
        and not landmarks
    ):
        return None
    try:
        mtime_ns = screenshot.stat().st_mtime_ns
    except OSError:
        return None
    cursor_key = ""
    if cursor_xy is not None:
        cursor_key = f"|{int(cursor_xy[0])},{int(cursor_xy[1])}"
    landmark_key = _landmark_overlay_cache_key(landmarks)
    peer_key = _peer_rects_cache_key(peer_rects)
    # v3: also mark every same-class input/scrollbar peer.
    digest = hashlib.sha1(
        (
            f"{screenshot.resolve()}|{mtime_ns}|{focus_rect}|{foreground_rect}"
            f"|{target_rect}|{peer_key}|{landmark_key}{cursor_key}|overlay_v3"
        ).encode("utf-8")
    ).hexdigest()[:16]
    dest = Path(run_root) / "focus_rect_debug" / f"{screenshot.stem}_{digest}.png"
    if dest.is_file():
        return dest
    bgr = imread_bgr(screenshot)
    if bgr is None:
        return None
    annotated = draw_focus_rect_bgr(
        bgr,
        focus_rect,
        cursor_local=cursor_xy,
        foreground_rect_local=foreground_rect,
        target_rect_local=target_rect,
        peer_rects_local=peer_rects,
        landmarks=landmarks,
    )
    if not imwrite_bgr(dest, annotated):
        return None
    return dest


def _display_screenshot_with_focus_rect(
    screenshot: Path | None,
    run_root: Path,
    *,
    focus_rect: tuple[int, int, int, int] | None = None,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect: tuple[int, int, int, int] | None = None,
    target_rect: tuple[int, int, int, int] | None = None,
    peer_rects: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> Path | None:
    if screenshot is None:
        return None
    if (
        focus_rect is None
        and foreground_rect is None
        and target_rect is None
        and not peer_rects
        and not landmarks
    ):
        return screenshot
    annotated = _ensure_focus_rect_annotated_image(
        screenshot,
        focus_rect,
        run_root=run_root,
        cursor_xy=cursor_xy,
        foreground_rect=foreground_rect,
        target_rect=target_rect,
        peer_rects=peer_rects,
        landmarks=landmarks,
    )
    return annotated if annotated is not None else screenshot


def _cursor_xy_from_event(event: dict[str, Any] | None) -> tuple[int, int] | None:
    if event is None:
        return None
    cursor = event.get("cursor_xy")
    if not isinstance(cursor, (list, tuple)) or len(cursor) != 2:
        return None
    try:
        return int(cursor[0]), int(cursor[1])
    except (TypeError, ValueError):
        return None


def _monitor_offset_xy(
    event: dict[str, Any] | None,
    *,
    use_end: bool = False,
) -> tuple[int, int]:
    if event is None:
        return 0, 0
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            return int(offset[0]), int(offset[1])
        except (TypeError, ValueError):
            return 0, 0
    return 0, 0


def _shift_rect_ltrb(
    rect: tuple[int, int, int, int],
    dx: int,
    dy: int,
) -> tuple[int, int, int, int]:
    left, top, right, bottom = rect
    return left + dx, top + dy, right + dx, bottom + dy


def _shift_landmark_overlays(
    landmarks: list[dict[str, Any]],
    dx: int,
    dy: int,
) -> list[dict[str, Any]]:
    if dx == 0 and dy == 0:
        return landmarks
    shifted: list[dict[str, Any]] = []
    for item in landmarks:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            continue
        try:
            ltrb = (
                int(rect[0]),
                int(rect[1]),
                int(rect[2]),
                int(rect[3]),
            )
        except (TypeError, ValueError):
            continue
        shifted.append(
            {
                "label": item.get("label"),
                "side": item.get("side"),
                "rect": _shift_rect_ltrb(ltrb, dx, dy),
            }
        )
    return shifted


def _shift_peer_rects(
    peer_rects: list[tuple[int, int, int, int]],
    dx: int,
    dy: int,
) -> list[tuple[int, int, int, int]]:
    if dx == 0 and dy == 0:
        return list(peer_rects)
    return [_shift_rect_ltrb(rect, dx, dy) for rect in peer_rects]


def _target_bbox_xywh_from_args(args: Any) -> tuple[int, int, int, int] | None:
    if not isinstance(args, dict):
        return None
    raw = args.get("target_bbox")
    if isinstance(raw, dict):
        try:
            return (
                int(raw["x"]),
                int(raw["y"]),
                int(raw["w"]),
                int(raw["h"]),
            )
        except (KeyError, TypeError, ValueError):
            return None
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            return int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
        except (TypeError, ValueError):
            return None
    return None


def _nearby_objects_from_args(args: Any) -> list[Any] | None:
    if not isinstance(args, dict):
        return None
    for key in ("nearby_objects_arg", "nearby_objects"):
        raw = args.get(key)
        if isinstance(raw, list) and raw:
            return raw
    return None


def _cursor_xy_from_args(args: Any) -> tuple[int, int] | None:
    """Live cursor / click point from hand tool args (``x`` / ``y``)."""
    if not isinstance(args, dict):
        return None
    try:
        x = args.get("x")
        y = args.get("y")
        if x is None or y is None:
            return None
        return int(x), int(y)
    except (TypeError, ValueError):
        return None


def _peer_bboxes_xywh_from_args(args: Any) -> list[tuple[int, int, int, int]]:
    if not isinstance(args, dict):
        return []
    raw = args.get("peer_bboxes")
    if not isinstance(raw, list):
        return []
    out: list[tuple[int, int, int, int]] = []
    for item in raw:
        if isinstance(item, dict):
            try:
                out.append(
                    (
                        int(item["x"]),
                        int(item["y"]),
                        int(item["w"]),
                        int(item["h"]),
                    )
                )
            except (KeyError, TypeError, ValueError):
                continue
        elif isinstance(item, (list, tuple)) and len(item) == 4:
            try:
                out.append((int(item[0]), int(item[1]), int(item[2]), int(item[3])))
            except (TypeError, ValueError):
                continue
    return out


def _landmarks_from_args(args: Any) -> list[dict[str, Any]]:
    """Live landmark overlays: ``{"label", "side", "rect": LTRB}``."""
    if not isinstance(args, dict):
        return []
    raw = args.get("landmarks")
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        rect = item.get("rect")
        if not (isinstance(rect, (list, tuple)) and len(rect) == 4):
            continue
        try:
            ltrb = (int(rect[0]), int(rect[1]), int(rect[2]), int(rect[3]))
        except (TypeError, ValueError):
            continue
        label = item.get("label")
        side = item.get("side")
        out.append(
            {
                "label": label if isinstance(label, str) else "",
                "side": side if isinstance(side, str) else None,
                "rect": list(ltrb),
            }
        )
    return out


_LIVE_MOVE_OVERLAY_ACTIONS = frozenset(
    {
        "move_mouse",
        "move_mouse_visual",
        "drag",
        "drag_to",
    }
)
_LIVE_POINTER_OVERLAY_ACTIONS = frozenset(
    {
        *_LIVE_MOVE_OVERLAY_ACTIONS,
        "click",
        "double_click",
        "right_click",
        "hold",
    }
)
_LIVE_OVERLAY_ARG_KEYS = ("target_bbox", "peer_bboxes", "landmarks")


def _with_prior_live_overlay_args(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Carry move_mouse overlay geometry onto later click rows in the same step."""
    enriched: list[dict[str, Any]] = []
    prior: dict[str, Any] = {}
    for operation in operations:
        if not isinstance(operation, dict):
            enriched.append(operation)
            continue
        action = str(operation.get("action") or "")
        args = operation.get("args")
        args_dict = args if isinstance(args, dict) else {}
        if action in _LIVE_MOVE_OVERLAY_ACTIONS and _target_bbox_xywh_from_args(args_dict):
            prior = {
                key: args_dict[key]
                for key in _LIVE_OVERLAY_ARG_KEYS
                if key in args_dict
            }
            enriched.append(operation)
            continue
        if action in _LIVE_POINTER_OVERLAY_ACTIONS and prior:
            merged = dict(args_dict)
            for key, value in prior.items():
                if key not in merged:
                    merged[key] = value
            enriched.append({**operation, "args": merged})
            continue
        enriched.append(operation)
    return enriched


def _overlay_rects_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    target_local: tuple[int, int, int, int] | None,
    landmarks_local: list[dict[str, Any]],
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    *,
    use_end: bool = False,
    as_screen: bool = False,
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Map vision-local overlay geometry into the screenshot pixel space.

    YOLO candidate boxes are monitor-local. Recording ``screenshots/`` frames use
    those local coords as-is. Live eye / full-desktop frames need screen coords
    (``local + monitor_offset``), also used when ``as_screen=True``.
    """
    peers_local = list(peer_rects_local or [])
    use_screen = as_screen
    if not use_screen and screenshot is not None:
        use_screen = "screenshots" not in {part.lower() for part in screenshot.parts}
    if not use_screen:
        return target_local, list(landmarks_local), peers_local
    ox, oy = _monitor_offset_xy(event, use_end=use_end)
    target = (
        _shift_rect_ltrb(target_local, ox, oy) if target_local is not None else None
    )
    return (
        target,
        _shift_landmark_overlays(landmarks_local, ox, oy),
        _shift_peer_rects(peers_local, ox, oy),
    )


def _resolve_recording_click_overlays(
    *,
    recording_root: Path,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    screenshot: Path | None,
    use_end: bool = False,
    as_screen: bool = False,
    nearby_objects: list[Any] | None = None,
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Resolve click-target + peer + landmark overlays for a recording pointer event."""
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import (
        drag_end_vision,
        resolve_click_overlay_geometry,
        vision_from_yolo_ocr,
    )

    kind = str(event.get("kind") or "")
    if kind not in POINTER_EVENT_KINDS:
        return None, [], []
    raw_index = event.get("index")
    if not isinstance(raw_index, int) or raw_index <= 0:
        return None, [], []
    instruction = ""
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str):
            instruction = raw_instruction
    if use_end and kind == "drag":
        vision = drag_end_vision(recording_root, raw_index)
        location = "終點"
    else:
        vision = vision_from_yolo_ocr(recording_root, raw_index, suffix="")
        location = "起點" if kind == "drag" else "附近"
    target_local, landmarks_local, peers_local = resolve_click_overlay_geometry(
        vision,
        instruction,
        location=location,
        nearby_objects=nearby_objects,
    )
    return _overlay_rects_for_screenshot(
        event,
        screenshot,
        target_local,
        landmarks_local,
        peers_local,
        use_end=use_end,
        as_screen=as_screen,
    )


def _local_cursor_for_screenshot(
    event: dict[str, Any] | None,
    screenshot: Path | None,
    *,
    use_end: bool = False,
) -> tuple[int, int] | None:
    """Cursor in the same coordinate space as ``_focus_rect_for_screenshot``."""
    if event is None or screenshot is None:
        return None
    cursor = _cursor_xy_from_event(event)
    if cursor is None:
        return None
    if "screenshots" not in {part.lower() for part in screenshot.parts}:
        return cursor
    offset = event.get("end_monitor_offset") if use_end else event.get("monitor_offset")
    if use_end and not (isinstance(offset, (list, tuple)) and len(offset) == 2):
        offset = event.get("monitor_offset")
    if isinstance(offset, (list, tuple)) and len(offset) == 2:
        try:
            return cursor[0] - int(offset[0]), cursor[1] - int(offset[1])
        except (TypeError, ValueError):
            return cursor
    return cursor


def _render_shot_html(
    label: str,
    screenshot: Path | None,
    run_root: Path,
    *,
    focus_rect_local: tuple[int, int, int, int] | None = None,
    cursor_xy: tuple[int, int] | None = None,
    foreground_rect_local: tuple[int, int, int, int] | None = None,
    target_rect_local: tuple[int, int, int, int] | None = None,
    peer_rects_local: list[tuple[int, int, int, int]] | None = None,
    landmarks: list[dict[str, Any]] | None = None,
) -> str:
    display = _display_screenshot_with_focus_rect(
        screenshot,
        run_root,
        focus_rect=focus_rect_local,
        cursor_xy=cursor_xy,
        foreground_rect=foreground_rect_local,
        target_rect=target_rect_local,
        peer_rects=peer_rects_local,
        landmarks=landmarks,
    )
    src = _relative_img_src(display, run_root)
    if src is None:
        body = '<p class="missing">無螢幕截圖</p>'
    else:
        esc = escape(src, quote=True)
        body = (
            f'<a href="{esc}" target="_blank" rel="noopener">'
            f'<img src="{esc}" alt="{escape(label)}" loading="lazy"></a>'
        )
    return f'<div class="shot"><p class="label">{escape(label)}</p>{body}</div>'


def _normalize_timestamp_key(timestamp: datetime | str | None) -> str | None:
    if timestamp is None:
        return None
    if isinstance(timestamp, datetime):
        return timestamp.isoformat()
    text = str(timestamp).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).isoformat()
    except ValueError:
        return text


def _load_session_report_data(run_root: Path) -> dict[str, Any]:
    report = _load_run_report(run_root)
    if report is not None:
        return report
    from src.common.session_report import build_session_report

    return build_session_report(run_root, session_end_reason="")


def _iter_hand_csv_rows(run_root: Path) -> list[dict[str, str]]:
    hand_csv = _hand_csv_path(run_root)
    if not hand_csv.is_file() or hand_csv.stat().st_size == 0:
        return []

    rows: list[dict[str, str]] = []
    with hand_csv.open(newline="", encoding="utf-8") as handle:
        first_line = handle.readline()
        handle.seek(0)
        has_header = first_line.split(",", 1)[0].strip() == "timestamp"
        reader = (
            csv.DictReader(handle)
            if has_header
            else csv.DictReader(handle, fieldnames=_HAND_CSV_FIELDS)
        )
        for row in reader:
            rows.append({key: (value or "") for key, value in row.items()})
    return rows


def _parse_focus_rect_csv(raw: str | None) -> tuple[int, int, int, int] | None:
    """Parse ``hand.csv`` ``focus_rect_after`` JSON or legacy Python-list text."""
    text = (raw or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return None
    return _parse_focus_rect(parsed)


def _hand_operation_from_row(
    *,
    run_root: Path,
    operation_number: int,
    row: dict[str, str],
) -> dict[str, Any]:
    before = _resolve_run_screenshot(
        row.get("screenshot_before_path") or row.get("screenshot_name"),
        run_root,
    )
    after = _resolve_run_screenshot(row.get("screenshot_after_path"), run_root)
    return {
        "operation_number": operation_number,
        "action": row.get("action") or "",
        "args": _coerce_args(row.get("args")),
        "ok": _parse_csv_bool(row.get("ok")),
        "message": row.get("message") or "",
        "timestamp": row.get("timestamp") or None,
        "before": before,
        "after": after,
        "focus_rect_after": _parse_focus_rect_csv(row.get("focus_rect_after")),
        "foreground_rect_after": _parse_focus_rect_csv(row.get("foreground_rect_after")),
    }


_MISSING = object()


def _step_verify_meta_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Extract expected outcome / verify / status from a step JSON or report step record."""
    meta: dict[str, Any] = {}
    step_timing = payload.get("step_timing")
    timing_source = step_timing if isinstance(step_timing, dict) else {}

    if "expected_outcome" in timing_source:
        expected_outcome = timing_source.get("expected_outcome")
    elif "expected_outcome" in payload:
        expected_outcome = payload.get("expected_outcome")
    else:
        expected_outcome = _MISSING
    if expected_outcome is not _MISSING:
        if isinstance(expected_outcome, str):
            meta["expected_outcome"] = expected_outcome.strip()
        else:
            meta["expected_outcome"] = None

    if "verify" in timing_source:
        verify = timing_source.get("verify")
    elif "verify" in payload:
        verify = payload.get("verify")
    else:
        verify = _MISSING
    if verify is not _MISSING:
        meta["verify"] = verify if isinstance(verify, dict) else None

    status = None
    if isinstance(timing_source.get("status"), str):
        status = timing_source.get("status")
    timing = payload.get("timing")
    if status is None and isinstance(timing, dict) and isinstance(timing.get("status"), str):
        status = timing.get("status")
    if isinstance(status, str) and status.strip():
        meta["status"] = status.strip()

    # Last baseline-match user turn attaches [live, recorded-baseline] images.
    verification = payload.get("verification")
    if isinstance(verification, list):
        for message in reversed(verification):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            images = message.get("images")
            if not isinstance(images, list) or len(images) < 2:
                continue
            live = images[0]
            baseline = images[1]
            if isinstance(live, str) and live.strip():
                meta["verify_live_path"] = live.strip()
            if isinstance(baseline, str) and baseline.strip():
                meta["verify_baseline_path"] = baseline.strip()
            break
    return meta


def _baseline_path_from_group(group: dict[str, Any]) -> str | None:
    """Prefer verify.baseline_after_path, then verification-message baseline image."""
    verify = group.get("verify")
    if isinstance(verify, dict):
        raw = verify.get("baseline_after_path")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    raw = group.get("verify_baseline_path")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _verify_live_path_from_group(group: dict[str, Any]) -> str | None:
    raw = group.get("verify_live_path")
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return None


def _last_after_shot(operations: list[dict[str, Any]]) -> Path | None:
    """Screen after the step's last action that captured one."""
    for operation in reversed(operations):
        after = operation.get("after")
        if isinstance(after, Path):
            return after
    return None


def _last_live_focus_foreground(
    operations: list[dict[str, Any]] | None,
) -> tuple[
    tuple[int, int, int, int] | None,
    tuple[int, int, int, int] | None,
]:
    """Latest live focus / foreground rects captured after a hand action."""
    if not operations:
        return None, None
    for operation in reversed(operations):
        if not isinstance(operation, dict):
            continue
        focus = operation.get("focus_rect_after")
        foreground = operation.get("foreground_rect_after")
        focus_ok = isinstance(focus, tuple) and len(focus) == 4
        foreground_ok = isinstance(foreground, tuple) and len(foreground) == 4
        if focus_ok or foreground_ok:
            return (
                focus if focus_ok else None,
                foreground if foreground_ok else None,
            )
    return None, None


def _resolve_run_recording_dir(run_root: Path, report: dict[str, Any] | None) -> Path | None:
    """Find the recording folder the run replayed, tolerating relocated absolute paths."""
    from src.common.script_helper import is_recording_dir, recording_run_dir

    candidates: list[str] = []
    for payload in (report, _resolve_script_metadata(run_root)):
        if not isinstance(payload, dict):
            continue
        raw = payload.get("script_path")
        if isinstance(raw, str) and raw.strip():
            candidates.append(raw.strip())
    for raw in candidates:
        recording = recording_run_dir(Path(raw))
        if recording is not None:
            return recording
        name = Path(raw).name
        if not name:
            continue
        for recordings_root in _recording_roots_for_remap(run_root):
            mapped = recordings_root / name
            if is_recording_dir(mapped):
                return mapped
    return None


def _ordered_step_goals(groups: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """First goal seen for each script step index, in execution order (retries collapse)."""
    ordered: list[tuple[int, str]] = []
    seen: set[int] = set()
    for group in groups:
        step_index = group.get("script_step_index")
        goal = group.get("goal")
        if not isinstance(step_index, int) or step_index in seen:
            continue
        seen.add(step_index)
        ordered.append((step_index, goal.strip() if isinstance(goal, str) else ""))
    return ordered


def _recording_baselines_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, str]:
    """Recorded after-screenshots per script step index, for report-only comparison.

    Independent of the per-step verification checkbox, so the report can show the recorded
    baseline next to the live screen even when vision verification was skipped. Steps are
    matched to recording lines by goal text, which keeps old runs aligned after the script
    gained or lost a step.
    """
    recording = _resolve_run_recording_dir(run_root, report)
    if recording is None:
        return {}
    from src.common.script_helper import (
        collect_recording_baseline_after_paths,
        collect_recording_instructions,
    )

    try:
        instructions, _ = collect_recording_instructions(recording)
        baselines = collect_recording_baseline_after_paths(recording, include_disabled=True)
    except (OSError, ValueError):
        return {}
    if len(instructions) != len(baselines):
        return {}
    step_goals = _ordered_step_goals(groups)
    matcher = SequenceMatcher(
        a=[goal for _, goal in step_goals],
        b=[instruction.strip() for instruction in instructions],
        autojunk=False,
    )
    resolved: dict[int, str] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            step_index = step_goals[block.a + offset][0]
            baseline = baselines[block.b + offset]
            if step_index not in resolved and isinstance(baseline, str) and baseline.strip():
                resolved[step_index] = baseline.strip()
    return resolved


def _recording_baseline_for_group(group: dict[str, Any], baselines: dict[int, str]) -> str | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    return baselines.get(step_index)


def _recording_edit_targets_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Recording event per script step, so a replay report can edit that event.

    Matched the same way as recorded after-screenshots: goal text against the
    recording instruction, so a shifted script does not attach the wrong event.
    Retries share one script step index and therefore the same recording event.
    """
    recording = _resolve_run_recording_dir(run_root, report)
    if recording is None:
        return {}
    from src.common.script_helper import _iter_recording_instructions

    try:
        rows = _iter_recording_instructions(recording)
        events = _load_recording_events(recording)
    except (OSError, ValueError):
        return {}
    if not rows:
        return {}
    events_by_index: dict[int, dict[str, Any]] = {}
    next_by_index: dict[int, dict[str, Any] | None] = {}
    for position, event in enumerate(events):
        raw_index = event.get("index")
        if not isinstance(raw_index, int):
            continue
        events_by_index[raw_index] = event
        next_by_index[raw_index] = events[position + 1] if position + 1 < len(events) else None
    step_goals = _ordered_step_goals(groups)
    matcher = SequenceMatcher(
        a=[goal for _, goal in step_goals],
        b=[instruction for _index, instruction, _analysis in rows],
        autojunk=False,
    )
    resolved: dict[int, dict[str, Any]] = {}
    for block in matcher.get_matching_blocks():
        for offset in range(block.size):
            step_index = step_goals[block.a + offset][0]
            event_index, _instruction, analysis = rows[block.b + offset]
            if step_index in resolved or not isinstance(analysis, dict):
                continue
            event = events_by_index.get(event_index)
            if not isinstance(event, dict):
                continue
            resolved[step_index] = {
                "recording": recording,
                "event": event,
                "next_event": next_by_index.get(event_index),
                "analysis": analysis,
            }
    return resolved


def _recording_analyses_by_step(
    run_root: Path,
    report: dict[str, Any] | None,
    groups: list[dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    """Recording analysis per script step, including every verify condition.

    Matched the same way as recorded after-screenshots: goal text against the
    recording instruction, so a shifted script does not attach the wrong checks.
    """
    return {
        step_index: target["analysis"]
        for step_index, target in _recording_edit_targets_by_step(
            run_root,
            report,
            groups,
        ).items()
        if isinstance(target.get("analysis"), dict)
    }


def _recording_target_for_group(
    group: dict[str, Any],
    targets: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    target = targets.get(step_index)
    return target if isinstance(target, dict) else None


def _recording_analysis_for_group(
    group: dict[str, Any],
    analyses: dict[int, dict[str, Any]],
) -> dict[str, Any] | None:
    step_index = group.get("script_step_index")
    if not isinstance(step_index, int):
        return None
    analysis = analyses.get(step_index)
    return analysis if isinstance(analysis, dict) else None


def _load_step_verify_meta(run_root: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Load verification metadata from ``steps/*.json`` (source of truth for debugging)."""
    steps_dir = run_root / "steps"
    if not steps_dir.is_dir():
        return {}
    one_based = step_filenames_are_one_based(steps_dir)
    loaded: dict[tuple[int, int], dict[str, Any]] = {}
    for path in sorted(steps_dir.glob("*.json")):
        key = parse_step_artifact_stem(path.stem, one_based=one_based)
        if key is None:
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        if isinstance(payload, dict):
            loaded[key] = _step_verify_meta_from_payload(payload)
    return loaded


def _load_instruction_groups(run_root: Path) -> list[dict[str, Any]]:
    hand_rows = _iter_hand_csv_rows(run_root)
    if not hand_rows:
        return []

    report = _load_session_report_data(run_root)
    steps = report.get("steps") if isinstance(report.get("steps"), list) else []
    tool_results = (
        report.get("tool_results") if isinstance(report.get("tool_results"), list) else []
    )
    step_file_meta = _load_step_verify_meta(run_root)

    order: list[tuple[int, int]] = []
    goals: dict[tuple[int, int], str] = {}
    verify_meta: dict[tuple[int, int], dict[str, Any]] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        transcript_counter = step.get("transcript_counter")
        script_step_index = step.get("script_step_index")
        if not isinstance(transcript_counter, int) or not isinstance(script_step_index, int):
            continue
        key = (transcript_counter, script_step_index)
        if key not in goals:
            order.append(key)
        goal = step.get("goal")
        if isinstance(goal, str) and goal.strip():
            goals[key] = goal.strip()
        report_meta = _step_verify_meta_from_payload(step)
        file_meta = step_file_meta.get(key, {})
        # Prefer step JSON (always current) over an older report.json.
        verify_meta[key] = {**report_meta, **file_meta} if file_meta else report_meta

    for key, file_meta in step_file_meta.items():
        if key not in verify_meta:
            verify_meta[key] = file_meta

    operations = [
        _hand_operation_from_row(run_root=run_root, operation_number=index, row=row)
        for index, row in enumerate(hand_rows, start=1)
    ]

    if not order:
        return [{"goal": _FALLBACK_GOAL, "operations": operations}]

    groups: dict[tuple[int, int], list[dict[str, Any]]] = {key: [] for key in order}
    ungrouped: list[dict[str, Any]] = []

    tool_key_by_timestamp: dict[str, tuple[int, int]] = {}
    for tool in tool_results:
        if not isinstance(tool, dict):
            continue
        transcript_counter = tool.get("transcript_counter")
        script_step_index = tool.get("script_step_index")
        timestamp_key = _normalize_timestamp_key(tool.get("timestamp_utc"))
        if (
            isinstance(transcript_counter, int)
            and isinstance(script_step_index, int)
            and timestamp_key is not None
        ):
            tool_key_by_timestamp[timestamp_key] = (transcript_counter, script_step_index)

    for operation in operations:
        timestamp_key = _normalize_timestamp_key(operation.get("timestamp"))
        key = tool_key_by_timestamp.get(timestamp_key or "")
        if key is not None and key in groups:
            groups[key].append(operation)
        else:
            ungrouped.append(operation)

    grouped: list[dict[str, Any]] = []
    for key in order:
        goal = goals.get(key) or f"指令 {key[0] + 1}"
        entry: dict[str, Any] = {"goal": goal, "operations": groups[key]}
        entry.update(verify_meta.get(key, {}))
        entry["script_step_index"] = key[1]
        grouped.append(entry)

    if ungrouped:
        grouped.append({"goal": _UNGROUPED_GOAL, "operations": ungrouped})

    return grouped


def _session_click_overlays_for_operation(
    *,
    operation: dict[str, Any],
) -> tuple[
    tuple[int, int, int, int] | None,
    list[dict[str, Any]],
    list[tuple[int, int, int, int]],
]:
    """Resolve target / landmark / peer overlays from live hand-operation args."""
    from src.recorder.vision_context import bbox_xywh_to_ltrb

    args = operation.get("args")
    target: tuple[int, int, int, int] | None = None
    bbox = _target_bbox_xywh_from_args(args)
    if bbox is not None:
        target = bbox_xywh_to_ltrb(bbox)
    landmarks = _landmarks_from_args(args)
    peers = [
        bbox_xywh_to_ltrb(peer)
        for peer in _peer_bboxes_xywh_from_args(args)
    ]
    return target, landmarks, peers


def _render_hand_operation_html(
    *,
    run_root: Path,
    operation: dict[str, Any],
) -> str:
    action = operation["action"]
    args = operation["args"]
    ok = operation["ok"]
    message = operation["message"]
    timestamp = operation["timestamp"]
    before = operation["before"]
    after = operation["after"]
    operation_number = operation["operation_number"]

    status_class = "ok" if ok else "fail"
    status_label = escape(_status_text(ok))
    action_label = escape(f"{_HAND_OP_PREFIX}{operation_number}：{action}")
    time_text = escape(_timestamp_text(timestamp)) or "—"
    message_text = escape(message or "（無）")
    instruction_meta = _render_instruction_meta_html(_instruction_meta_pairs(args))
    replay_paths = _replay_paths_for_operation(operation)
    path_meta = (
        f"<dt>路徑</dt><dd>{escape('、'.join(replay_paths))}</dd>"
        if replay_paths
        else ""
    )

    live_after_focus = operation.get("focus_rect_after")
    if not (isinstance(live_after_focus, tuple) and len(live_after_focus) == 4):
        live_after_focus = None
    live_after_foreground = operation.get("foreground_rect_after")
    if not (isinstance(live_after_foreground, tuple) and len(live_after_foreground) == 4):
        live_after_foreground = None
    live_cursor = _cursor_xy_from_args(args)
    show_click_overlay = action in _LIVE_POINTER_OVERLAY_ACTIONS
    before_target = after_target = None
    before_landmarks: list[dict[str, Any]] = []
    after_landmarks: list[dict[str, Any]] = []
    before_peers: list[tuple[int, int, int, int]] = []
    after_peers: list[tuple[int, int, int, int]] = []
    if show_click_overlay:
        before_target, before_landmarks, before_peers = (
            _session_click_overlays_for_operation(operation=operation)
        )
        # Keep the same geometric overlay on the after frame for context.
        after_target, after_landmarks, after_peers = (
            before_target,
            before_landmarks,
            before_peers,
        )
    shots = _render_shot_html(
        "動作前截圖",
        before,
        run_root,
        cursor_xy=live_cursor,
        target_rect_local=before_target,
        peer_rects_local=before_peers,
        landmarks=before_landmarks,
    ) + _render_shot_html(
        "動作後截圖",
        after,
        run_root,
        focus_rect_local=live_after_focus,
        cursor_xy=None if live_after_focus is not None else live_cursor,
        foreground_rect_local=live_after_foreground,
        target_rect_local=after_target,
        peer_rects_local=after_peers,
        landmarks=after_landmarks,
    )

    return (
        f'<li class="hand-op">'
        f'<div class="hand-op-title">'
        f'<span class="hand-op-action">{action_label}</span>'
        f'<span class="badge {status_class}">{status_label}</span>'
        f"</div>"
        f'<div class="meta"><dl>'
        f"{instruction_meta}"
        f"{path_meta}"
        f"<dt>狀態</dt><dd><span class=\"badge {status_class}\">{status_label}</span></dd>"
        f"<dt>時間</dt><dd>{time_text}</dd>"
        f"<dt>訊息</dt><dd>{message_text}</dd>"
        f"</dl></div>"
        f"{_render_args_html(_args_without_instructions(args))}"
        f'<div class="shots">{shots}</div>'
        f"</li>"
    )


def _verify_badge_class(
    *,
    verify: dict[str, Any] | None,
    status: str | None,
    has_failure: bool,
) -> str:
    if isinstance(verify, dict):
        if verify.get("accomplished") is True or verify.get("branch") == "advance":
            return "ok"
        if verify.get("accomplished") is False or verify.get("branch") in {
            "retry",
            "goto",
            "skip",
            "abort",
            "smart",
            "stop",
            "replan",
            "backtrack",
        }:
            return "fail"
    if isinstance(status, str):
        normalized = status.strip().lower()
        if normalized in {"completed", "success", "ok"}:
            return "ok"
        if normalized in {"failed", "verify_failed", "error"}:
            return "fail"
    return "fail" if has_failure else "neutral"


def _render_verify_panel_html(
    *,
    run_root: Path,
    verify: Any = None,
    status: Any = None,
    verify_live_path: str | None = None,
    baseline_after_path: str | None = None,
    live_fallback_shot: Path | None = None,
    live_focus_rect: tuple[int, int, int, int] | None = None,
    live_foreground_rect: tuple[int, int, int, int] | None = None,
    recording_event: dict[str, Any] | None = None,
) -> str:
    """Render verifier decision for a scripted instruction group."""
    has_verify = isinstance(verify, dict)
    has_status = isinstance(status, str) and bool(status.strip())
    live_shot = _resolve_run_screenshot(verify_live_path, run_root)
    live_label = "驗證時截圖（即時）"
    baseline_shot = _resolve_baseline_screenshot(baseline_after_path, run_root)
    if live_shot is None and baseline_shot is not None and live_fallback_shot is not None:
        # Verification may be off for the step; the last action's after shot is the live screen.
        live_shot = live_fallback_shot
        live_label = "執行後截圖（即時）"
    has_shots = live_shot is not None or baseline_shot is not None
    if not has_verify and not has_status and not has_shots:
        return ""

    rows: list[str] = []
    if has_status:
        rows.append(f"<dt>Status</dt><dd>{escape(status.strip())}</dd>")

    if has_verify:
        accomplished = verify.get("accomplished")
        if accomplished is True:
            accomplished_text = "true"
        elif accomplished is False:
            accomplished_text = "false"
        else:
            accomplished_text = "—"
        rows.append(f"<dt>Accomplished</dt><dd>{escape(accomplished_text)}</dd>")
        branch = verify.get("branch")
        rows.append(f"<dt>Branch</dt><dd>{escape(str(branch) if branch is not None else '—')}</dd>")
        target_step = verify.get("target_step")
        if target_step is not None:
            rows.append(f"<dt>Target step</dt><dd>{escape(str(target_step))}</dd>")
        if "clearly_unmet" in verify:
            clearly = verify.get("clearly_unmet")
            if clearly is True:
                clearly_text = "true"
            elif clearly is False:
                clearly_text = "false"
            else:
                clearly_text = "—"
            rows.append(f"<dt>Clearly unmet</dt><dd>{escape(clearly_text)}</dd>")
        reason = verify.get("reason") or verify.get("outcome")
        rows.append(f"<dt>Reason</dt><dd>{escape(str(reason) if reason else '—')}</dd>")
        updated_state = verify.get("updated_state")
        if isinstance(updated_state, str) and updated_state.strip():
            rows.append(f"<dt>Updated state</dt><dd>{escape(updated_state.strip())}</dd>")

    meta_html = f'<div class="meta"><dl>{"".join(rows)}</dl></div>' if rows else ""
    shots_html = ""
    if has_shots:
        shot_parts: list[str] = []
        if live_shot is not None or verify_live_path:
            shot_parts.append(
                _render_shot_html(
                    live_label,
                    live_shot,
                    run_root,
                    focus_rect_local=live_focus_rect,
                    foreground_rect_local=live_foreground_rect,
                )
            )
        if baseline_shot is not None or baseline_after_path:
            baseline_focus = _focus_rect_for_screenshot(
                recording_event, baseline_shot, use_end=True
            )
            baseline_foreground = _foreground_rect_for_screenshot(
                recording_event,
                baseline_shot,
                after=True,
                use_end=True,
                run_root=run_root,
            )
            baseline_cursor = _local_cursor_for_screenshot(
                recording_event, baseline_shot, use_end=True
            )
            shot_parts.append(
                _render_shot_html(
                    "錄製基準截圖（after）",
                    baseline_shot,
                    run_root,
                    focus_rect_local=baseline_focus,
                    cursor_xy=baseline_cursor,
                    foreground_rect_local=baseline_foreground,
                )
            )
        shots_html = f'<div class="shots">{"".join(shot_parts)}</div>'

    return (
        f'<div class="session-verify">'
        f'<div class="session-verify-title">驗證結果</div>'
        f"{meta_html}"
        f"{shots_html}"
        f"</div>"
    )


_REPLAY_VISION_LABELS = {"uia": "UIA", "yolo_ocr": "YOLO+OCR"}


def _replay_vision_label(timing: Any) -> str | None:
    """Label for a live pointer resolve. ``None`` when the tool did not record one.

    ``uia_*`` variants (subtarget / constellation) count as UIA — same rule as
    the amber replay badge.
    """
    if not isinstance(timing, dict):
        return None
    key = str(timing.get("vision_path") or "").strip().lower()
    if key == "yolo_ocr":
        return "YOLO+OCR"
    if key == "uia" or key.startswith("uia_"):
        return "UIA"
    return _REPLAY_VISION_LABELS.get(key) or None


def _replay_paths_for_operation(operation: dict[str, Any]) -> list[str]:
    """Vision path that actually resolved a successful move or drag."""
    if not operation.get("ok"):
        return []
    args = operation.get("args")
    if not isinstance(args, dict):
        return []
    direct = _replay_vision_label(args.get("timing"))
    if direct:
        return [direct]
    labels: list[str] = []
    for key, prefix in (("start_target", "起點 "), ("destination_target", "終點 ")):
        target = args.get(key)
        if not isinstance(target, dict):
            continue
        label = _replay_vision_label(target.get("timing"))
        if label:
            labels.append(f"{prefix}{label}")
    return labels


def _replay_vision_summary_badges(operations: list[dict[str, Any]]) -> str:
    """Step-summary badges for the path that succeeded during replay."""
    seen: list[str] = []
    for operation in operations:
        for label in _replay_paths_for_operation(operation):
            text = f"回放 {label}"
            if text not in seen:
                seen.append(text)
    return "".join(
        f'<span class="badge neutral">{escape(text)}</span>' for text in seen
    )


def _vision_mode_summary_badges(recording_target: dict[str, Any] | None) -> str:
    """Show the recording vision path, and why a side stayed YOLO+OCR."""
    if not isinstance(recording_target, dict):
        return ""
    recording = recording_target.get("recording")
    event = recording_target.get("event")
    if not isinstance(recording, Path) or not isinstance(event, dict):
        return ""
    raw_index = event.get("index")
    if not isinstance(raw_index, int):
        return ""
    from src.recorder.vision_context import load_yolo_ocr_payload

    def one(suffix: str, prefix: str) -> str:
        payload = load_yolo_ocr_payload(recording, raw_index, suffix=suffix)
        if not isinstance(payload, dict):
            return ""
        path = payload.get("vision_path")
        if path == "uia":
            mode = "UIA"
        elif path == "yolo_ocr":
            mode = "YOLO+OCR"
        else:
            return ""
        text = f"{prefix}{mode}"
        reason = payload.get("vision_path_reason")
        if isinstance(reason, str) and reason.strip():
            text = f"{text}：{reason.strip()}"
        return f'<span class="badge neutral">{escape(text)}</span>'

    if event.get("kind") == "drag":
        return one("", "起點 ") + one("_end", "終點 ")
    return one("", "")


def _render_instruction_summary_html(
    *,
    controls: str,
    step_label: str,
    title: str,
    text_extra: str = "",
    badges: str = "",
    actions: str = "",
) -> str:
    """Collapsed-step header: controls/badges on row 1, instruction text below."""
    badges_html = (
        f'<span class="instruction-badges">{badges}</span>' if badges else ""
    )
    actions_html = (
        f'<span class="instruction-summary-actions">{actions}</span>' if actions else ""
    )
    return (
        "<summary>"
        '<div class="instruction-summary-main">'
        '<div class="instruction-summary-top">'
        f"{controls}"
        f"{badges_html}"
        f"{actions_html}"
        "</div>"
        '<span class="instruction-summary-text">'
        '<span class="instruction-summary-line">'
        f'<span class="instruction-number">{step_label}</span>'
        f'<span class="instruction-title">{title}</span>'
        "</span>"
        f"{text_extra}"
        "</span>"
        "</div>"
        "</summary>"
    )


def _render_instruction_group_html(
    *,
    run_root: Path,
    goal: str,
    operations: list[dict[str, Any]],
    step_number: int,
    expected_outcome: Any = None,
    verify: Any = None,
    status: Any = None,
    verify_live_path: str | None = None,
    baseline_after_path: str | None = None,
    recording_analysis: dict[str, Any] | None = None,
    recording_target: dict[str, Any] | None = None,
) -> str:
    operation_count = len(operations)
    count_label = escape(f"{operation_count} 個動作")
    has_failure = any(not operation.get("ok", False) for operation in operations)
    verify_dict = verify if isinstance(verify, dict) else None
    status_text = status.strip() if isinstance(status, str) else None
    summary_badge_class = _verify_badge_class(
        verify=verify_dict,
        status=status_text,
        has_failure=has_failure,
    )
    step_label = escape(f"{step_number}.")
    has_expected = isinstance(expected_outcome, str) and bool(expected_outcome.strip())

    if isinstance(verify_dict, dict) and verify_dict.get("branch"):
        primary_badge = escape(str(verify_dict.get("branch")))
    elif status_text:
        primary_badge = escape(status_text)
    else:
        primary_badge = count_label

    badges = f'<span class="badge {summary_badge_class}">{primary_badge}</span>'
    if primary_badge != count_label:
        badges += f'<span class="badge neutral">{count_label}</span>'

    if has_expected:
        expected_summary = (
            f'<span class="instruction-expected">'
            f"預期結果：{escape(expected_outcome.strip())}"
            f"</span>"
        )
    else:
        expected_summary = ""

    recording_event = (
        recording_target.get("event")
        if isinstance(recording_target, dict)
        and isinstance(recording_target.get("event"), dict)
        else None
    )
    if operations:
        live_ops = _with_prior_live_overlay_args(operations)
        items = "".join(
            _render_hand_operation_html(
                run_root=run_root,
                operation=operation,
            )
            for operation in live_ops
        )
        body = f'<ul class="hand-ops">{items}</ul>'
    else:
        body = '<p class="args-empty" style="padding: 1rem 1.5rem;">（無手部動作）</p>'

    if baseline_after_path is None and isinstance(verify_dict, dict):
        raw_baseline = verify_dict.get("baseline_after_path")
        if isinstance(raw_baseline, str) and raw_baseline.strip():
            baseline_after_path = raw_baseline.strip()

    live_verify_focus, live_verify_foreground = _last_live_focus_foreground(operations)
    verify_panel = _render_verify_panel_html(
        run_root=run_root,
        verify=verify,
        status=status,
        verify_live_path=verify_live_path,
        baseline_after_path=baseline_after_path,
        live_fallback_shot=_last_after_shot(operations),
        live_focus_rect=live_verify_focus,
        live_foreground_rect=live_verify_foreground,
        recording_event=recording_event,
    )
    editor = (
        _editor_for_recording_target(
            recording_target,
            verify=verify,
            status=status,
        )
        if isinstance(recording_target, dict)
        else None
    )
    if editor is not None:
        conditions_panel = ""
        verify_miss = editor.get("miss_summary") or ""
    else:
        conditions_panel, verify_miss = _render_session_verify_conditions_html(
            recording_analysis,
            verify=verify,
            status=status,
        )
    miss_summary = (
        f'<span class="instruction-verify-miss">{escape(verify_miss)}</span>'
        if verify_miss
        else ""
    )

    edit_attrs = ""
    verify_label = ""
    recording_badges = ""
    summary_actions = ""
    editor_panels = ""
    collapse_html = ""
    title_text = goal
    if editor is not None and isinstance(recording_target, dict):
        analysis = recording_target.get("analysis")
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str) and raw_instruction.strip():
                title_text = raw_instruction.strip()
        event = recording_target.get("event")
        recording = recording_target.get("recording")
        raw_index = event.get("index") if isinstance(event, dict) else None
        event_index = raw_index if isinstance(raw_index, int) else 0
        run_id = recording.name if isinstance(recording, Path) else ""
        kind = editor.get("kind") or ""
        edit_attrs = (
            f' data-run-id="{escape(run_id, quote=True)}"'
            f' data-event-index="{event_index}"'
            f' data-kind="{escape(kind, quote=True)}"'
        )
        click_count = event.get("click_count") if isinstance(event, dict) else None
        verify_label = editor["verify_label"]
        recording_badges = (
            f'<span class="badge neutral">{escape(_recording_kind_label(kind, click_count))}</span>'
            f'{editor["tool_cache_badge"]}'
        )
        summary_actions = (
            f'{editor["copy_button_html"]}'
            f'{editor["add_wait_html"]}'
            f'{editor["add_button_html"]}'
            f'{editor["delete_button_html"]}'
        )
        editor_panels = editor["panels_html"]
        collapse_html = (
            '<div class="collapse-row">'
            '<button type="button" class="collapse-instruction" '
            'title="收合" aria-label="收合">▲</button>'
            "</div>"
        )

    vision_badges = _vision_mode_summary_badges(recording_target)
    vision_badges += _replay_vision_summary_badges(operations)

    twin_summary = ""
    if editor is not None:
        twin_summary = editor.get("twin_summary") or ""
    if not twin_summary:
        twin_analysis = None
        if isinstance(recording_target, dict) and isinstance(
            recording_target.get("analysis"), dict
        ):
            twin_analysis = recording_target.get("analysis")
        elif isinstance(recording_analysis, dict):
            twin_analysis = recording_analysis
        twin_summary = _yolo_ocr_twin_summary_html(
            _yolo_ocr_twin_instruction(twin_analysis, primary=title_text)
        )

    summary = _render_instruction_summary_html(
        controls=verify_label,
        step_label=step_label,
        title=escape(title_text),
        text_extra=f"{twin_summary}{expected_summary}{miss_summary}",
        badges=f"{badges}{recording_badges}{vision_badges}",
        actions=summary_actions,
    )
    return (
        f'<details class="instruction-group" id="step-{step_number}"{edit_attrs}>'
        f"{summary}"
        f"{verify_panel}"
        f"{conditions_panel}"
        f"{editor_panels}"
        f"{body}"
        f"{collapse_html}"
        f"</details>"
    )


def _format_duration_seconds(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    seconds = max(0.0, float(value))
    if seconds >= 60:
        minutes = int(seconds // 60)
        rem = seconds - minutes * 60
        return f"{minutes}m {rem:.0f}s"
    return f"{seconds:.1f}s"


def _load_run_report(run_root: Path) -> dict[str, Any] | None:
    path = run_root / "report.json"
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _reason_badge_class(reason: str, *, has_failures: bool) -> str:
    if has_failures:
        return "fail"
    normalized = reason.strip().lower()
    if normalized in {"completed", "success", "ok"}:
        return "ok"
    if normalized:
        return "neutral"
    return "neutral"


def _resolve_index_script_name(run_root: Path, report: dict[str, Any] | None) -> str:
    """Prefer the saved instruction/script filename, then smart goal text, then folder name.

    Queue ``run.log`` markers win over ``report.json``: async queue report writes can
    bake the *next* script's ``CUA_SCRIPT_PATH`` into the previous report.
    """

    def _filename_from(payload: dict[str, Any] | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        path = payload.get("script_path")
        if isinstance(path, str) and path.strip():
            return script_display_name(Path(path.strip()))
        name = payload.get("script_name")
        if isinstance(name, str) and name.strip() and name.strip() != "智能模式":
            return name.strip()
        return None

    def _smart_goal_from(payload: dict[str, Any] | None) -> str | None:
        if not isinstance(payload, dict):
            return None
        goal = payload.get("smart_goal")
        if isinstance(goal, str) and goal.strip():
            return goal.strip()
        return None

    queue_name = _queue_script_name_from_run_log(run_root)
    if queue_name:
        return queue_name

    filename = _filename_from(report)
    if filename:
        return filename
    goal = _smart_goal_from(report)
    if goal:
        return goal
    if isinstance(report, dict):
        name = report.get("script_name")
        if isinstance(name, str) and name.strip():
            return name.strip()

    meta = _resolve_script_metadata(run_root)
    filename = _filename_from(meta)
    if filename:
        return filename
    goal = _smart_goal_from(meta)
    if goal:
        return goal
    if meta.get("script_name"):
        return meta["script_name"]

    return run_root.name


def _resolve_index_run_datetime(run_root: Path, report: dict[str, Any] | None) -> str:
    if isinstance(report, dict):
        for key in ("started_at_utc", "generated_at_utc"):
            value = report.get(key)
            if isinstance(value, str) and value.strip():
                formatted = _timestamp_text(value)
                if formatted:
                    return formatted
        steps = report.get("steps")
        if isinstance(steps, list):
            started = _resolve_started_at_utc(run_root, steps)
            if started:
                formatted = _timestamp_text(started)
                if formatted:
                    return formatted

    started = _resolve_started_at_utc(run_root, [])
    if started:
        formatted = _timestamp_text(started)
        if formatted:
            return formatted

    match = _RUN_FOLDER_TS_RE.match(run_root.name)
    if match is not None:
        date_part, time_part = match.groups()
        try:
            dt = datetime.strptime(f"{date_part}{time_part}", "%Y%m%d%H%M%S").replace(
                tzinfo=timezone.utc
            )
            formatted = _timestamp_text(dt)
            if formatted:
                return formatted
        except ValueError:
            pass

    return "—"


def _sort_attr(value: Any) -> str:
    """Render a ``data-sort`` attribute for client-side table sorting."""
    if value is None:
        return ' data-sort=""'
    if isinstance(value, float):
        text = f"{value:.6f}".rstrip("0").rstrip(".")
    else:
        text = str(value)
    return f' data-sort="{escape(text, quote=True)}"'


def _render_index_row(run_root: Path) -> str:
    run_id = run_root.name
    href = escape(f"{quote(run_id, safe='')}/{_HTML_NAME}", quote=True)
    report = _load_run_report(run_root)
    script_name_raw = _resolve_index_script_name(run_root, report)
    script_name = escape(script_name_raw)
    run_time_raw = _resolve_index_run_datetime(run_root, report)
    run_time = escape(run_time_raw)
    run_id_title = escape(run_id, quote=True)
    summary = report.get("summary") if isinstance(report, dict) else None
    if not isinstance(summary, dict):
        summary = {}

    reason = ""
    if isinstance(report, dict):
        raw_reason = report.get("session_end_reason")
        if isinstance(raw_reason, str):
            reason = raw_reason.strip()

    step_count = summary.get("step_count")
    tool_count = summary.get("tool_call_count")
    failed_steps = summary.get("failed_step_count")
    failed_tools = summary.get("failed_tool_count")
    duration_raw = summary.get("total_duration_seconds")
    duration = _format_duration_seconds(duration_raw)

    failed_step_n = failed_steps if isinstance(failed_steps, int) else 0
    failed_tool_n = failed_tools if isinstance(failed_tools, int) else 0
    has_failures = failed_step_n > 0 or failed_tool_n > 0

    reason_label = escape(reason) if reason else "—"
    reason_class = _reason_badge_class(reason, has_failures=has_failures)
    reason_html = (
        f'<span class="badge {reason_class}">{reason_label}</span>'
        if reason
        else "—"
    )

    def _count_text(value: Any) -> str:
        return escape(str(value)) if isinstance(value, int) else "—"

    duration_sort = (
        float(duration_raw) if isinstance(duration_raw, (int, float)) else None
    )

    script_label = escape(script_name_raw, quote=True)
    return (
        "<tr>"
        f'<td class="select-col" data-label="選取" data-sort="">'
        f'<input type="checkbox" class="select-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'aria-label="選取報告 {run_id_title}"></td>'
        f'<td data-label="執行"{_sort_attr(script_name_raw)}>'
        f'<a href="{href}" title="{run_id_title}">{script_name}</a></td>'
        f'<td data-label="時間"{_sort_attr(run_time_raw)}>{run_time}</td>'
        f'<td data-label="結束原因"{_sort_attr(reason or "")}>{reason_html}</td>'
        f'<td data-label="步驟"{_sort_attr(step_count if isinstance(step_count, int) else None)}>'
        f"{_count_text(step_count)}</td>"
        f'<td data-label="工具"{_sort_attr(tool_count if isinstance(tool_count, int) else None)}>'
        f"{_count_text(tool_count)}</td>"
        f'<td data-label="失敗步驟"'
        f'{_sort_attr(failed_steps if isinstance(failed_steps, int) else None)}>'
        f"{_count_text(failed_steps)}</td>"
        f'<td data-label="失敗工具"'
        f'{_sort_attr(failed_tools if isinstance(failed_tools, int) else None)}>'
        f"{_count_text(failed_tools)}</td>"
        f'<td data-label="耗時"{_sort_attr(duration_sort)}>{escape(duration)}</td>'
        f'<td data-label="操作" class="actions" data-sort="">'
        f'<button type="button" class="bug-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'title="回報 bug" '
        f'aria-label="回報 bug {run_id_title}">🐛</button>'
        f'<button type="button" class="delete-run" data-run-id="{run_id_title}" '
        f'data-run-label="{script_label}" '
        f'title="刪除報告" aria-label="刪除報告 {run_id_title}">🗑</button></td>'
        "</tr>"
    )


def _iter_html_run_dirs(runs_root: Path, *, smart: bool) -> list[Path]:
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if not child.is_dir() or _is_recording_run_dir(child):
            continue
        if _is_smart_run_dir(child) != smart:
            continue
        if (child / _HTML_NAME).is_file():
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _iter_report_run_dirs(runs_root: Path) -> list[Path]:
    return _iter_html_run_dirs(runs_root, smart=False)


def _iter_smart_report_run_dirs(runs_root: Path) -> list[Path]:
    return _iter_html_run_dirs(runs_root, smart=True)


def _is_recording_run_dir(run_root: Path) -> bool:
    """Recording folders: finished ones have ``session.json``; aborted starts keep ``events/``."""
    root = Path(run_root)
    return (root / "session.json").is_file() or (root / "events").is_dir()


def _is_smart_run_dir(run_root: Path) -> bool:
    if run_root.name.startswith("smart_"):
        return True
    if (run_root / "smart_state.json").is_file():
        return True
    report = _load_run_report(run_root)
    if not isinstance(report, dict):
        return False
    if report.get("run_mode") == "smart":
        return True
    if isinstance(report.get("smart_cycles"), list):
        return True
    goal = report.get("smart_goal")
    return isinstance(goal, str) and bool(goal.strip())


def _iter_recording_source_dirs(runs_root: Path) -> list[Path]:
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if child.is_dir() and _is_recording_run_dir(child) and (child / "session.json").is_file():
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _iter_recording_report_dirs(runs_root: Path) -> list[Path]:
    """List recording folders for the index, including incomplete/aborted shells.

    Finished recordings usually have ``recording_steps.html``. Aborted starts may
    only have ``events/`` (and optionally ``session.json``); still list them so
    the index delete control can remove the leftover folder.
    """
    if not runs_root.is_dir():
        return []
    found: list[Path] = []
    for child in runs_root.iterdir():
        if child.is_dir() and _is_recording_run_dir(child):
            found.append(child)
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _primary_runs_index_root(reports_dir: Path) -> Path | None:
    """Primary runs dir when ``reports_dir`` is a recordings dir served beside it.

    A recordings dir holds no run reports, so an ``index.html`` written there has
    empty 執行報告 / 智能模式 tabs. When both dirs share a parent that parent is the
    HTTP document root (see ``reports_serve_root``), so the primary runs index is
    reachable from recordings pages and is used instead.
    """
    try:
        from src.common.settings import resolve_recordings_dir, resolve_runs_dir

        runs = resolve_runs_dir()
        recordings = resolve_recordings_dir()
    except Exception:
        return None
    if runs == recordings or runs.parent != recordings.parent:
        return None
    if Path(reports_dir).resolve() != recordings:
        return None
    return runs


def _reports_index_href(run_root: Path, *, fragment: str = "") -> str:
    """Link from a report page to the index that actually lists every report."""
    run_root = Path(run_root).resolve()
    index_dir = _primary_runs_index_root(run_root.parent) or run_root.parent
    href = _href_relative_to_index(runs_index_html_path(index_dir), run_root)
    return f"{href}{fragment}"


def _default_recordings_root_for_index(runs_root: Path) -> Path:
    """When indexing the primary runs dir, also include the configured recordings dir."""
    try:
        from src.common.settings import resolve_recordings_dir, resolve_runs_dir

        if Path(runs_root).resolve() == resolve_runs_dir():
            return resolve_recordings_dir()
    except Exception:
        pass
    return Path(runs_root)


def _merge_recording_report_dirs(
    runs_root: Path, recordings_root: Path
) -> list[Path]:
    by_name: dict[str, Path] = {}
    for root in (Path(runs_root), Path(recordings_root)):
        for child in _iter_recording_report_dirs(root):
            # Prefer the dedicated recordings folder when names collide.
            if child.name not in by_name or root.resolve() == Path(recordings_root).resolve():
                by_name[child.name] = child
    found = list(by_name.values())
    found.sort(key=lambda path: (path.name, path.stat().st_mtime), reverse=True)
    return found


def _href_relative_to_index(target: Path, index_dir: Path) -> str:
    """Build a URL-safe relative href from ``index_dir`` to ``target``."""
    rel = Path(os.path.relpath(target, index_dir)).as_posix()
    parts = []
    for part in rel.split("/"):
        if part in {".", ".."}:
            parts.append(part)
        else:
            parts.append(quote(part, safe=""))
    return "/".join(parts)


def _load_session_manifest(run_root: Path) -> dict[str, Any] | None:
    return _load_json_dict(run_root / "session.json")


def _resolve_recording_screenshot(raw: str | None, run_root: Path) -> Path | None:
    if not raw:
        return None
    candidate = Path(raw)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    for resolved in (
        run_root / candidate if not candidate.is_absolute() else None,
        run_root / "screenshots" / candidate.name,
    ):
        if resolved is not None and resolved.is_file():
            return resolved
    return None


def _recording_kind_label(kind: str, click_count: Any = None) -> str:
    if kind == "click":
        try:
            count = int(click_count) if click_count is not None else None
        except (TypeError, ValueError):
            count = None
        if count is not None and count >= 2:
            return f"連按{count}下"
    return _RECORDING_KIND_LABELS.get(kind, kind or "事件")


def _format_xy(value: Any) -> str | None:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        try:
            return f"({int(value[0])}, {int(value[1])})"
        except (TypeError, ValueError):
            return f"({value[0]}, {value[1]})"
    return None


def _recording_duration_seconds(manifest: dict[str, Any] | None) -> float | None:
    if not isinstance(manifest, dict):
        return None
    started = manifest.get("started_at_utc")
    stopped = manifest.get("stopped_at_utc")
    if not isinstance(started, str) or not isinstance(stopped, str):
        return None
    try:
        start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
        stop_dt = datetime.fromisoformat(stopped.replace("Z", "+00:00"))
    except ValueError:
        return None
    return max(0.0, (stop_dt - start_dt).total_seconds())


def _resolve_recording_datetime(run_root: Path, manifest: dict[str, Any] | None) -> str:
    if isinstance(manifest, dict):
        for key in ("started_at_utc", "stopped_at_utc"):
            value = manifest.get(key)
            if isinstance(value, str) and value.strip():
                formatted = _timestamp_text(value)
                if formatted:
                    return formatted
    return _resolve_index_run_datetime(run_root, None)


def _load_recording_events(run_root: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for path in recording_event_json_paths(run_root):
        payload = _load_json_dict(path)
        if payload is not None:
            events.append(payload)
    return events


def _load_recording_analysis(run_root: Path, event_index: int) -> dict[str, Any] | None:
    return _load_json_dict(run_root / "analysis" / f"event_{event_index:03d}.json")


def _recording_elapsed_wait_seconds(
    previous_event: dict[str, Any] | None,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
) -> int | None:
    """Return ceil'd wait seconds for the gap before ``event``, or ``None``."""
    if previous_event is None:
        return None
    elapsed: float | None = None
    if isinstance(analysis, dict):
        raw = analysis.get("elapsed_since_previous_seconds")
        if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
            elapsed = float(raw)
    if elapsed is None:
        prev_ts = previous_event.get("timestamp_utc")
        curr_ts = event.get("timestamp_utc")
        if isinstance(prev_ts, str) and isinstance(curr_ts, str):
            try:
                previous = datetime.fromisoformat(prev_ts.replace("Z", "+00:00"))
                current = datetime.fromisoformat(curr_ts.replace("Z", "+00:00"))
            except ValueError:
                return None
            if previous.tzinfo is None or current.tzinfo is None:
                return None
            delta = (current - previous).total_seconds()
            if delta > 0:
                elapsed = delta
    if elapsed is None or elapsed <= 0:
        return None
    seconds = int(ceil(elapsed))
    return seconds if seconds >= 1 else None


def _selected_landmark_labels(instruction: str, location: str) -> set[str]:
    from src.common.nearby_side import extract_nearby_hints_by_location

    buckets = extract_nearby_hints_by_location(instruction)
    return {hint.label for hint in buckets.get(location, [])}


_LANDMARK_SIDE_GROUP_ORDER: tuple[str | None, ...] = (
    "left",
    "right",
    "above",
    "below",
    "upper_left",
    "upper_right",
    "lower_left",
    "lower_right",
    "inside",
    None,
)

_LANDMARK_SIDE_GROUP_TITLES: dict[str | None, str] = {
    "left": "點擊位置的的右邊",
    "right": "點擊位置的的左邊",
    "above": "點擊位置的的下面",
    "below": "點擊位置的的上面",
    "upper_left": "點擊位置的的右下方",
    "upper_right": "點擊位置的的左下方",
    "lower_left": "點擊位置的的右上方",
    "lower_right": "點擊位置的的左上方",
    "inside": "點擊位置的的裡面",
    None: "其他",
}


def _landmark_option_side_key(option: dict[str, Any]) -> str | None:
    side = option.get("side")
    if side is None or side == "":
        return None
    return str(side)


def _render_landmark_checkbox_items(
    *,
    group_key: str,
    options: list[dict[str, Any]],
    selected_labels: set[str],
) -> list[str]:
    items: list[str] = []
    for option in options:
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        side = option.get("side")
        side_attr = "" if side is None else str(side)
        checked = " checked" if label in selected_labels else ""
        items.append(
            "<li>"
            f'<label><input type="checkbox" data-landmark-group="{escape(group_key, quote=True)}" '
            f'data-label="{escape(label, quote=True)}" '
            f'data-side="{escape(side_attr, quote=True)}"{checked}>'
            f"<span>{escape(display)}</span></label>"
            "</li>"
        )
    return items


def _render_landmark_group_html(
    *,
    title: str,
    group_key: str,
    options: list[dict[str, Any]],
    selected_labels: set[str],
) -> str:
    if not options:
        return ""

    buckets: dict[str | None, list[dict[str, Any]]] = {}
    for option in options:
        if not str(option.get("label") or ""):
            continue
        buckets.setdefault(_landmark_option_side_key(option), []).append(option)

    side_sections: list[str] = []
    for side_key in _LANDMARK_SIDE_GROUP_ORDER:
        side_options = buckets.get(side_key) or []
        if not side_options:
            continue
        items = _render_landmark_checkbox_items(
            group_key=group_key,
            options=side_options,
            selected_labels=selected_labels,
        )
        if not items:
            continue
        side_title = _LANDMARK_SIDE_GROUP_TITLES[side_key]
        selected_count = sum(
            1
            for option in side_options
            if str(option.get("label") or "") in selected_labels
        )
        count_class = "landmarks-side-count"
        if selected_count:
            count_class += " has-selected"
            count_text = f"{selected_count}/{len(items)}"
        else:
            count_text = str(len(items))
        side_sections.append(
            f'<details class="landmarks-side-group" '
            f'data-side-group="{escape(side_key or "", quote=True)}">'
            f"<summary>"
            f"<span>{escape(side_title)}</span>"
            f'<span class="{count_class}">{escape(count_text)}</span>'
            f"</summary>"
            f'<ul class="landmarks-list">{"".join(items)}</ul>'
            f"</details>"
        )
    if not side_sections:
        return ""
    return (
        f'<div class="landmarks-group">'
        f'<div class="landmarks-group-label">{escape(title)}</div>'
        f'<div class="landmarks-side-groups">{"".join(side_sections)}</div>'
        f"</div>"
    )


def _render_primary_target_group_html(
    *,
    title: str,
    group_key: str,
    event_index: int,
    options: list[dict[str, Any]],
) -> str:
    """Radio list for swapping the primary click/drag target (needs ≥2 options)."""
    if len(options) < 2:
        return ""
    name = f"primary-{group_key}-{event_index}"
    items: list[str] = []
    for option in options:
        try:
            index = int(option.get("index"))
        except (TypeError, ValueError):
            continue
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        checked = " checked" if index == 0 else ""
        items.append(
            "<li>"
            f'<label><input type="radio" name="{escape(name, quote=True)}" '
            f'data-primary-group="{escape(group_key, quote=True)}" '
            f'data-primary-index="{index}" '
            f'data-label="{escape(label, quote=True)}"{checked}>'
            f"<span>{escape(display)}</span></label>"
            "</li>"
        )
    if len(items) < 2:
        return ""
    return (
        f'<div class="landmarks-group">'
        f'<div class="landmarks-group-label">{escape(title)}</div>'
        f'<ul class="landmarks-list">{"".join(items)}</ul>'
        f"</div>"
    )


def _render_landmarks_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    instruction: str,
) -> str:
    if kind not in {"click", "double_click", "triple_click", "right_click", "middle_click", "scroll", "drag", "hold"}:
        return ""
    if not instruction.strip():
        return ""
    from src.recorder.vision_context import (
        load_recording_landmark_options,
        load_recording_primary_target_options,
    )

    primary_groups = load_recording_primary_target_options(
        run_root,
        event_index,
        kind=kind,
    )
    landmark_groups = load_recording_landmark_options(
        run_root,
        event_index,
        kind=kind,
        instruction=instruction,
    )
    start_primary = primary_groups.get("start") or []
    end_primary = primary_groups.get("end") or []
    start_options = landmark_groups.get("start") or []
    end_options = landmark_groups.get("end") or []

    groups_html = ""
    if kind == "drag":
        groups_html += _render_primary_target_group_html(
            title="起點目標",
            group_key="start",
            event_index=event_index,
            options=start_primary,
        )
        groups_html += _render_landmark_group_html(
            title="起點地標",
            group_key="start",
            options=start_options,
            selected_labels=_selected_landmark_labels(instruction, "起點"),
        )
        groups_html += _render_primary_target_group_html(
            title="終點目標",
            group_key="end",
            event_index=event_index,
            options=end_primary,
        )
        groups_html += _render_landmark_group_html(
            title="終點地標",
            group_key="end",
            options=end_options,
            selected_labels=_selected_landmark_labels(instruction, "終點"),
        )
    else:
        groups_html += _render_primary_target_group_html(
            title="點擊目標",
            group_key="start",
            event_index=event_index,
            options=start_primary,
        )
        groups_html += _render_landmark_group_html(
            title="附近地標",
            group_key="start",
            options=start_options,
            selected_labels=_selected_landmark_labels(instruction, "附近"),
        )

    if not groups_html:
        return ""

    has_primary = (
        len(start_primary) >= 2
        or (kind == "drag" and len(end_primary) >= 2)
    )
    panel_title = "目標與地標" if has_primary else "附近地標"
    button_title = (
        "依選取目標與地標重新產生指令（Ctrl+Enter）"
        if has_primary
        else "依勾選地標重新產生指令（Ctrl+Enter）"
    )
    return (
        f'<div class="landmarks">'
        f'<div class="landmarks-title">{escape(panel_title)}</div>'
        f'<div class="landmarks-groups">{groups_html}</div>'
        f'<button type="button" class="apply-landmarks" disabled '
        f'title="{escape(button_title, quote=True)}">'
        f"套用</button>"
        f'<span class="landmarks-status" aria-live="polite"></span>'
        f"</div>"
    )


def _yolo_ocr_payload_has_candidates(payload: dict[str, Any] | None) -> bool:
    from src.recorder.vision_context import yolo_ocr_payload_has_candidates

    return yolo_ocr_payload_has_candidates(payload)


def _recording_yolo_ocr_failed(run_root: Path, event_index: int, kind: str) -> bool:
    from src.recorder.vision_context import recording_pointer_yolo_ocr_failed

    return recording_pointer_yolo_ocr_failed(run_root, event_index, kind)


def _recording_needs_pick_target(
    run_root: Path,
    event: dict[str, Any],
    event_index: int,
    kind: str,
) -> bool:
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import load_yolo_ocr_payload

    if kind not in POINTER_EVENT_KINDS or kind == "drag":
        return False
    cursor = event.get("cursor_xy")
    if isinstance(cursor, (list, tuple)) and len(cursor) == 2:
        return False
    return _yolo_ocr_payload_has_candidates(
        load_yolo_ocr_payload(run_root, event_index, suffix="")
    )


def _render_yolo_retry_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    needs_pick_target: bool = False,
    missing_cursor: bool = False,
) -> str:
    from src.recorder.models import POINTER_EVENT_KINDS
    from src.recorder.vision_context import load_yolo_ocr_payload

    if kind not in POINTER_EVENT_KINDS:
        return ""
    failed = _recording_yolo_ocr_failed(run_root, event_index, kind)
    payload = load_yolo_ocr_payload(run_root, event_index, suffix="")
    error_text = ""
    if isinstance(payload, dict):
        raw_error = payload.get("yolo_error")
        if isinstance(raw_error, str) and raw_error.strip():
            error_text = raw_error.strip()
    if needs_pick_target:
        note = "已偵測到畫面目標。請在下方選取要點擊的項目；也可重新偵測。"
        title = "請選取點擊目標"
        failed_class = ""
    elif failed:
        if missing_cursor:
            note = "此步驟尚無點擊位置。請先重新偵測 YOLO/OCR，再從偵測結果選取目標。"
        else:
            note = "分析時 YOLO/OCR 沒有偵測到目標（常為 Triton 逾時）。可重新偵測後重建指令。"
        if error_text:
            note = f"分析時 YOLO/OCR 失敗：{error_text}"
        title = "YOLO/OCR 未偵測到目標"
        failed_class = " failed"
    else:
        note = "用此步驟的動作前截圖再跑一次 YOLO/OCR，並依新結果重建指令。"
        title = "YOLO/OCR"
        failed_class = ""
    return (
        f'<div class="vision-retry{failed_class}">'
        f'<div class="vision-retry-title">{escape(title)}</div>'
        f'<p class="vision-retry-note">{escape(note)}</p>'
        f'<button type="button" class="rerun-yolo-ocr" title="重新偵測 YOLO/OCR">'
        f"重新偵測 YOLO/OCR</button>"
        f'<span class="vision-retry-status" aria-live="polite"></span>'
        f"</div>"
    )


def _render_pick_target_panel_html(
    *,
    run_root: Path,
    event_index: int,
) -> str:
    from src.recorder.vision_context import load_recording_pick_target_options

    options = load_recording_pick_target_options(run_root, event_index)
    if not options:
        return ""
    name = f"pick-target-{event_index}"
    items: list[str] = []
    for option in options:
        try:
            index = int(option.get("index"))
        except (TypeError, ValueError):
            continue
        label = str(option.get("label") or "")
        if not label:
            continue
        display = str(option.get("display") or label)
        items.append(
            f'<li data-filter="{escape(label, quote=True)}">'
            f'<label><input type="radio" name="{escape(name, quote=True)}" '
            f'data-primary-index="{index}" '
            f'data-label="{escape(label, quote=True)}">'
            f"<span>{escape(display)}</span></label>"
            f"</li>"
        )
    if not items:
        return ""
    return (
        f'<div class="pick-target">'
        f'<div class="pick-target-title">選取點擊目標</div>'
        f'<p class="pick-target-note">'
        f"從偵測結果選擇此步驟要點的目標；會以該目標中心設為點擊位置並重建指令。"
        f"</p>"
        f'<input type="search" class="pick-target-filter" '
        f'placeholder="篩選目標…" autocomplete="off" spellcheck="false">'
        f'<ul class="pick-target-list">{"".join(items)}</ul>'
        f'<button type="button" class="apply-pick-target" disabled '
        f'title="將選取目標設為點擊位置">'
        f"設為點擊目標</button>"
        f'<span class="pick-target-status" aria-live="polite"></span>'
        f"</div>"
    )


def _typed_text_candidates(
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> tuple[str, list[str], str, str]:
    """Return ``(recorded, ocr_options, active, active_source)`` for the typed-text editor."""
    from src.recorder.analyze import typed_text_from_instruction
    from src.recorder.text_resolve import _strip_ocr_caret

    recorded = ""
    ocr_options: list[str] = []
    active = ""
    active_source = "recorded"

    resolution: dict[str, Any] | None = None
    if isinstance(analysis, dict):
        raw_resolution = analysis.get("text_resolution")
        if isinstance(raw_resolution, dict):
            resolution = raw_resolution

    if resolution is not None:
        recorded = str(resolution.get("recorded_text") or "").strip()
        raw_options = resolution.get("ocr_options")
        if isinstance(raw_options, list):
            for item in raw_options:
                text = _strip_ocr_caret(str(item or "").strip())
                if text and text not in ocr_options:
                    ocr_options.append(text)
        ocr = str(resolution.get("ocr_text") or "").strip()
        if not ocr and resolution.get("source") == "ocr":
            ocr = str(resolution.get("resolved_text") or "").strip()
        ocr = _strip_ocr_caret(ocr)
        if ocr and ocr not in ocr_options:
            ocr_options.insert(0, ocr)
        resolved = str(resolution.get("resolved_text") or "").strip()
        source = str(resolution.get("source") or "")
        if source != "user":
            resolved = _strip_ocr_caret(resolved)
        if source == "user" and resolved:
            active = resolved
            if resolved in ocr_options:
                active_source = "ocr"
            elif resolved == recorded:
                active_source = "recorded"
            else:
                active_source = "custom"
        elif source in {"ocr", "llm", "zhuyin"} and resolved:
            active = resolved
            if resolved == recorded:
                active_source = "recorded"
            elif resolved in ocr_options:
                active_source = "ocr"
            else:
                active_source = "custom"
        elif recorded:
            active = recorded
            active_source = "recorded"
        elif ocr_options:
            active = ocr_options[0]
            active_source = "ocr"

    if not recorded:
        text = event.get("text")
        if isinstance(text, str):
            recorded = text.strip()

    if not active:
        extracted = typed_text_from_instruction(instruction) if instruction else None
        if extracted:
            active = extracted
            if extracted == recorded:
                active_source = "recorded"
            elif extracted in ocr_options:
                active_source = "ocr"
            else:
                active_source = "custom"
        elif recorded:
            active = recorded
            active_source = "recorded"
        elif ocr_options:
            active = ocr_options[0]
            active_source = "ocr"

    return recorded, ocr_options, active, active_source


def _typed_text_for_editor(
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    _recorded, _ocr_options, active, _active_source = _typed_text_candidates(
        event,
        analysis,
        instruction,
    )
    return active


def _render_typed_text_choice_button(
    *,
    label: str,
    text: str,
    source: str,
    selected: bool,
) -> str:
    if not text:
        return ""
    selected_class = " selected" if selected else ""
    return (
        f'<button type="button" class="typed-text-choice{selected_class}" '
        f'data-source="{escape(source)}" data-text="{escape(text, quote=True)}" '
        f'title="使用{escape(label)}">'
        f"{escape(label)}：{escape(text)}</button>"
    )


def _render_typed_text_panel_html(
    *,
    event: dict[str, Any],
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    kind = str(event.get("kind") or "")
    if kind != "text_input":
        return ""
    recorded, ocr_options, value, active_source = _typed_text_candidates(
        event,
        analysis,
        instruction,
    )
    choice_parts: list[str] = []
    for ocr_text in ocr_options:
        choice_parts.append(
            _render_typed_text_choice_button(
                label="OCR",
                text=ocr_text,
                source="ocr",
                selected=active_source == "ocr" and value == ocr_text,
            )
        )
    choice_parts.append(
        _render_typed_text_choice_button(
            label="鍵盤",
            text=recorded,
            source="recorded",
            selected=active_source == "recorded",
        )
    )
    choices = "".join(choice_parts)
    choices_html = (
        f'<div class="typed-text-choices">{choices}</div>' if choices else ""
    )
    selected_source = active_source if active_source in {"ocr", "recorded"} else ""
    return (
        f'<div class="typed-text" data-selected-source="{escape(selected_source, quote=True)}">'
        f'<div class="typed-text-title">輸入文字</div>'
        f"{choices_html}"
        f'<div class="typed-text-row">'
        f'<input type="text" class="typed-text-input" value="{escape(value, quote=True)}" '
        f'spellcheck="false" autocomplete="off" aria-label="輸入文字">'
        f'<button type="button" class="apply-typed-text" title="儲存修改後的輸入文字">'
        f"套用</button>"
        f'<span class="typed-text-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _render_char_target_panel_html(
    *,
    run_root: Path,
    event_index: int,
    kind: str,
    analysis: dict[str, Any] | None,
    instruction: str,
) -> str:
    if kind not in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "hold",
    }:
        return ""
    if not instruction.strip():
        return ""
    from cua_mcp.char_target import format_char_target_anchor
    from src.recorder.analyze import use_char_target_enabled
    from src.recorder.vision_context import recording_primary_char_target

    option = recording_primary_char_target(run_root, event_index)
    if option is None:
        return ""
    visible, clicked_char, occurrence = option
    phrase = format_char_target_anchor(visible, clicked_char, occurrence=occurrence)
    checked = use_char_target_enabled(analysis, instruction=instruction)
    checked_attr = " checked" if checked else ""
    return (
        f'<div class="char-target">'
        f'<div class="char-target-title">點擊字元</div>'
        f'<div class="char-target-row">'
        f'<label>'
        f'<input type="checkbox" class="use-char-target"{checked_attr}>'
        f'指定點擊字元：{escape(phrase)}'
        f"</label>"
        f'<button type="button" class="apply-char-target" title="依勾選重新產生指令">'
        f"套用</button>"
        f'<span class="char-target-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _render_expected_outcome_panel_html(
    *,
    expected_outcome: str,
    use_expected_outcome: bool,
    show: bool,
) -> str:
    if not show:
        return ""
    _ = use_expected_outcome  # toggled from the step summary checkbox
    return (
        f'<div class="expected-outcome">'
        f'<div class="expected-outcome-title">預期結果</div>'
        f'<div class="expected-outcome-row">'
        f'<textarea class="expected-outcome-input" rows="2" '
        f'spellcheck="false" aria-label="預期結果">'
        f"{escape(expected_outcome)}</textarea>"
        f'<button type="button" class="apply-expected-outcome" '
        f'title="儲存修改後的預期結果">套用</button>'
        f'<span class="expected-outcome-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


_WINDOW_VERIFY_LABELS: dict[str, str] = {
    "appeared": "視窗出現",
    "disappeared": "視窗消失",
    "state": "視窗狀態",
    "foreground": "前景視窗",
    "click_window": "點擊視窗",
    "clipboard": "剪貼簿",
    "ready": "輸入前就緒",
    "caret": "插入點",
    "focused": "焦點元素",
    "scroll": "捲動位置",
    "combo_value": "下拉選單值",
}


def _format_window_verify_identity(entry: dict[str, Any]) -> str:
    title = str(entry.get("title") or "").strip() or "—"
    class_name = str(entry.get("class_name") or "").strip()
    process = str(entry.get("process_name") or "").strip()
    change = str(entry.get("change") or "").strip()
    parts = [title]
    detail = " / ".join(part for part in (class_name, process) if part)
    if detail:
        parts.append(f"({detail})")
    if change:
        parts.append(f"[{change}]")
    return " ".join(parts)


def _format_scroll_verify_value(
    value: Any,
    *,
    scroll_source: str | None = None,
) -> str | None:
    """Format recorded scroll for the verify checklist.

    ``scroll_pattern`` values are percents; ``range_value`` / ``value_pattern``
    are absolute SetValue numbers and must not get a ``%`` suffix.
    """
    from src.recorder.verify_signals import scroll_source_uses_absolute_value

    suffix = "" if scroll_source_uses_absolute_value(scroll_source) else "%"
    if isinstance(value, dict) and value:
        parts: list[str] = []
        for axis, label in (("vertical", "垂直"), ("horizontal", "水平")):
            raw = value.get(axis)
            if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                continue
            parts.append(f"{label} {float(raw):.1f}{suffix}")
        return escape(" / ".join(parts)) if parts else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return escape(f"{float(value):.1f}{suffix}")


def _format_window_verify_value(
    key: str,
    value: Any,
    *,
    scroll_source: str | None = None,
) -> str | None:
    if key in {"appeared", "disappeared", "state"}:
        if not isinstance(value, list):
            return None
        lines = [
            _format_window_verify_identity(item)
            for item in value
            if isinstance(item, dict)
        ]
        return "<br>".join(escape(line) for line in lines) if lines else None
    if key in {"foreground", "click_window"}:
        if not isinstance(value, dict) or not value:
            return None
        return escape(_format_window_verify_identity(value))
    if key == "clipboard":
        text = "" if value is None else str(value)
        preview = text if len(text) <= 120 else f"{text[:117]}..."
        return f'<span class="mono">{escape(preview)}</span>'
    if key == "ready":
        if not isinstance(value, dict) or not value:
            return None
        parts: list[str] = []
        caret_html = _format_window_verify_value("caret", value.get("caret"))
        if caret_html:
            parts.append(f"插入點（輸入前）: {caret_html}")
        focused_html = _format_window_verify_value("focused", value.get("focused"))
        if focused_html:
            parts.append(f"焦點（輸入前）: {focused_html}")
        return "<br>".join(parts) if parts else None
    if key == "caret":
        if not isinstance(value, dict):
            return None
        class_name = str(value.get("class_name") or "").strip()
        process_name = str(value.get("process_name") or "").strip()
        if not class_name or not process_name:
            return None
        return escape(f"{class_name} / {process_name}")
    if key == "focused":
        if not isinstance(value, dict) or not value:
            return None
        parts: list[str] = []
        if "name" in value:
            parts.append(f"name={value.get('name')!r}")
        if "control_type" in value:
            parts.append(f"control_type={value.get('control_type')!r}")
        if "value" in value:
            parts.append(f"value={value.get('value')!r}")
        return (
            f'<span class="mono">{escape(", ".join(parts))}</span>' if parts else None
        )
    if key == "scroll":
        return _format_scroll_verify_value(value, scroll_source=scroll_source)
    if key == "combo_value":
        text = "" if value is None else str(value).strip()
        if not text:
            return None
        preview = text if len(text) <= 120 else f"{text[:117]}..."
        return f'<span class="mono">{escape(preview)}</span>'
    return None


def _window_verify_condition_rows(
    predicate: dict[str, Any] | None,
    disabled: Any,
) -> list[tuple[str, int | None, str, str, bool]]:
    """Return ``(key, index, label, value_html, enabled)`` for each check."""
    from src.recorder.window_snapshot import (
        _ITEMIZED_VERIFY_KEYS,
        window_verify_condition_enabled,
    )

    if not isinstance(predicate, dict) or not predicate:
        return []
    scroll_source_raw = predicate.get("scroll_source")
    scroll_source = (
        scroll_source_raw.strip()
        if isinstance(scroll_source_raw, str) and scroll_source_raw.strip()
        else None
    )
    rows: list[tuple[str, int | None, str, str, bool]] = []
    for key, label in _WINDOW_VERIFY_LABELS.items():
        if key not in predicate:
            continue
        value = predicate.get(key)
        if key in _ITEMIZED_VERIFY_KEYS and isinstance(value, list):
            for index, item in enumerate(value):
                if key in {"appeared", "disappeared", "state"}:
                    if not isinstance(item, dict):
                        continue
                    text = _format_window_verify_identity(item)
                    formatted = escape(text) if text else None
                else:
                    text = str(item).strip()
                    formatted = escape(text) if text else None
                if not formatted:
                    continue
                rows.append(
                    (
                        key,
                        index,
                        label,
                        formatted,
                        window_verify_condition_enabled(disabled, key, index),
                    )
                )
            continue
        formatted = _format_window_verify_value(
            key,
            value,
            scroll_source=scroll_source if key == "scroll" else None,
        )
        if not formatted:
            continue
        rows.append(
            (
                key,
                None,
                label,
                formatted,
                window_verify_condition_enabled(disabled, key, None),
            )
        )
    return rows


def window_verify_check_rows(
    analysis: dict[str, Any] | None,
) -> list[tuple[str, int | None, str, str, bool]]:
    """Plain-text window and signal checks for one recorded step.

    Each row is ``(key, index, label, value, enabled)``. ``index`` is set for
    itemized conditions. Unchecked rows are the ones replay skips. Includes a
    synthetic ``click_window`` row when locate tool args carry that identity
    even if ``window_verify`` omitted it.
    """
    if not isinstance(analysis, dict):
        return []
    from src.recorder.window_snapshot import effective_window_verify_predicate

    disabled = analysis.get("window_verify_disabled")
    rows = _window_verify_condition_rows(
        effective_window_verify_predicate(analysis),
        disabled,
    )
    return [
        (key, index, label, _html_to_plain(value_html), enabled)
        for key, index, label, value_html, enabled in rows
    ]


def _html_to_plain(value_html: str) -> str:
    text = re.sub(r"<br\s*/?>", "\n", value_html, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", "", text)
    return unescape(text).strip()


_WINDOW_VERIFY_MISS_RE = re.compile(
    r"^window verify missed (?:(ready)\s+)?([a-z_]+)(?::\s*(.*))?$",
    re.DOTALL,
)


def _window_verify_miss(reason: Any) -> tuple[str, str] | None:
    """Parse ``window verify missed <key>: <detail>`` from a replay failure.

    Pre-type readiness failures look like
    ``window verify missed ready caret: EXCEL7 / EXCEL.EXE``; those map to the
    ``ready`` checklist row (not a top-level caret row).
    """
    if not isinstance(reason, str):
        return None
    match = _WINDOW_VERIFY_MISS_RE.match(reason.strip())
    if match is None:
        return None
    ready_prefix, key, detail = match.group(1), match.group(2), (match.group(3) or "").strip()
    if ready_prefix == "ready":
        # Keep the inner field in the detail so the ready row can still match.
        inner = f"{key}: {detail}" if detail else key
        return "ready", inner
    return key, detail


def _step_verify_failed(verify: Any, status: Any) -> bool:
    if isinstance(verify, dict):
        if verify.get("accomplished") is False:
            return True
        if verify.get("branch") in {
            "retry",
            "goto",
            "skip",
            "abort",
            "smart",
            "stop",
            "replan",
            "backtrack",
        }:
            return True
    if isinstance(status, str) and status.strip().lower() in {"failed", "verify_failed", "error"}:
        return True
    return False


def _predicate_item(predicate: dict[str, Any], key: str, index: int | None) -> Any:
    value = predicate.get(key)
    if index is None:
        return value
    if isinstance(value, list) and 0 <= index < len(value):
        return value[index]
    return None


def _detail_matches_verify_item(detail: str, item: Any) -> bool:
    """True when a miss reason's detail names this recorded condition."""
    if isinstance(item, str):
        return bool(detail) and detail == item.strip()
    if not isinstance(item, dict) or not detail:
        return False
    # Ready body: ``caret: CLASS / EXE`` or ``focused`` / ``focused: …``.
    if "caret" in item or "focused" in item:
        if detail in {"caret", "focused"}:
            return detail in item
        if detail.startswith("caret:") and isinstance(item.get("caret"), dict):
            caret = item["caret"]
            class_name = str(caret.get("class_name") or "").strip()
            process_name = str(caret.get("process_name") or "").strip()
            needle = detail.split(":", 1)[1].strip()
            if class_name and process_name and needle == f"{class_name} / {process_name}":
                return True
            return class_name in detail and process_name in detail
        if detail.startswith("focused") and isinstance(item.get("focused"), dict):
            return True
    title = str(item.get("title") or "").strip()
    if title and detail == title:
        return True
    identity = _format_window_verify_identity(item)
    if detail == identity:
        return True
    class_name = str(item.get("class_name") or "").strip()
    process_name = str(item.get("process_name") or "").strip()
    if class_name and process_name and detail == f"{class_name} / {process_name}":
        return True
    if class_name and class_name not in detail:
        return False
    if process_name and process_name not in detail:
        return False
    if title and title not in detail:
        return False
    return bool(class_name or process_name or title)


def _mismatched_verify_condition(
    *,
    rows: list[tuple[str, int | None, str, str, bool]],
    predicate: dict[str, Any] | None,
    reason: Any,
    step_failed: bool,
) -> tuple[str, int | None, str] | None:
    """Return ``(key, index, summary)`` for the check a failed replay missed.

    Window-verify reasons name one field. A vision failure highlights the
    enabled expected-outcome row. Disabled checks are never highlighted.
    """
    recorded = predicate if isinstance(predicate, dict) else {}
    miss = _window_verify_miss(reason)
    if miss is not None:
        key, detail = miss
        enabled = [row for row in rows if row[0] == key and row[4]]
        chosen: tuple[str, int | None, str, str] | None = None
        if len(enabled) == 1:
            chosen = enabled[0][0], enabled[0][1], enabled[0][2], enabled[0][3]
        else:
            for row_key, index, label, value_html, _enabled in enabled:
                plain = _html_to_plain(value_html)
                item = _predicate_item(recorded, row_key, index)
                title_hit = bool(detail) and (
                    detail == plain or plain.startswith(f"{detail} ") or plain.startswith(f"{detail}(")
                )
                if title_hit or _detail_matches_verify_item(detail, item):
                    chosen = (row_key, index, label, value_html)
                    break
        if chosen is None:
            return None
        row_key, index, label, value_html = chosen
        return (row_key, index, _verify_miss_summary(label, row_key, _html_to_plain(value_html)))
    if not step_failed:
        return None
    for key, index, label, _value_html, enabled in rows:
        if key == "expected_outcome" and enabled:
            return (key, index, _verify_miss_summary(label, key, ""))
    return None


def _verify_miss_summary(label: str, key: str, plain: str) -> str:
    if key == "expected_outcome" or not plain:
        return f"不符：{label}"
    short = plain if len(plain) <= 60 else f"{plain[:57]}…"
    return f"不符：{label} · {short}"


def _render_verify_condition_row_html(
    *,
    key: str,
    index: int | None,
    label: str,
    value_html: str,
    enabled: bool,
    readonly: bool = False,
    mismatch: bool = False,
) -> str:
    index_attr = f' data-verify-index="{index}"' if index is not None else ""
    checked_attr = " checked" if enabled else ""
    disabled_attr = " disabled" if readonly else ""
    off_class = "" if enabled else " is-off"
    mismatch_class = " is-mismatch" if mismatch else ""
    return (
        f'<li class="verify-condition-row{off_class}{mismatch_class}">'
        f"<label>"
        f'<input type="checkbox" class="use-verify-condition" '
        f'data-verify-key="{escape(key, quote=True)}"{index_attr}{checked_attr}{disabled_attr}>'
        f'<span class="verify-condition-label">{escape(label)}</span>'
        f'<span class="verify-condition-value">{value_html}</span>'
        f"</label>"
        f"</li>"
    )


def _render_verify_conditions_panel_html(
    *,
    analysis: dict[str, Any] | None,
    expected_outcome: str,
    use_expected_outcome: bool,
    readonly: bool = False,
    verify: Any = None,
    status: Any = None,
) -> tuple[str, str]:
    """Checklist of replay checks for this recorded step. Unchecked items are skipped.

    Returns the panel HTML and a short miss summary (empty when nothing mismatched).
    Includes a synthetic ``click_window`` row when locate tool args carry that
    identity even if ``window_verify`` omitted it.
    """
    from src.recorder.window_snapshot import effective_window_verify_predicate

    predicate = (
        effective_window_verify_predicate(analysis)
        if isinstance(analysis, dict)
        else {}
    )
    disabled = analysis.get("window_verify_disabled") if isinstance(analysis, dict) else None
    rows = _window_verify_condition_rows(predicate, disabled)
    outcome_text = expected_outcome.strip()
    if use_expected_outcome or outcome_text:
        value_html = escape(outcome_text) if outcome_text else "（已啟用，但文字為空）"
        rows.append(("expected_outcome", None, "畫面預期結果", value_html, use_expected_outcome))

    reason = verify.get("reason") if isinstance(verify, dict) else None
    mismatch = _mismatched_verify_condition(
        rows=rows,
        predicate=predicate,
        reason=reason,
        step_failed=_step_verify_failed(verify, status),
    )
    mismatch_key = mismatch[0] if mismatch is not None else None
    mismatch_index = mismatch[1] if mismatch is not None else None
    miss_summary = mismatch[2] if mismatch is not None else ""

    if not rows:
        body = (
            '<p class="verify-conditions-empty">'
            "無視窗／訊號驗證條件（動作成功且未啟用畫面驗證時直接前進）"
            "</p>"
        )
    else:
        items = "".join(
            _render_verify_condition_row_html(
                key=key,
                index=index,
                label=label,
                value_html=value_html,
                enabled=enabled,
                readonly=readonly,
                mismatch=key == mismatch_key and index == mismatch_index,
            )
            for key, index, label, value_html, enabled in rows
        )
        body = f'<ul class="verify-conditions-list">{items}</ul>'
    readonly_class = " is-readonly" if readonly else ""
    panel = (
        f'<div class="verify-conditions{readonly_class}">'
        f'<div class="verify-conditions-title">驗證條件'
        f'<span class="verify-conditions-status" aria-live="polite"></span>'
        f"</div>"
        f"{body}"
        f"</div>"
    )
    return panel, miss_summary


def _render_session_verify_conditions_html(
    analysis: dict[str, Any] | None,
    *,
    verify: Any = None,
    status: Any = None,
) -> tuple[str, str]:
    """Read-only copy of the recording's verify checklist for a replay step."""
    if not isinstance(analysis, dict):
        return "", ""
    expected_outcome = ""
    raw_outcome = analysis.get("expected_outcome")
    if isinstance(raw_outcome, str) and raw_outcome.strip():
        expected_outcome = raw_outcome.strip()
    from src.recorder.analyze import use_expected_outcome_enabled

    return _render_verify_conditions_panel_html(
        analysis=analysis,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome_enabled(analysis),
        readonly=True,
        verify=verify,
        status=status,
    )


def _render_cached_tool_call_item_html(
    call: dict[str, Any],
    *,
    call_number: int,
) -> str:
    """Render one analysis ``tool_calls`` entry for recording debug HTML."""
    raw_name = call.get("name")
    name = raw_name.strip() if isinstance(raw_name, str) and raw_name.strip() else "（未知工具）"
    arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
    instruction_meta = _render_instruction_meta_html(_instruction_meta_pairs(arguments))
    meta_html = (
        f'<div class="meta"><dl>{instruction_meta}</dl></div>' if instruction_meta else ""
    )
    return (
        f'<li class="cached-tool-call">'
        f'<div class="cached-tool-call-title">'
        f'<span class="cached-tool-call-name">'
        f"{escape(str(call_number))}. {escape(name)}"
        f"</span>"
        f"</div>"
        f"{meta_html}"
        f"{_render_args_html(_args_without_instructions(arguments))}"
        f"</li>"
    )


def _render_cached_tool_calls_panel_html(*, analysis: dict[str, Any] | None) -> str:
    """Read-only list of compiled / mirrored tool calls used on recording replay."""
    raw_calls = analysis.get("tool_calls") if isinstance(analysis, dict) else None
    calls = [call for call in raw_calls if isinstance(call, dict)] if isinstance(raw_calls, list) else []
    if not calls:
        body = (
            '<p class="cached-tool-calls-empty">'
            "尚無快取工具呼叫（重播時會改由模型決定）"
            "</p>"
        )
        count_badge = ""
    else:
        items = "".join(
            _render_cached_tool_call_item_html(call, call_number=index)
            for index, call in enumerate(calls, start=1)
        )
        body = f'<ol class="cached-tool-calls-list">{items}</ol>'
        count_badge = f'<span class="badge ok">{len(calls)}</span>'
    return (
        f'<div class="cached-tool-calls">'
        f'<div class="cached-tool-calls-title">快取工具呼叫{count_badge}</div>'
        f"{body}"
        f"</div>"
    )


def _render_step_instruction_panel_html(*, instruction: str) -> str:
    return (
        f'<div class="step-instruction">'
        f'<div class="step-instruction-title">指令</div>'
        f'<div class="step-instruction-row">'
        f'<textarea class="step-instruction-input" rows="2" '
        f'spellcheck="false" aria-label="指令">'
        f"{escape(instruction)}</textarea>"
        f'<button type="button" class="apply-step-instruction" '
        f'title="儲存修改後的指令">套用</button>'
        f'<span class="step-instruction-status" aria-live="polite"></span>'
        f"</div>"
        f"</div>"
    )


def _recording_add_dialog_html() -> str:
    return """
<div class="add-step-dialog-backdrop" id="add-step-dialog" hidden>
  <div class="add-step-dialog" role="dialog" aria-modal="true" aria-labelledby="add-step-title">
    <h2 id="add-step-title">新增步驟</h2>
    <form>
      <div class="add-step-field">
        <label for="add-step-kind">種類</label>
        <select id="add-step-kind" name="kind">
          <option value="click">點擊</option>
          <option value="double_click">雙擊</option>
          <option value="right_click">右鍵點擊</option>
          <option value="text_input">輸入文字</option>
          <option value="key_press">按鍵</option>
          <option value="hotkey">快捷鍵</option>
          <option value="scroll">捲動</option>
          <option value="wait">等待</option>
          <option value="condition">條件</option>
          <option value="manual">自訂指令</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="text_input" hidden>
        <label for="add-step-text">輸入文字</label>
        <input id="add-step-text" name="text" type="text" spellcheck="false" autocomplete="off">
      </div>
      <div class="add-step-field" data-kind-field="key_press" hidden>
        <label for="add-step-key">按鍵</label>
        <input id="add-step-key" name="key" type="text" spellcheck="false" autocomplete="off" placeholder="Enter">
      </div>
      <div class="add-step-field" data-kind-field="hotkey" hidden>
        <label for="add-step-keys">快捷鍵</label>
        <input id="add-step-keys" name="keys" type="text" spellcheck="false" autocomplete="off" placeholder="Ctrl+S">
      </div>
      <div class="add-step-field" data-kind-field="scroll" hidden>
        <label for="add-step-scroll">方向</label>
        <select id="add-step-scroll" name="scroll_delta">
          <option value="-1">向下</option>
          <option value="1">向上</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="wait" hidden>
        <label for="add-step-wait">秒數</label>
        <input id="add-step-wait" name="duration_seconds" type="number" min="1" step="1" value="1">
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-presence">條件</label>
        <select id="add-step-presence" name="presence">
          <option value="has">畫面上有</option>
          <option value="missing">畫面上沒有</option>
        </select>
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-condition-target">目標</label>
        <input id="add-step-condition-target" name="condition_target" type="text" spellcheck="false" autocomplete="off" placeholder="「確定」文字">
      </div>
      <div class="add-step-field" data-kind-field="condition" hidden>
        <label for="add-step-then-action">則（選填）</label>
        <input id="add-step-then-action" name="then_action" type="text" spellcheck="false" autocomplete="off" placeholder="點擊「確定」文字">
      </div>
      <div class="add-step-field">
        <label for="add-step-instruction">指令</label>
        <textarea id="add-step-instruction" name="instruction" rows="3" spellcheck="false"></textarea>
      </div>
      <div class="add-step-field">
        <label for="add-step-outcome">預期結果（選填）</label>
        <textarea id="add-step-outcome" name="expected_outcome" rows="2" spellcheck="false"></textarea>
      </div>
      <p class="add-step-status" aria-live="polite"></p>
      <div class="add-step-actions">
        <button type="button" class="add-step-cancel">取消</button>
        <button type="submit" class="add-step-submit">新增</button>
      </div>
    </form>
  </div>
</div>
""".strip()


def _render_recording_step_editor_html(
    *,
    run_root: Path,
    event: dict[str, Any],
    next_event: dict[str, Any] | None,
    analysis: dict[str, Any] | None,
    instruction: str,
    title: str,
    expected_outcome: str,
    use_expected_outcome: bool,
    after_wait_seconds: int | None,
    verify: Any = None,
    status: Any = None,
) -> dict[str, str]:
    """Editor controls shared by ``recording_steps.html`` and replay reports."""
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    kind = str(event.get("kind") or "")

    landmarks_html = ""
    pick_target_html = ""
    needs_pick = _recording_needs_pick_target(run_root, event, index, kind)
    missing_cursor = False
    if kind in {
        "click",
        "double_click",
        "triple_click",
        "right_click",
        "middle_click",
        "scroll",
        "hold",
    }:
        cursor = event.get("cursor_xy")
        missing_cursor = not (isinstance(cursor, (list, tuple)) and len(cursor) == 2)
    if needs_pick:
        pick_target_html = _render_pick_target_panel_html(
            run_root=run_root,
            event_index=index,
        )
    else:
        landmarks_html = _render_landmarks_panel_html(
            run_root=run_root,
            event_index=index,
            kind=kind,
            instruction=instruction,
        )
    yolo_retry_html = _render_yolo_retry_panel_html(
        run_root=run_root,
        event_index=index,
        kind=kind,
        needs_pick_target=needs_pick,
        missing_cursor=missing_cursor,
    )
    typed_text_html = _render_typed_text_panel_html(
        event=event,
        analysis=analysis,
        instruction=instruction,
    )
    expected_outcome_html = _render_expected_outcome_panel_html(
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        show=bool(instruction) or bool(expected_outcome),
    )
    instruction_html = _render_step_instruction_panel_html(instruction=instruction)
    verify_conditions_html, miss_summary = _render_verify_conditions_panel_html(
        analysis=analysis,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        verify=verify,
        status=status,
    )
    cached_tool_calls_html = _render_cached_tool_calls_panel_html(analysis=analysis)
    char_target_html = _render_char_target_panel_html(
        run_root=run_root,
        event_index=index,
        kind=kind,
        analysis=analysis,
        instruction=instruction,
    )

    tool_calls_for_badge = analysis.get("tool_calls") if isinstance(analysis, dict) else None
    cached_tool_count = (
        sum(1 for call in tool_calls_for_badge if isinstance(call, dict))
        if isinstance(tool_calls_for_badge, list)
        else 0
    )
    tool_cache_badge = (
        f'<span class="badge ok" title="快取工具呼叫數">'
        f"工具×{cached_tool_count}</span>"
        if cached_tool_count
        else ""
    )

    copy_attr = escape(title, quote=True)
    outcome_attr = (
        f' data-expected-outcome="{escape(expected_outcome, quote=True)}"'
        if expected_outcome
        else ""
    )
    use_outcome_attr = (
        ' data-use-expected-outcome="1"'
        if use_expected_outcome
        else ' data-use-expected-outcome="0"'
    )
    if use_expected_outcome and expected_outcome:
        expected_summary = (
            f'<span class="instruction-expected">'
            f"預期結果：{escape(expected_outcome)}"
            f"</span>"
        )
    else:
        expected_summary = ""
    twin_instruction = _yolo_ocr_twin_instruction(analysis, primary=instruction or title)
    twin_summary = _yolo_ocr_twin_summary_html(twin_instruction)

    add_wait_html = ""
    add_wait_seconds: int | None = None
    if index >= 1:
        if next_event is None:
            add_wait_seconds = _RECORDING_LAST_STEP_WAIT_SECONDS
        elif kind != "wait":
            add_wait_seconds = after_wait_seconds
    if add_wait_seconds is not None:
        add_wait_html = (
            f'<button type="button" class="add-wait-instruction" '
            f'data-after-event-index="{index}" '
            f'data-duration-seconds="{add_wait_seconds}" '
            f'title="在此步驟後加入等待 {add_wait_seconds} 秒" '
            f'aria-label="加入等待 {add_wait_seconds} 秒">'
            f"加入等待</button>"
        )

    from src.recorder.analyze import (
        continue_only_on_fail_enabled,
        skip_on_fail_enabled,
    )

    skip_on_fail = skip_on_fail_enabled(analysis if isinstance(analysis, dict) else None)
    continue_only_on_fail = continue_only_on_fail_enabled(
        analysis if isinstance(analysis, dict) else None
    )
    if skip_on_fail and continue_only_on_fail:
        skip_on_fail = False
    verify_label = (
        f'<label class="verify-step" title="啟用此步驟的驗證" '
        f'onclick="event.stopPropagation()">'
        f"驗證"
        f'<input type="checkbox" class="use-expected-outcome"'
        f'{" checked" if use_expected_outcome else ""}>'
        f"</label>"
        f'<label class="verify-step" title="此步驟失敗時略過並繼續下一動" '
        f'onclick="event.stopPropagation()">'
        f"失敗可跳過"
        f'<input type="checkbox" class="skip-on-fail"'
        f'{" checked" if skip_on_fail else ""}>'
        f"</label>"
        f'<label class="verify-step" title="找到目標時持續重試；找不到才繼續下一動" '
        f'onclick="event.stopPropagation()">'
        f"失敗才繼續"
        f'<input type="checkbox" class="continue-only-on-fail"'
        f'{" checked" if continue_only_on_fail else ""}>'
        f"</label>"
    )
    copy_button_html = (
        f'<button type="button" class="copy-instruction" data-instruction="{copy_attr}"'
        f'{outcome_attr}{use_outcome_attr} '
        f'title="複製指令" aria-label="複製指令">複製</button>'
    )
    add_button_html = (
        '<button type="button" class="add-instruction" '
        'title="在此步驟後新增" aria-label="新增步驟">新增</button>'
    )
    delete_button_html = (
        '<button type="button" class="delete-instruction" '
        'title="刪除指令" aria-label="刪除指令">刪除</button>'
    )
    panels_html = (
        f'<div class="instruction-edit-panels">{instruction_html}{expected_outcome_html}</div>'
        f"{verify_conditions_html}"
        f"{cached_tool_calls_html}"
        f"{char_target_html}"
        f"{typed_text_html}"
        f"{yolo_retry_html}"
        f"{pick_target_html}"
        f"{landmarks_html}"
    )
    return {
        "landmarks_html": landmarks_html,
        "pick_target_html": pick_target_html,
        "yolo_retry_html": yolo_retry_html,
        "typed_text_html": typed_text_html,
        "expected_outcome_html": expected_outcome_html,
        "instruction_html": instruction_html,
        "verify_conditions_html": verify_conditions_html,
        "cached_tool_calls_html": cached_tool_calls_html,
        "char_target_html": char_target_html,
        "tool_cache_badge": tool_cache_badge,
        "expected_summary": expected_summary,
        "twin_summary": twin_summary,
        "twin_instruction": twin_instruction,
        "add_wait_html": add_wait_html,
        "copy_button_html": copy_button_html,
        "verify_label": verify_label,
        "add_button_html": add_button_html,
        "delete_button_html": delete_button_html,
        "panels_html": panels_html,
        "miss_summary": miss_summary,
        "kind": kind,
    }


def _editor_for_recording_target(
    target: dict[str, Any],
    *,
    verify: Any = None,
    status: Any = None,
) -> dict[str, str] | None:
    """Build recording-step editors for a replay group matched to one event."""
    recording = target.get("recording")
    event = target.get("event")
    if not isinstance(recording, Path) or not isinstance(event, dict):
        return None
    analysis = target.get("analysis") if isinstance(target.get("analysis"), dict) else None
    next_event = target.get("next_event") if isinstance(target.get("next_event"), dict) else None
    instruction = ""
    expected_outcome = ""
    use_expected_outcome = False
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str) and raw_instruction.strip():
            instruction = raw_instruction.strip()
        raw_outcome = analysis.get("expected_outcome")
        if isinstance(raw_outcome, str) and raw_outcome.strip():
            expected_outcome = raw_outcome.strip()
        from src.recorder.analyze import use_expected_outcome_enabled

        use_expected_outcome = use_expected_outcome_enabled(analysis)
    kind = str(event.get("kind") or "")
    title = instruction or _recording_kind_label(kind, event.get("click_count"))
    after_wait_seconds: int | None = None
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    if kind != "wait" and next_event is not None:
        next_raw = next_event.get("index")
        next_index = next_raw if isinstance(next_raw, int) else None
        next_analysis = (
            _load_recording_analysis(recording, next_index) if next_index else None
        )
        after_wait_seconds = _recording_elapsed_wait_seconds(
            event,
            next_event,
            next_analysis if isinstance(next_analysis, dict) else None,
        )
    return _render_recording_step_editor_html(
        run_root=recording,
        event=event,
        next_event=next_event,
        analysis=analysis,
        instruction=instruction,
        title=title,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        after_wait_seconds=after_wait_seconds,
        verify=verify,
        status=status,
    )


def _render_recording_event_html(
    *,
    run_root: Path,
    event: dict[str, Any],
    next_event: dict[str, Any] | None = None,
    display_index: int | None = None,
    final_after_screenshot: str | None = None,
    stopped_at_utc: str | None = None,
) -> str:
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    kind = str(event.get("kind") or "")
    kind_label = _recording_kind_label(kind, event.get("click_count"))
    analysis = _load_recording_analysis(run_root, index) if index else None
    instruction = ""
    if isinstance(analysis, dict):
        raw_instruction = analysis.get("instruction")
        if isinstance(raw_instruction, str) and raw_instruction.strip():
            instruction = raw_instruction.strip()

    title = instruction or kind_label
    shown_index = display_index if isinstance(display_index, int) and display_index > 0 else index
    step_label = escape(f"{shown_index}.")
    kind_badge = escape(kind_label)
    time_text = escape(_timestamp_text(event.get("timestamp_utc"))) or "—"
    run_id = escape(run_root.name, quote=True)

    expected_outcome = ""
    use_expected_outcome = False
    if isinstance(analysis, dict):
        raw_outcome = analysis.get("expected_outcome")
        if isinstance(raw_outcome, str) and raw_outcome.strip():
            expected_outcome = raw_outcome.strip()
        from src.recorder.analyze import use_expected_outcome_enabled

        use_expected_outcome = use_expected_outcome_enabled(analysis)

    meta_rows: list[tuple[str, str]] = [("時間", time_text)]
    cursor = _format_xy(event.get("cursor_xy"))
    if cursor:
        meta_rows.append(("游標", escape(cursor)))
    end_xy = _format_xy(event.get("end_xy"))
    if end_xy:
        meta_rows.append(("終點", escape(end_xy)))
    focus_rect = event.get("focus_rect")
    if isinstance(focus_rect, (list, tuple)) and len(focus_rect) == 4:
        try:
            focus_text = (
                f"({int(focus_rect[0])}, {int(focus_rect[1])})–"
                f"({int(focus_rect[2])}, {int(focus_rect[3])})"
            )
        except (TypeError, ValueError):
            focus_text = str(list(focus_rect))
        meta_rows.append(("Focus rect", escape(focus_text)))
    foreground_rect = _foreground_rect_from_event_signals(
        event, after=True, run_root=run_root
    ) or (
        _foreground_rect_from_event_signals(event, after=False, run_root=run_root)
    )
    if foreground_rect is not None:
        meta_rows.append(
            (
                "Foreground rect",
                escape(
                    f"({foreground_rect[0]}, {foreground_rect[1]})–"
                    f"({foreground_rect[2]}, {foreground_rect[3]})"
                ),
            )
        )
    preview_target, preview_landmarks, preview_peers = (
        _resolve_recording_click_overlays(
            recording_root=run_root,
            event=event,
            analysis=analysis if isinstance(analysis, dict) else None,
            screenshot=None,
            use_end=False,
        )
    )
    if preview_target is not None:
        meta_rows.append(
            (
                "Target rect",
                escape(
                    f"({preview_target[0]}, {preview_target[1]})–"
                    f"({preview_target[2]}, {preview_target[3]})"
                ),
            )
        )
    if preview_peers:
        meta_rows.append(("Same-class peers", escape(str(len(preview_peers)))))
    if preview_landmarks:
        landmark_text = "、".join(
            str(item.get("label") or "")
            for item in preview_landmarks
            if isinstance(item, dict) and item.get("label")
        )
        if landmark_text:
            meta_rows.append(("Landmarks", escape(landmark_text)))
    text = event.get("text")
    if kind == "condition":
        presence = event.get("presence")
        if presence == "missing":
            meta_rows.append(("條件", "畫面上沒有"))
        elif presence == "has" or (isinstance(text, str) and text):
            meta_rows.append(("條件", "畫面上有"))
        if isinstance(text, str) and text:
            meta_rows.append(("目標", escape(text)))
        then_action = event.get("then_action")
        if isinstance(then_action, str) and then_action.strip():
            meta_rows.append(("則", escape(then_action.strip())))
    elif kind != "text_input" and isinstance(text, str) and text:
        meta_rows.append(("文字", escape(text)))
    key = event.get("key")
    if kind != "condition" and isinstance(key, str) and key:
        meta_rows.append(("按鍵", escape(key)))
    keys = event.get("keys")
    if isinstance(keys, list) and keys:
        meta_rows.append(("快捷鍵", escape("+".join(str(item) for item in keys))))
    scroll_delta = event.get("scroll_delta")
    if isinstance(scroll_delta, int):
        meta_rows.append(("捲動", escape(str(scroll_delta))))
    duration_seconds = event.get("duration_seconds")
    if isinstance(duration_seconds, (int, float)):
        meta_rows.append(("等待", escape(f"{duration_seconds} 秒")))
    window_title = event.get("target_window_title")
    if isinstance(window_title, str) and window_title.strip():
        meta_rows.append(("視窗", escape(window_title.strip())))

    # Gap after this step (from next event's elapsed / timestamps), used for
    # 「加入等待」 which inserts a wait after the current step.
    after_wait_seconds: int | None = None
    if kind != "wait" and next_event is not None:
        next_raw = next_event.get("index")
        next_index = next_raw if isinstance(next_raw, int) else None
        next_analysis = (
            _load_recording_analysis(run_root, next_index) if next_index else None
        )
        after_wait_seconds = _recording_elapsed_wait_seconds(
            event,
            next_event,
            next_analysis if isinstance(next_analysis, dict) else None,
        )
    if after_wait_seconds is not None:
        meta_rows.append(("等待", escape(f"{after_wait_seconds} 秒")))

    twin_instruction = _yolo_ocr_twin_instruction(analysis, primary=instruction)
    if twin_instruction:
        meta_rows.append(("YOLO+OCR 備援", escape(twin_instruction)))

    meta_html = "".join(f"<dt>{escape(label)}</dt><dd>{value}</dd>" for label, value in meta_rows)

    before = _resolve_recording_screenshot(str(event.get("screenshot_path") or ""), run_root)
    after: Path | None = None
    after_is_own_shot = False
    # Prefer the next event's before-shot (replay/after model). Drag keeps its
    # own release end frame for display. Typing no longer prefers a dedicated
    # OCR end JPEG over the next before.
    if kind == "drag":
        end_shot = _resolve_recording_screenshot(
            str(event.get("end_screenshot_path") or ""),
            run_root,
        )
        if end_shot is not None:
            after = end_shot
            after_is_own_shot = True
    if after is None and next_event is not None:
        after = _resolve_recording_screenshot(
            str(next_event.get("screenshot_path") or ""),
            run_root,
        )
    if after is None and next_event is None:
        # Last step: drag end already handled above; typing/other may use a
        # settle-derived end path, else the run final-after frame.
        if kind != "drag":
            end_shot = _resolve_recording_screenshot(
                str(event.get("end_screenshot_path") or ""),
                run_root,
            )
            if end_shot is not None:
                after = end_shot
                after_is_own_shot = True
        if after is None:
            after = _resolve_recording_screenshot(
                str(final_after_screenshot or ""),
                run_root,
            )
    before_focus = _focus_rect_for_screenshot(event, before, use_end=False)
    # Only bake onto this event's own end frame — never onto the next step's before.
    after_focus = (
        _focus_rect_for_screenshot(event, after, use_end=True)
        if after_is_own_shot
        else None
    )
    before_foreground = _foreground_rect_for_screenshot(
        event, before, after=False, use_end=False, run_root=run_root
    )
    # signals_after is sealed from the next gesture's before-cache when that is
    # the after image, so the after-foreground rect still matches that frame.
    after_foreground = _foreground_rect_for_screenshot(
        event,
        after,
        after=True,
        use_end=after_is_own_shot,
        run_root=run_root,
    )
    before_cursor = _local_cursor_for_screenshot(event, before, use_end=False)
    after_cursor = (
        _local_cursor_for_screenshot(event, after, use_end=True)
        if after_is_own_shot
        else None
    )
    analysis_dict = analysis if isinstance(analysis, dict) else None
    before_target, before_landmarks, before_peers = _resolve_recording_click_overlays(
        recording_root=run_root,
        event=event,
        analysis=analysis_dict,
        screenshot=before,
        use_end=False,
    )
    after_target: tuple[int, int, int, int] | None = None
    after_landmarks: list[dict[str, Any]] = []
    after_peers: list[tuple[int, int, int, int]] = []
    if after_is_own_shot and str(event.get("kind") or "") == "drag":
        after_target, after_landmarks, after_peers = (
            _resolve_recording_click_overlays(
                recording_root=run_root,
                event=event,
                analysis=analysis_dict,
                screenshot=after,
                use_end=True,
            )
        )
    shots = _render_shot_html(
        "動作前截圖",
        before,
        run_root,
        focus_rect_local=before_focus,
        cursor_xy=before_cursor,
        foreground_rect_local=before_foreground,
        target_rect_local=before_target,
        peer_rects_local=before_peers,
        landmarks=before_landmarks,
    ) + _render_shot_html(
        "動作後截圖",
        after,
        run_root,
        focus_rect_local=after_focus,
        cursor_xy=after_cursor,
        foreground_rect_local=after_foreground,
        target_rect_local=after_target,
        peer_rects_local=after_peers,
        landmarks=after_landmarks,
    )

    editor = _render_recording_step_editor_html(
        run_root=run_root,
        event=event,
        next_event=next_event,
        analysis=analysis_dict,
        instruction=instruction,
        title=title,
        expected_outcome=expected_outcome,
        use_expected_outcome=use_expected_outcome,
        after_wait_seconds=after_wait_seconds,
    )
    landmarks_html = editor["landmarks_html"]
    pick_target_html = editor["pick_target_html"]
    yolo_retry_html = editor["yolo_retry_html"]
    typed_text_html = editor["typed_text_html"]
    expected_outcome_html = editor["expected_outcome_html"]
    instruction_html = editor["instruction_html"]
    verify_conditions_html = editor["verify_conditions_html"]
    cached_tool_calls_html = editor["cached_tool_calls_html"]
    char_target_html = editor["char_target_html"]
    tool_cache_badge = editor["tool_cache_badge"]
    expected_summary = editor["expected_summary"]
    twin_summary = editor.get("twin_summary") or ""
    add_wait_html = editor["add_wait_html"]
    copy_button_html = editor["copy_button_html"]

    select_html = (
        f'<input type="checkbox" class="select-step" '
        f'aria-label="選取步驟 {step_label}" title="選取步驟">'
    )
    summary = _render_instruction_summary_html(
        controls=f"{select_html}{editor['verify_label']}",
        step_label=step_label,
        title=escape(title),
        text_extra=f"{twin_summary}{expected_summary}",
        badges=(
            f"{_recording_step_time_badge(event, next_event, stopped_at_utc)}"
            f'<span class="badge neutral">{kind_badge}</span>'
            f"{_vision_mode_summary_badges({'recording': run_root, 'event': event})}"
            f"{tool_cache_badge}"
        ),
        actions=(
            f"{copy_button_html}{add_wait_html}"
            f'<button type="button" class="add-instruction" '
            f'title="在此步驟後新增" aria-label="新增步驟">新增</button>'
            f'<button type="button" class="delete-instruction" '
            f'title="刪除指令" aria-label="刪除指令">刪除</button>'
        ),
    )
    return (
        f'<details class="instruction-group" id="event-{index}" data-run-id="{run_id}" '
        f'data-event-index="{index}" data-kind="{escape(kind, quote=True)}">'
        f"{summary}"
        f'<div class="meta" style="padding: 1rem 1.5rem 0;"><dl>{meta_html}</dl></div>'
        f'<div class="instruction-edit-panels">{instruction_html}{expected_outcome_html}</div>'
        f"{verify_conditions_html}"
        f"{cached_tool_calls_html}"
        f"{char_target_html}"
        f"{typed_text_html}"
        f"{yolo_retry_html}"
        f"{pick_target_html}"
        f"{landmarks_html}"
        f'<div class="shots" style="padding: 0 1.5rem 1rem;">{shots}</div>'
        f'<div class="collapse-row">'
        f'<button type="button" class="collapse-instruction" '
        f'title="收合" aria-label="收合">▲</button>'
        f"</div>"
        f"</details>"
    )


def _render_recording_index_row(run_root: Path, *, index_dir: Path) -> str:
    run_id = run_root.name
    html_path = run_root / _RECORDING_HTML_NAME
    has_page = html_path.is_file()
    manifest = _load_session_manifest(run_root)
    report = _load_run_report(run_root)
    run_time_raw = _resolve_recording_datetime(run_root, manifest)
    run_time = escape(run_time_raw)
    run_id_title = escape(run_id, quote=True)
    label = escape(run_id)
    label_attr = escape(run_id, quote=True)
    incomplete = not has_page or manifest is None

    event_count: int | None = None
    if isinstance(manifest, dict) and isinstance(manifest.get("event_count"), int):
        event_count = manifest["event_count"]
    elif isinstance(report, dict) and isinstance(report.get("recorded"), int):
        event_count = report["recorded"]

    analyzed_count: int | None = None
    error_count: int | None = None
    if isinstance(report, dict):
        if isinstance(report.get("cached"), int):
            analyzed_count = report["cached"]
        elif isinstance(report.get("instructions"), list):
            analyzed_count = len(report["instructions"])
        errors = report.get("errors")
        if isinstance(errors, list):
            error_count = len(errors)

    duration_raw = _recording_duration_seconds(manifest)
    duration = _format_duration_seconds(duration_raw)

    def _count_text(value: Any) -> str:
        return escape(str(value)) if isinstance(value, int) else "—"

    if has_page:
        href = escape(
            _href_relative_to_index(html_path, index_dir),
            quote=True,
        )
        name_html = f'<a href="{href}" title="{run_id_title}">{label}</a>'
    else:
        name_html = f'<span class="incomplete-recording" title="{run_id_title}">{label}</span>'
    if incomplete:
        name_html += (
            ' <span class="badge neutral" title="錄製未完成或缺少報告頁">'
            "未完成</span>"
        )

    return (
        "<tr>"
        f'<td class="select-col" data-label="選取" data-sort="">'
        f'<input type="checkbox" class="select-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'aria-label="選取錄製 {run_id_title}"></td>'
        f'<td data-label="錄製"{_sort_attr(run_id)}>{name_html}</td>'
        f'<td data-label="時間"{_sort_attr(run_time_raw)}>{run_time}</td>'
        f'<td data-label="事件"{_sort_attr(event_count)}>{_count_text(event_count)}</td>'
        f'<td data-label="已分析"{_sort_attr(analyzed_count)}>{_count_text(analyzed_count)}</td>'
        f'<td data-label="錯誤"{_sort_attr(error_count)}>{_count_text(error_count)}</td>'
        f'<td data-label="耗時"{_sort_attr(duration_raw)}>{escape(duration)}</td>'
        f'<td data-label="操作" class="actions" data-sort="">'
        f'<button type="button" class="bug-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'title="回報 bug" '
        f'aria-label="回報 bug {run_id_title}">🐛</button>'
        f'<button type="button" class="delete-run" data-run-id="{run_id_title}" '
        f'data-run-label="{label_attr}" '
        f'title="刪除錄製" aria-label="刪除錄製 {run_id_title}">🗑</button></td>'
        "</tr>"
    )


def _render_bulk_bar() -> str:
    return (
        '<div class="bulk-bar" role="toolbar" aria-label="批次操作">'
        '<span class="bulk-count">已選 0 筆</span>'
        '<button type="button" class="bulk-bug" disabled>🐛 回報選取</button>'
        '<button type="button" class="bulk-delete" disabled>🗑 刪除選取</button>'
        "</div>"
    )


def _render_runs_tab_panel(
    run_dirs: list[Path],
    *,
    tab_id: str = "runs",
    hidden: bool = False,
) -> str:
    is_smart = tab_id == "smart"
    noun = "智能模式報告" if is_smart else "報告"
    name_column = "目標" if is_smart else "執行"
    select_aria = "全選智能模式報告" if is_smart else "全選報告"
    open_hint = "點選目標開啟步驟紀錄" if is_smart else "點選執行名稱開啟步驟紀錄"
    if run_dirs:
        rows = "".join(_render_index_row(run_dir) for run_dir in run_dirs)
        intro = (
            f"共 {len(run_dirs)} 筆{noun}。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；"
            f"{open_hint}；"
            "點選欄位標題可排序；🐛 可回報 bug；"
            "垃圾桶可刪除整份報告資料夾。"
        )
        body = (
            f'<p class="intro">{intro}</p>\n'
            f"{_render_bulk_bar()}"
            '<table class="reports">'
            "<thead><tr>"
            '<th class="no-sort select-col" title="全選">'
            f'<input type="checkbox" class="select-all" aria-label="{select_aria}">'
            "</th>"
            f'<th data-type="text">{name_column}</th>'
            '<th data-type="text">時間</th>'
            '<th data-type="text">結束原因</th>'
            '<th data-type="num">步驟</th>'
            '<th data-type="num">工具</th>'
            '<th data-type="num">失敗步驟</th>'
            '<th data-type="num">失敗工具</th>'
            '<th data-type="num">耗時</th>'
            '<th class="no-sort">操作</th>'
            "</tr></thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
        )
    else:
        body = (
            f'<p class="intro">共 0 筆{noun}。完成一次'
            f'{"智能模式" if is_smart else ""}執行後，報告會出現在此列表。</p>\n'
            f'<p class="empty">尚無{noun}。完成一次'
            f'{"智能模式" if is_smart else ""}執行後，報告會出現在此列表。</p>'
        )
    hidden_attr = " hidden" if hidden else ""
    return (
        f'<section class="tab-panel" data-tab="{tab_id}" id="tab-{tab_id}"{hidden_attr}>\n'
        f"{body}\n"
        f"</section>"
    )

def _render_recordings_tab_panel(
    recording_dirs: list[Path], *, index_dir: Path
) -> str:
    if recording_dirs:
        rows = "".join(
            _render_recording_index_row(run_dir, index_dir=index_dir)
            for run_dir in recording_dirs
        )
        intro = (
            f"共 {len(recording_dirs)} 筆錄製。勾選多筆後可批次回報或刪除（按住 Shift 可連續選取）；"
            "點選錄製名稱開啟事件紀錄；未完成的錄製仍可刪除整個資料夾；"
            "點選欄位標題可排序；🐛 可回報 bug；"
            "垃圾桶可刪除整份錄製資料夾。"
        )
        body = (
            f'<p class="intro">{intro}</p>\n'
            f"{_render_bulk_bar()}"
            '<table class="reports">'
            "<thead><tr>"
            '<th class="no-sort select-col" title="全選">'
            '<input type="checkbox" class="select-all" aria-label="全選錄製">'
            "</th>"
            '<th data-type="text">錄製</th>'
            '<th data-type="text">時間</th>'
            '<th data-type="num">事件</th>'
            '<th data-type="num">已分析</th>'
            '<th data-type="num">錯誤</th>'
            '<th data-type="num">耗時</th>'
            '<th class="no-sort">操作</th>'
            "</tr></thead>"
            f"<tbody>{rows}</tbody>"
            "</table>"
        )
    else:
        body = (
            '<p class="intro">共 0 筆錄製。完成一次錄製後，紀錄會出現在此列表。</p>\n'
            '<p class="empty">尚無錄製。完成一次錄製後，紀錄會出現在此列表。</p>'
        )
    return (
        f'<section class="tab-panel" data-tab="recordings" id="tab-recordings" hidden>\n'
        f"{body}\n"
        f"</section>"
    )


def _recording_page_sources(run_dir: Path) -> list[Path]:
    """Files that change the contents of ``recording_steps.html``."""
    sources = [Path(__file__), run_dir / "session.json"]
    sources.extend(recording_event_json_paths(run_dir))
    for folder_name, pattern in (("analysis", "event_*.json"), ("yolo_ocr", "*.json")):
        folder = run_dir / folder_name
        if folder.is_dir():
            sources.extend(path for path in folder.glob(pattern) if path.is_file())
    return sources


def _recording_page_is_current(run_dir: Path) -> bool:
    """True when ``recording_steps.html`` is at least as new as its inputs."""
    html_path = recording_html_path(run_dir)
    try:
        html_mtime = html_path.stat().st_mtime
    except OSError:
        return False
    newest = 0.0
    for source in _recording_page_sources(run_dir):
        try:
            newest = max(newest, source.stat().st_mtime)
        except OSError:
            continue
    return html_mtime >= newest


def _backfill_recording_html(runs_root: Path) -> None:
    for run_dir in _iter_recording_source_dirs(runs_root):
        if _recording_page_is_current(run_dir):
            continue
        write_recording_html_from_run(run_dir, update_index=False)


def _write_reports_index_redirect(index_dir: Path, primary_runs_root: Path) -> Path:
    """Point a recordings-dir ``index.html`` at the index that lists every report."""
    href = _href_relative_to_index(runs_index_html_path(primary_runs_root), index_dir)
    target = f"{href}#recordings"
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        f'<meta http-equiv="refresh" content="0; url={target}">\n'
        "<title>工作階段報告列表</title>\n"
        "</head>\n<body>\n"
        f'<p><a href="{target}">前往報告列表</a></p>\n'
        "</body>\n</html>\n"
    )
    path = runs_index_html_path(index_dir)
    path.write_text(html, encoding="utf-8")
    return path


def write_runs_index_html(
    runs_root: Path,
    *,
    recordings_root: Path | None = None,
    backfill: bool = True,
) -> Path:
    """Build ``index.html`` with tabs for agent runs, smart mode, and recordings.

    ``backfill`` rewrites a recording page only when it is missing or older than
    that recording's data or this module. Pass ``backfill=False`` to leave
    recording pages untouched.
    """
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    primary_runs_root = _primary_runs_index_root(runs_root)
    if primary_runs_root is not None:
        return _write_reports_index_redirect(runs_root, primary_runs_root)
    if recordings_root is None:
        recordings_root = _default_recordings_root_for_index(runs_root)
    else:
        recordings_root = Path(recordings_root)
    recordings_root.mkdir(parents=True, exist_ok=True)

    if backfill:
        _backfill_recording_html(runs_root)
        if recordings_root.resolve() != runs_root.resolve():
            _backfill_recording_html(recordings_root)

    run_dirs = _iter_report_run_dirs(runs_root)
    smart_dirs = _iter_smart_report_run_dirs(runs_root)
    recording_dirs = _merge_recording_report_dirs(runs_root, recordings_root)
    tabs = (
        '<nav class="tabs" role="tablist" aria-label="報告類型">'
        '<button type="button" class="active" data-tab="runs" role="tab" aria-selected="true"'
        ' aria-controls="tab-runs">執行報告</button>'
        '<button type="button" data-tab="smart" role="tab" aria-selected="false"'
        ' aria-controls="tab-smart">智能模式</button>'
        '<button type="button" data-tab="recordings" role="tab" aria-selected="false"'
        ' aria-controls="tab-recordings">錄製紀錄</button>'
        "</nav>"
    )
    body = (
        f"{tabs}\n"
        f"{_render_runs_tab_panel(run_dirs)}\n"
        f"{_render_runs_tab_panel(smart_dirs, tab_id='smart', hidden=True)}\n"
        f"{_render_recordings_tab_panel(recording_dirs, index_dir=runs_root)}\n"
    )
    script = f"<script>\n{_INDEX_SCRIPT}\n</script>\n"
    title = "工作階段報告列表"
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{escape(title)}</title>\n"
        f"<style>\n{_INDEX_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        f"<h1>{escape(title)}</h1>\n"
        f"{body}"
        f"{script}"
        "</body>\n</html>\n"
    )

    path = runs_index_html_path(runs_root)
    path.write_text(html, encoding="utf-8")
    return path


def _resolve_session_title(run_root: Path) -> str:
    """Build the page title from source script name and run datetime."""
    report = _load_run_report(run_root)
    script_name = _resolve_index_script_name(run_root, report)
    run_time = _resolve_index_run_datetime(run_root, report)
    if run_time and run_time != "—":
        return f"{script_name} · {run_time}"
    return script_name


def _resolve_recording_title(run_root: Path) -> str:
    manifest = _load_session_manifest(run_root)
    run_time = _resolve_recording_datetime(run_root, manifest)
    if run_time and run_time != "—":
        return f"{run_root.name} · {run_time}"
    return run_root.name


def _render_smart_cycles_html(
    report: dict[str, Any],
    *,
    run_root: Path,
    instruction_groups: list[dict[str, Any]],
) -> str:
    cycles = report.get("smart_cycles")
    if not isinstance(cycles, list) or not cycles:
        return ""
    goal = report.get("smart_goal")
    goal_html = (
        f'<p class="intro">智能模式目標：{escape(str(goal))}</p>\n'
        if isinstance(goal, str) and goal.strip()
        else ""
    )
    blocks: list[str] = [goal_html, '<section class="smart-cycles"><h2>Plan → Act → Verify</h2>']
    actor_group_index = 0
    shown = 0
    for cycle in cycles:
        if not isinstance(cycle, dict):
            continue
        shown += 1
        number = cycle.get("cycle", "?")
        plan = cycle.get("plan") if isinstance(cycle.get("plan"), dict) else {}
        act = cycle.get("act") if isinstance(cycle.get("act"), dict) else {}
        verify = cycle.get("verify") if isinstance(cycle.get("verify"), dict) else {}
        instruction = plan.get("instruction") or act.get("instruction") or "—"
        verify_branch = verify.get("branch") or "—"
        act_ok = act.get("ok")
        badge = "ok" if act_ok else ("fail" if act_ok is False else "neutral")
        tools_html = ""
        if act:
            group = (
                instruction_groups[actor_group_index]
                if actor_group_index < len(instruction_groups)
                else None
            )
            actor_group_index += 1
            if isinstance(group, dict):
                operations = (
                    group.get("operations") if isinstance(group.get("operations"), list) else []
                )
                operation_count = len(operations)
                if operations:
                    live_ops = _with_prior_live_overlay_args(operations)
                    items = "".join(
                        _render_hand_operation_html(run_root=run_root, operation=operation)
                        for operation in live_ops
                    )
                    operations_html = f'<ul class="hand-ops">{items}</ul>'
                else:
                    operations_html = (
                        '<p class="args-empty" style="padding: 1rem 1.5rem;">'
                        "（無手部動作）</p>"
                    )
                tools_html = (
                    f'<div class="executed-tools">'
                    f"<h3>Executed tools ({operation_count})</h3>"
                    f"{operations_html}"
                    f"</div>"
                )
        blocks.append(
            f'<details class="instruction-group" id="smart-cycle-{shown}">'
            f"<summary>"
            f'<span class="instruction-number">{escape(str(number))}.</span>'
            f'<span class="instruction-title">{escape(str(instruction))}</span>'
            f'<span class="badge {badge}">{escape(str(verify_branch))}</span>'
            f"</summary>"
            f'<div class="meta smart-cycle-meta"><dl>'
            f"<dt>Plan</dt><dd>{escape(str(plan.get('rationale') or plan.get('status') or '—'))}</dd>"
            f"<dt>Expected</dt><dd>{escape(str(plan.get('expected_outcome') or '—'))}</dd>"
            f"<dt>Act</dt><dd>{escape(str(act.get('reason') or ('ok' if act_ok else 'fail' if act_ok is False else '—')))}</dd>"
            f"<dt>Verify</dt><dd>{escape(str(verify.get('reason') or verify.get('outcome') or '—'))}</dd>"
            f"<dt>Updated state</dt><dd>{escape(str(verify.get('updated_state') or '—'))}</dd>"
            f"</dl></div>"
            f"{tools_html}"
            f"</details>"
        )
    blocks.append("</section>")
    return "\n".join(blocks)


def _format_seconds_precise(value: Any) -> str:
    if not isinstance(value, (int, float)):
        return "—"
    seconds = max(0.0, float(value))
    if seconds >= 60:
        minutes = int(seconds // 60)
        rem = seconds - minutes * 60
        return f"{minutes}m {rem:.1f}s"
    return f"{seconds:.2f}s"


def _step_gap_after_seconds(step: dict[str, Any], next_step: dict[str, Any] | None) -> float | None:
    """Idle wall time after ``step`` until ``next_step`` starts, if known."""
    raw = step.get("gap_after_seconds")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return max(0.0, float(raw))
    if next_step is None:
        return None
    timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
    next_timing = (
        next_step.get("timing") if isinstance(next_step.get("timing"), dict) else {}
    )
    finished = timing.get("finished_at_utc")
    started = next_timing.get("started_at_utc")
    if not isinstance(finished, str) or not isinstance(started, str):
        return None
    try:
        finished_dt = datetime.fromisoformat(finished.replace("Z", "+00:00"))
        started_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
    except ValueError:
        return None
    return round(max(0.0, (started_dt - finished_dt).total_seconds()), 3)


def _format_roi_xywh(raw: Any) -> str | None:
    """Format an image-local ``[x, y, w, h]`` ROI for time-profile labels."""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x, y, w, h = (int(v) for v in raw)
    except (TypeError, ValueError):
        return None
    return f"ROI xywh=({x}, {y}, {w}, {h})"


def _format_detail_ocr_reuse_meta(detail: dict[str, Any]) -> str:
    """HTML snippet for OCR reuse and UIA text-assist counts on an OCR row."""
    parts: list[str] = []
    reused = detail.get("ocr_reused")
    fresh = detail.get("ocr_fresh")
    if isinstance(reused, int) and not isinstance(reused, bool):
        parts.append(f"skipped {int(reused)}")
        if isinstance(fresh, int) and not isinstance(fresh, bool):
            parts.append(f"read {int(fresh)}")
    orphans = detail.get("uia_text_orphans")
    uia_skipped = detail.get("uia_text_ocr_skipped")
    if isinstance(orphans, int) and not isinstance(orphans, bool):
        parts.append(f"UIA orphans +{int(orphans)}")
    if isinstance(uia_skipped, int) and not isinstance(uia_skipped, bool):
        parts.append(f"UIA text skipped OCR {int(uia_skipped)}")
    if not parts:
        return ""
    return f'<span class="roi-meta">{escape(" · ".join(parts))}</span>'


def _format_detail_roi_meta(detail: dict[str, Any]) -> str:
    """HTML snippet describing YOLO/OCR ROI rectangles on a detail row."""
    parts: list[str] = []
    rois_raw = detail.get("rois")
    if isinstance(rois_raw, list) and len(rois_raw) > 1:
        formatted = [_format_roi_xywh(item) for item in rois_raw]
        labeled = [item for item in formatted if item]
        if labeled:
            parts.append("; ".join(labeled))
    else:
        single = _format_roi_xywh(detail.get("roi"))
        if single is None and isinstance(rois_raw, list) and rois_raw:
            single = _format_roi_xywh(rois_raw[0])
        if single is not None:
            parts.append(single)
    pad = detail.get("roi_pad")
    if isinstance(pad, (int, float)) and parts:
        parts.append(f"pad={int(pad)}")
    if not parts:
        return ""
    return f'<span class="roi-meta">{escape(" · ".join(parts))}</span>'


def _percent_of(part: float, total: float) -> float:
    if total <= 0:
        return 0.0
    return round(100.0 * part / total, 1)


def _render_percent_bar(pct: float) -> str:
    width = max(0.0, min(100.0, float(pct)))
    return (
        f'<span class="time-profile-bar" title="{width:.1f}%">'
        f'<span style="width:{width:.1f}%"></span></span>'
    )


def _yolo_ocr_seconds_from_payload(payload: dict[str, Any]) -> tuple[float | None, float | None]:
    """Prefer ``*_s`` fields, then fall back to ``*_elapsed_ms``."""
    yolo_s: float | None = None
    ocr_s: float | None = None
    yolo_raw = payload.get("yolo_s")
    if isinstance(yolo_raw, (int, float)) and not isinstance(yolo_raw, bool):
        yolo_s = float(yolo_raw)
    else:
        yolo_ms = payload.get("yolo_elapsed_ms")
        if isinstance(yolo_ms, (int, float)) and not isinstance(yolo_ms, bool):
            yolo_s = float(yolo_ms) / 1000.0
    ocr_raw = payload.get("ocr_s")
    if isinstance(ocr_raw, (int, float)) and not isinstance(ocr_raw, bool):
        ocr_s = float(ocr_raw)
    else:
        ocr_ms = payload.get("ocr_elapsed_ms")
        if isinstance(ocr_ms, (int, float)) and not isinstance(ocr_ms, bool):
            ocr_s = float(ocr_ms) / 1000.0
    return yolo_s, ocr_s


def _load_yolo_ocr_timings(run_root: Path) -> dict[str, Any]:
    """Sum YOLO/OCR elapsed seconds from ``yolo_ocr/*.json`` when present."""
    folder = run_root / "yolo_ocr"
    if not folder.is_dir():
        return {"file_count": 0, "yolo_seconds": 0.0, "ocr_seconds": 0.0, "has_data": False}

    yolo_seconds = 0.0
    ocr_seconds = 0.0
    file_count = 0
    has_data = False
    for path in sorted(folder.glob("*.json")):
        payload = _load_json_dict(path)
        if payload is None:
            continue
        file_count += 1
        yolo_s, ocr_s = _yolo_ocr_seconds_from_payload(payload)
        if yolo_s is not None:
            yolo_seconds += yolo_s
            has_data = True
        if ocr_s is not None:
            ocr_seconds += ocr_s
            has_data = True
    return {
        "file_count": file_count,
        "yolo_seconds": round(yolo_seconds, 3),
        "ocr_seconds": round(ocr_seconds, 3),
        "has_data": has_data,
    }


def _render_report_page_nav(
    *,
    nav_href: str,
    run_id: str,
    kind_label: str,
    run_label: str | None = None,
    include_rebuild: bool = False,
) -> str:
    """Back link plus optional rebuild and delete-this-folder controls."""
    label = run_label if run_label is not None else run_id
    run_id_attr = escape(run_id, quote=True)
    label_attr = escape(label, quote=True)
    kind_attr = escape(kind_label, quote=True)
    href_attr = escape(nav_href, quote=True)
    rebuild = ""
    if include_rebuild:
        rebuild = (
            f'<button type="button" class="rebuild-page" '
            f'data-run-id="{run_id_attr}" '
            f'title="依目前分析重新產生報告頁" '
            f'aria-label="重新產生報告">'
            f"重新產生報告</button>"
        )
    return (
        '<p class="nav">'
        f'<a href="{href_attr}">← 報告列表</a>'
        f'<span class="nav-actions">'
        f"{rebuild}"
        f'<button type="button" class="delete-page" '
        f'data-run-id="{run_id_attr}" '
        f'data-run-label="{label_attr}" '
        f'data-kind-label="{kind_attr}" '
        f'data-index-href="{href_attr}" '
        f'title="刪除{escape(kind_label)}" '
        f'aria-label="刪除{escape(kind_label)} {escape(label)}">'
        f"🗑 刪除{escape(kind_label)}</button>"
        f"</span>"
        "</p>\n"
    )


def _render_page_tabs_nav(*, active: str = "steps", include_playback: bool = False) -> str:
    steps_active = " active" if active == "steps" else ""
    profile_active = " active" if active == "profile" else ""
    steps_selected = "true" if active == "steps" else "false"
    profile_selected = "true" if active == "profile" else "false"
    playback = ""
    if include_playback:
        playback_active = " active" if active == "playback" else ""
        playback_selected = "true" if active == "playback" else "false"
        playback = (
            f'<button type="button" class="{playback_active.strip()}" data-tab="playback" role="tab" '
            f'aria-selected="{playback_selected}" aria-controls="tab-playback">播放</button>'
        )
    return (
        '<nav class="tabs" role="tablist" aria-label="報告內容">'
        f'<button type="button" class="{steps_active.strip()}" data-tab="steps" role="tab" '
        f'aria-selected="{steps_selected}" aria-controls="tab-steps">步驟</button>'
        f'<button type="button" class="{profile_active.strip()}" data-tab="profile" role="tab" '
        f'aria-selected="{profile_selected}" aria-controls="tab-profile">時間分析</button>'
        f"{playback}"
        "</nav>"
    )


def _render_summary_cards(cards: list[tuple[str, str]]) -> str:
    if not cards:
        return ""
    items = "".join(
        f'<div class="time-profile-card">'
        f'<p class="label">{escape(label)}</p>'
        f'<p class="value">{escape(value)}</p>'
        f"</div>"
        for label, value in cards
    )
    return f'<div class="time-profile-summary">{items}</div>'


def _render_category_breakdown_table(
    rows: list[tuple[str, float]],
    *,
    total_seconds: float | None,
) -> str:
    if not rows:
        return ""
    base = float(total_seconds) if isinstance(total_seconds, (int, float)) and total_seconds > 0 else 0.0
    if base <= 0:
        base = sum(max(0.0, seconds) for _, seconds in rows)
    body_rows: list[str] = []
    for label, seconds in rows:
        pct = _percent_of(seconds, base) if base > 0 else 0.0
        body_rows.append(
            "<tr>"
            f"<td>{escape(label)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(seconds))}</td>'
            f'<td class="num">{pct:.1f}%</td>'
            f"<td>{_render_percent_bar(pct)}</td>"
            "</tr>"
        )
    return (
        "<h2>類別總覽</h2>\n"
        '<table class="time-profile-table">'
        "<thead><tr>"
        '<th>類別</th><th class="num">時間</th><th class="num">占比</th><th>分布</th>'
        "</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        "</table>"
    )


def _render_session_time_profile_html(run_root: Path, report: dict[str, Any]) -> str:
    steps_raw = report.get("steps")
    steps = [step for step in steps_raw if isinstance(step, dict)] if isinstance(steps_raw, list) else []
    summary = report.get("summary") if isinstance(report.get("summary"), dict) else {}
    vision = _load_yolo_ocr_timings(run_root)

    has_step_timing = any(
        isinstance(step.get("timing_summary"), dict)
        or (
            isinstance(step.get("timing"), dict)
            and isinstance(step["timing"].get("duration_seconds"), (int, float))
        )
        for step in steps
    )
    if not has_step_timing and not vision["has_data"]:
        return (
            '<div class="time-profile">'
            '<p class="empty">尚無時間資料。</p>'
            "</div>"
        )

    total_seconds = summary.get("total_duration_seconds")
    if not isinstance(total_seconds, (int, float)):
        total_seconds = None
    step_count = summary.get("step_count")
    if not isinstance(step_count, int):
        step_count = len(steps)
    avg_seconds = summary.get("avg_step_seconds")
    if not isinstance(avg_seconds, (int, float)) and isinstance(total_seconds, (int, float)) and step_count:
        avg_seconds = round(float(total_seconds) / step_count, 3)
    failed_steps = summary.get("failed_step_count")
    if not isinstance(failed_steps, int):
        failed_steps = 0

    gap_seconds = summary.get("inter_step_gap_seconds")
    if not isinstance(gap_seconds, (int, float)):
        gap_rolled = 0.0
        gap_found = False
        for index, step in enumerate(steps):
            next_step = steps[index + 1] if index + 1 < len(steps) else None
            gap = _step_gap_after_seconds(step, next_step)
            if gap is None:
                continue
            gap_rolled += gap
            gap_found = True
        gap_seconds = round(gap_rolled, 3) if gap_found else None
    avg_gap_seconds = summary.get("avg_inter_step_gap_seconds")
    if (
        not isinstance(avg_gap_seconds, (int, float))
        and isinstance(gap_seconds, (int, float))
        and len(steps) > 1
    ):
        avg_gap_seconds = round(float(gap_seconds) / (len(steps) - 1), 3)

    cards: list[tuple[str, str]] = [
        ("總時間", _format_seconds_precise(total_seconds) if total_seconds is not None else "—"),
        ("步驟數", str(step_count)),
        ("平均每步", _format_seconds_precise(avg_seconds) if isinstance(avg_seconds, (int, float)) else "—"),
    ]
    if isinstance(gap_seconds, (int, float)):
        cards.append(("步驟間隙合計", _format_seconds_precise(gap_seconds)))
    if isinstance(avg_gap_seconds, (int, float)):
        cards.append(("平均間隙", _format_seconds_precise(avg_gap_seconds)))
    if failed_steps:
        cards.append(("失敗步驟", str(failed_steps)))
    if vision["has_data"]:
        cards.append(("YOLO 檔案數", str(vision["file_count"])))

    category_keys = [
        ("execution_llm_seconds", "執行 LLM"),
        ("verify_llm_seconds", "驗證 LLM"),
        ("tool_execution_seconds", "工具執行"),
        ("screenshot_seconds", "截圖 / 準備"),
        ("waiting_seconds", "等待"),
        ("other_seconds", "其他 / 未分類"),
    ]
    category_rows: list[tuple[str, float]] = []
    for key, label in category_keys:
        value = summary.get(key)
        if isinstance(value, (int, float)):
            category_rows.append((label, float(value)))
        else:
            rolled = 0.0
            found = False
            for step in steps:
                timing_summary = step.get("timing_summary")
                if not isinstance(timing_summary, dict):
                    continue
                raw = timing_summary.get(key)
                if isinstance(raw, (int, float)):
                    rolled += float(raw)
                    found = True
            if found:
                category_rows.append((label, round(rolled, 3)))

    if isinstance(gap_seconds, (int, float)):
        category_rows.append(("步驟間隙", float(gap_seconds)))

    if vision["has_data"]:
        category_rows.append(("YOLO（yolo_ocr）", float(vision["yolo_seconds"])))
        category_rows.append(("OCR（yolo_ocr）", float(vision["ocr_seconds"])))

    ranked: list[tuple[int, dict[str, Any], float]] = []
    for index, step in enumerate(steps, start=1):
        timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
        timing_summary = (
            step.get("timing_summary") if isinstance(step.get("timing_summary"), dict) else {}
        )
        duration = timing_summary.get("total_seconds")
        if not isinstance(duration, (int, float)):
            duration = timing.get("duration_seconds")
        if isinstance(duration, (int, float)):
            ranked.append((index, step, float(duration)))
    ranked.sort(key=lambda item: item[2], reverse=True)

    slowest_html = ""
    if ranked:
        top = ranked[: min(5, len(ranked))]
        rows_html = []
        for index, step, duration in top:
            goal = step.get("goal") if isinstance(step.get("goal"), str) else ""
            goal_text = goal.strip() or "—"
            if len(goal_text) > 80:
                goal_text = goal_text[:77] + "…"
            rows_html.append(
                "<tr>"
                f'<td class="num">{index}</td>'
                f"<td>{escape(goal_text)}</td>"
                f'<td class="num">{escape(_format_seconds_precise(duration))}</td>'
                "</tr>"
            )
        slowest_html = (
            "<h2>最慢步驟</h2>\n"
            '<table class="time-profile-table">'
            '<thead><tr><th class="num">#</th><th>指令</th><th class="num">時間</th></tr></thead>'
            f"<tbody>{''.join(rows_html)}</tbody>"
            "</table>"
        )

    per_step_parts: list[str] = []
    for index, step in enumerate(steps, start=1):
        goal = step.get("goal") if isinstance(step.get("goal"), str) else ""
        goal_text = goal.strip() or "—"
        if len(goal_text) > 100:
            goal_text = goal_text[:97] + "…"
        timing = step.get("timing") if isinstance(step.get("timing"), dict) else {}
        timing_summary = (
            step.get("timing_summary") if isinstance(step.get("timing_summary"), dict) else {}
        )
        total = timing_summary.get("total_seconds")
        if not isinstance(total, (int, float)):
            total = timing.get("duration_seconds")
        meta_bits = [_format_seconds_precise(total) if isinstance(total, (int, float)) else "—"]
        for key, short in (
            ("execution_llm_seconds", "執行LLM"),
            ("verify_llm_seconds", "驗證LLM"),
            ("tool_execution_seconds", "工具"),
            ("screenshot_seconds", "截圖"),
            ("waiting_seconds", "等待"),
            ("other_seconds", "其他"),
        ):
            value = timing_summary.get(key)
            if isinstance(value, (int, float)) and value > 0:
                meta_bits.append(f"{short} {_format_seconds_precise(value)}")
        profile = step.get("time_profile")
        phase_rows = ""
        if isinstance(profile, list) and profile:
            phase_body = []
            for entry in profile:
                if not isinstance(entry, dict):
                    continue
                label = (
                    entry.get("label")
                    if isinstance(entry.get("label"), str)
                    else str(entry.get("kind") or "—")
                )
                kind = entry.get("kind") if isinstance(entry.get("kind"), str) else "—"
                duration = entry.get("duration_seconds")
                phase_body.append(
                    "<tr>"
                    f"<td>{escape(kind)}</td>"
                    f"<td>{escape(label)}</td>"
                    f'<td class="num">{escape(_format_seconds_precise(duration))}</td>'
                    "</tr>"
                )
                details = entry.get("details")
                if isinstance(details, list):
                    for detail in details:
                        if not isinstance(detail, dict):
                            continue
                        detail_kind = (
                            detail.get("kind")
                            if isinstance(detail.get("kind"), str)
                            else "—"
                        )
                        detail_label = (
                            detail.get("label")
                            if isinstance(detail.get("label"), str)
                            else str(detail_kind)
                        )
                        detail_duration = detail.get("duration_seconds")
                        roi_meta = _format_detail_roi_meta(detail)
                        reuse_meta = _format_detail_ocr_reuse_meta(detail)
                        phase_body.append(
                            '<tr class="time-profile-detail">'
                            f"<td>{escape(detail_kind)}</td>"
                            f"<td>↳ {escape(detail_label)}{roi_meta}{reuse_meta}</td>"
                            f'<td class="num">'
                            f"{escape(_format_seconds_precise(detail_duration))}"
                            "</td>"
                            "</tr>"
                        )
            if phase_body:
                phase_rows = (
                    '<table class="time-profile-table phase-table">'
                    '<thead><tr><th>階段</th><th>說明</th><th class="num">時間</th></tr></thead>'
                    f"<tbody>{''.join(phase_body)}</tbody>"
                    "</table>"
                )
        if not phase_rows:
            phase_rows = (
                '<p class="empty" style="padding:0 1rem 1rem;">此步驟沒有細部時間剖面。</p>'
            )
        per_step_parts.append(
            f'<details class="time-profile-step">'
            f"<summary>"
            f"<span>步驟 {index} · {escape(goal_text)}</span>"
            f'<span class="step-meta">{escape(" · ".join(meta_bits))}</span>'
            f"</summary>"
            f"{phase_rows}"
            f"</details>"
        )
        next_step = steps[index] if index < len(steps) else None
        gap_after = _step_gap_after_seconds(step, next_step)
        if gap_after is not None and next_step is not None:
            per_step_parts.append(
                f'<div class="time-profile-gap">'
                f"<span>步驟間隙 {index} → {index + 1}</span>"
                f'<span class="gap-meta">{escape(_format_seconds_precise(gap_after))}</span>'
                f"</div>"
            )

    note = (
        '<p class="time-profile-note">'
        "執行 / 驗證 LLM、工具與截圖時間來自步驟訊息時間戳；"
        "「等待」含本步固定間隔或 window-verify 輪詢從牆鐘剩餘拆出的部分；"
        "舊 run 若仍有 deferred_settle 標記亦計入；"
        "不與「其他」重複計算；"
        "「步驟間隙」是上一步 finished_at 到下一步 started_at 的牆鐘空檔（不計入任一步的 duration）；"
        "move_mouse 與 drag 工具列會展開 YOLO / OCR / 選取等內部階段"
        "（drag 分起點與終點，來自工具結果的 timing）；"
        "YOLO / Input line refine / UIA input refine / OCR 列會附帶影像座標 ROI xywh"
        "（視窗閘控區域，若有）；"
        "OCR 列另附 skipped / read 物件數（略過的與新讀的，若有），"
        "以及 UIA orphans（多出的 UIA 文字）與 UIA text skipped OCR"
        "（已有 UIA 標籤而略過 OCR 的 YOLO 文字框數，若有）；"
        "YOLO / OCR（yolo_ocr）合計來自本 run 的 <code>yolo_ocr/</code> sidecar（若有），"
        "為整次執行合計，未對應到單一指令。"
        "</p>"
    )
    per_step_section = (
        ("<h2>逐步明細</h2>\n" + "\n".join(per_step_parts)) if per_step_parts else ""
    )
    return (
        '<div class="time-profile">'
        f"{note}"
        f"{_render_summary_cards(cards)}"
        f"{_render_category_breakdown_table(category_rows, total_seconds=total_seconds if isinstance(total_seconds, (int, float)) else None)}"
        f"{slowest_html}"
        f"{per_step_section}"
        "</div>"
    )


def _recording_float_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if value < 0:
        return None
    return float(value)


def _time_profile_duration_by_kind(
    profile: list[Any] | None,
    kind: str,
) -> float | None:
    if not isinstance(profile, list):
        return None
    total = 0.0
    found = False
    for entry in profile:
        if not isinstance(entry, dict) or entry.get("kind") != kind:
            continue
        duration = _recording_float_seconds(entry.get("duration_seconds"))
        if duration is None:
            continue
        total += duration
        found = True
    return round(total, 3) if found else None


def _findall_s_from_analysis_or_event(
    profile: list[Any] | None,
    event: dict[str, Any] | None,
) -> float | None:
    """Recording-time FindAll elapsed: analysis vision entry, else event snapshot."""
    if isinstance(profile, list):
        for entry in profile:
            if not isinstance(entry, dict) or entry.get("kind") != "vision":
                continue
            findall_s = _recording_float_seconds(entry.get("findall_s"))
            if findall_s is not None:
                return findall_s
    if isinstance(event, dict):
        snap = event.get("uia_snapshot")
        if isinstance(snap, dict):
            return _recording_float_seconds(snap.get("findall_s"))
    return None


def _render_recording_analysis_timing_html(
    run_root: Path,
    events: list[dict[str, Any]],
) -> str:
    """Render wall-clock / per-event timings for the analyze pass."""
    report = _load_run_report(run_root)
    analysis_timing = (
        report.get("analysis_timing") if isinstance(report, dict) else None
    )
    vision_files = _load_yolo_ocr_timings(run_root)

    event_rows: list[dict[str, Any]] = []
    vision_sum = 0.0
    vision_count = 0
    instruction_sum = 0.0
    instruction_count = 0
    text_choice_sum = 0.0
    text_choice_count = 0
    findall_sum = 0.0
    findall_count = 0
    for index, event in enumerate(events):
        event_index = event.get("index")
        if not isinstance(event_index, int):
            event_index = index + 1
        analysis = _load_recording_analysis(run_root, event_index)
        instruction = ""
        profile = None
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str):
                instruction = raw_instruction.strip()
            profile = analysis.get("time_profile")
        vision_s = _time_profile_duration_by_kind(profile, "vision")
        text_s = _time_profile_duration_by_kind(profile, "text_choice_llm")
        instruction_s = _time_profile_duration_by_kind(profile, "instruction")
        findall_s = _findall_s_from_analysis_or_event(profile, event)
        if vision_s is not None:
            vision_sum += vision_s
            vision_count += 1
        if text_s is not None:
            text_choice_sum += text_s
            text_choice_count += 1
        if instruction_s is not None:
            instruction_sum += instruction_s
            instruction_count += 1
        if findall_s is not None:
            findall_sum += findall_s
            findall_count += 1
        event_rows.append(
            {
                "index": event_index,
                "instruction": instruction or "—",
                "vision": vision_s,
                "findall": findall_s,
                "text_choice": text_s,
                "instruction_s": instruction_s,
            }
        )

    has_analysis_timing = isinstance(analysis_timing, dict) and bool(
        analysis_timing.get("phases") or analysis_timing.get("duration_seconds") is not None
    )
    has_event_timing = any(
        row["vision"] is not None
        or row["findall"] is not None
        or row["text_choice"] is not None
        or row["instruction_s"] is not None
        for row in event_rows
    )
    if not has_analysis_timing and not has_event_timing and not vision_files["has_data"]:
        return ""

    cards: list[tuple[str, str]] = []
    category_rows: list[tuple[str, float]] = []
    total_seconds: float | None = None
    if has_analysis_timing and isinstance(analysis_timing, dict):
        total_raw = analysis_timing.get("duration_seconds")
        if isinstance(total_raw, (int, float)):
            total_seconds = float(total_raw)
        cards.append(
            (
                "分析總長",
                _format_seconds_precise(total_seconds)
                if total_seconds is not None
                else "—",
            )
        )
        summary = analysis_timing.get("summary")
        if isinstance(summary, dict):
            for key, label in (
                ("vision_seconds", "視覺階段"),
                ("text_choice_seconds", "文字選擇"),
                ("instruction_seconds", "指令生成"),
                ("yolo_ocr_retry_seconds", "YOLO/OCR 重試"),
                ("assemble_seconds", "寫入分析"),
                ("coalesce_seconds", "事件合併"),
                ("tool_cache_rebuild_seconds", "工具快取"),
            ):
                value = summary.get(key)
                if isinstance(value, (int, float)):
                    category_rows.append((label, float(value)))
        phases = analysis_timing.get("phases")
        if not category_rows and isinstance(phases, list):
            for phase in phases:
                if not isinstance(phase, dict):
                    continue
                label = phase.get("label") or phase.get("kind") or "phase"
                duration = _recording_float_seconds(phase.get("duration_seconds"))
                if duration is None:
                    continue
                category_rows.append((str(label), duration))

    if findall_count:
        cards.append(("FindAll 合計 (錄製)", _format_seconds_precise(findall_sum)))
    if vision_count:
        cards.append(("視覺合計 (事件)", _format_seconds_precise(vision_sum)))
    if instruction_count:
        cards.append(("指令合計 (事件)", _format_seconds_precise(instruction_sum)))
    if text_choice_count:
        cards.append(("文字選擇合計", _format_seconds_precise(text_choice_sum)))
    if vision_files["has_data"]:
        cards.append(("YOLO 檔案數", str(vision_files["file_count"])))
        category_rows.append(("YOLO（yolo_ocr）", float(vision_files["yolo_seconds"])))
        category_rows.append(("OCR（yolo_ocr）", float(vision_files["ocr_seconds"])))

    table_rows: list[str] = []
    for row in event_rows:
        instruction = row["instruction"]
        if len(instruction) > 80:
            instruction = instruction[:77] + "…"
        table_rows.append(
            "<tr>"
            f'<td class="num">{row["index"]}</td>'
            f"<td>{escape(instruction)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(row["findall"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["vision"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["text_choice"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["instruction_s"]))}</td>'
            "</tr>"
        )

    note = (
        '<p class="time-profile-note">'
        "以下是「錄製分析」過程的耗時：FindAll 為錄製當下的 UIA 列舉耗時（寫在 "
        "uia_snapshot），視覺階段（含 UIA / YOLO+OCR 或快取命中）、"
        "文字選擇 LLM、以及指令生成（決定性規則或 LLM）。"
        "階段時間是 wall-clock；各事件合計在平行執行時可能大於階段時間。"
        "</p>"
    )
    parts = [
        '<div class="time-profile analysis-time-profile">',
        "<h2>分析過程時間</h2>",
        note,
    ]
    if cards:
        parts.append(_render_summary_cards(cards))
    if category_rows:
        parts.append(
            _render_category_breakdown_table(
                category_rows,
                total_seconds=total_seconds,
            )
        )
    if table_rows:
        parts.append("<h3>各事件分析耗時</h3>")
        parts.append(
            '<table class="time-profile-table">'
            "<thead><tr>"
            '<th class="num">#</th><th>指令</th>'
            '<th class="num">FindAll</th><th class="num">視覺</th>'
            '<th class="num">文字選擇</th><th class="num">指令</th>'
            "</tr></thead>"
            f"<tbody>{''.join(table_rows)}</tbody>"
            "</table>"
        )
    parts.append("</div>")
    return "\n".join(parts)


def _render_recording_time_profile_html(
    run_root: Path,
    events: list[dict[str, Any]],
    manifest: dict[str, Any] | None,
) -> str:
    analysis_section = _render_recording_analysis_timing_html(run_root, events)
    if not events:
        if analysis_section:
            return analysis_section
        return (
            '<div class="time-profile">'
            '<p class="empty">尚無時間資料。</p>'
            "</div>"
        )

    started = None
    stopped = None
    if isinstance(manifest, dict):
        started = manifest.get("started_at_utc")
        stopped = manifest.get("stopped_at_utc")
    span_seconds: float | None = None
    if isinstance(started, str) and isinstance(stopped, str):
        try:
            start_dt = datetime.fromisoformat(started.replace("Z", "+00:00"))
            stop_dt = datetime.fromisoformat(stopped.replace("Z", "+00:00"))
            span_seconds = max(0.0, (stop_dt - start_dt).total_seconds())
        except ValueError:
            span_seconds = None

    rows: list[dict[str, Any]] = []
    elapsed_sum = 0.0
    elapsed_count = 0
    hold_sum = 0.0
    hold_count = 0
    for index, event in enumerate(events):
        event_index = event.get("index")
        if not isinstance(event_index, int):
            event_index = index + 1
        analysis = _load_recording_analysis(run_root, event_index)
        instruction = ""
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str):
                instruction = raw_instruction.strip()
        elapsed = None
        if isinstance(analysis, dict):
            elapsed = _recording_float_seconds(analysis.get("elapsed_since_previous_seconds"))
        if elapsed is None and index > 0:
            wait = _recording_elapsed_wait_seconds(events[index - 1], event, analysis)
            if wait is not None:
                elapsed = float(wait)
        hold = _recording_float_seconds(event.get("duration_seconds"))
        if elapsed is not None:
            elapsed_sum += elapsed
            elapsed_count += 1
        if hold is not None:
            hold_sum += hold
            hold_count += 1
        rows.append(
            {
                "index": event_index,
                "instruction": instruction or "—",
                "elapsed": elapsed,
                "hold": hold,
            }
        )

    avg_gap = round(elapsed_sum / elapsed_count, 3) if elapsed_count else None
    cards: list[tuple[str, str]] = [
        ("錄製總長", _format_seconds_precise(span_seconds) if span_seconds is not None else "—"),
        ("事件數", str(len(events))),
        ("平均等待", _format_seconds_precise(avg_gap) if avg_gap is not None else "—"),
        ("等待合計", _format_seconds_precise(elapsed_sum) if elapsed_count else "—"),
    ]
    if hold_count:
        cards.append(("Hold/Wait 合計", _format_seconds_precise(hold_sum)))

    category_rows: list[tuple[str, float]] = []
    if elapsed_count:
        category_rows.append(("等待", round(elapsed_sum, 3)))
    if hold_count:
        category_rows.append(("Hold / Wait", round(hold_sum, 3)))

    table_rows = []
    for row in rows:
        instruction = row["instruction"]
        if len(instruction) > 80:
            instruction = instruction[:77] + "…"
        table_rows.append(
            "<tr>"
            f'<td class="num">{row["index"]}</td>'
            f"<td>{escape(instruction)}</td>"
            f'<td class="num">{escape(_format_seconds_precise(row["elapsed"]))}</td>'
            f'<td class="num">{escape(_format_seconds_precise(row["hold"]))}</td>'
            "</tr>"
        )

    note = (
        '<p class="time-profile-note">'
        "「等待」是與上一事件的間隔（可轉成腳本等待指令）；"
        "Hold/Wait 來自長按或明確等待事件的 duration。"
        "上方「分析過程時間」另列出視覺 / 文字選擇 / 指令生成的分析耗時；"
        "回放路徑的細部 LLM / 工具耗時請看執行報告（session_steps）。"
        "</p>"
    )
    recorded_section = (
        '<div class="time-profile">'
        "<h2>錄製時間軸</h2>\n"
        f"{note}"
        f"{_render_summary_cards(cards)}"
        f"{_render_category_breakdown_table(category_rows, total_seconds=span_seconds)}"
        "<h3>各事件時間</h3>\n"
        '<table class="time-profile-table">'
        "<thead><tr>"
        '<th class="num">#</th><th>指令</th>'
        '<th class="num">等待</th><th class="num">Hold/Wait</th>'
        "</tr></thead>"
        f"<tbody>{''.join(table_rows)}</tbody>"
        "</table>"
        "</div>"
    )
    if analysis_section:
        return f"{analysis_section}\n{recorded_section}"
    return recorded_section


def write_session_html_from_run(run_root: Path, *, update_index: bool = True) -> Path:
    """Build ``session_steps.html`` from ``hand.csv`` in a single pass (O(n)).

    Screenshots are referenced relatively (e.g. ``eye/<file>.png``) so the report stays tiny; keep
    the run folder together when sharing. Safe to call repeatedly and for rebuilding old runs, and
    handles both headered ``hand.csv`` files and legacy header-less ones.

    When the run replayed a recording, each matched step includes the same editors as
    ``recording_steps.html``. Those controls write back to the recording folder.
    """
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    instruction_groups = _load_instruction_groups(run_root)
    report = _load_session_report_data(run_root)
    smart_cycles = report.get("smart_cycles") if isinstance(report, dict) else None
    smart_actor_count = (
        sum(
            1
            for cycle in smart_cycles
            if isinstance(cycle, dict) and isinstance(cycle.get("act"), dict) and cycle.get("act")
        )
        if isinstance(smart_cycles, list)
        else 0
    )
    remaining_groups = instruction_groups[min(smart_actor_count, len(instruction_groups)) :]
    report_payload = report if isinstance(report, dict) else None
    recording_dir = _resolve_run_recording_dir(run_root, report_payload)
    recording_baselines = _recording_baselines_by_step(
        run_root,
        report_payload,
        remaining_groups,
    )
    edit_targets = _recording_edit_targets_by_step(
        run_root,
        report_payload,
        remaining_groups,
    )
    recording_analyses = {
        step_index: target["analysis"]
        for step_index, target in edit_targets.items()
        if isinstance(target.get("analysis"), dict)
    }
    groups_html = [
        _render_instruction_group_html(
            run_root=run_root,
            goal=group["goal"],
            operations=group["operations"],
            step_number=index,
            expected_outcome=group.get("expected_outcome"),
            verify=group.get("verify"),
            status=group.get("status"),
            verify_live_path=_verify_live_path_from_group(group),
            baseline_after_path=(
                _baseline_path_from_group(group)
                or _recording_baseline_for_group(group, recording_baselines)
            ),
            recording_analysis=_recording_analysis_for_group(group, recording_analyses),
            recording_target=_recording_target_for_group(group, edit_targets),
        )
        for index, group in enumerate(remaining_groups, start=smart_actor_count + 1)
    ]
    smart_html = _render_smart_cycles_html(
        report if isinstance(report, dict) else {},
        run_root=run_root,
        instruction_groups=instruction_groups,
    )

    toolbar = (
        _render_session_recording_toolbar(recording_dir)
        if recording_dir is not None
        else ""
    )
    steps_body = smart_html + "\n" + "\n".join(groups_html)
    profile_body = _render_session_time_profile_html(
        run_root,
        report if isinstance(report, dict) else {},
    )
    tabs = _render_page_tabs_nav(include_playback=True)
    playback_body = _render_recording_playback_html(
        _session_playback_frames(
            run_root=run_root,
            instruction_groups=instruction_groups,
            smart_cycles=smart_cycles,
            smart_actor_count=smart_actor_count,
        )
    )
    body = (
        f"{tabs}\n"
        f'<section class="tab-panel" data-tab="steps" id="tab-steps" role="tabpanel">\n'
        f"{toolbar}\n"
        f"{steps_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="profile" id="tab-profile" role="tabpanel" hidden>\n'
        f"{profile_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="playback" id="tab-playback" role="tabpanel" hidden>\n'
        f"{playback_body}\n"
        f"</section>"
    )

    title = escape(_resolve_session_title(run_root))
    nav_href = _reports_index_href(
        run_root,
        fragment="#smart" if _is_smart_run_dir(run_root) else "#runs",
    )
    intro = "依使用者指令分組的手部動作紀錄。點選指令可展開底下的動作列表。"
    page_script = f"{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}"
    add_dialog = ""
    if recording_dir is not None:
        intro += " 此執行來自錄製，可在此直接修改對應的錄製步驟。"
        page_script = (
            f"{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n"
            f"{_RECORDING_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}"
        )
        add_dialog = _recording_add_dialog_html()
    nav = _render_report_page_nav(
        nav_href=nav_href,
        run_id=run_root.name,
        kind_label="報告",
        run_label=_resolve_session_title(run_root),
    )
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{_STYLE}\n</style>\n"
        "</head>\n<body>\n"
        f"{nav}"
        f"<h1>{title}</h1>\n"
        f'<p class="intro">{intro}</p>\n'
        f"{body}\n"
        f"{add_dialog}\n"
        f"<script>\n{page_script}\n</script>\n"
        "</body>\n</html>\n"
    )

    path = session_html_path(run_root)
    path.write_text(html, encoding="utf-8")
    if update_index:
        # Post-run / session writes only need the listing refreshed; skip scanning
        # every recording folder to repair recording_steps.html (that is for
        # intentional full index rebuilds with backfill=True).
        write_runs_index_html(run_root.parent, backfill=False)
    return path


def _render_session_recording_toolbar(recording: Path) -> str:
    run_id_attr = escape(recording.name, quote=True)
    return (
        f'<div class="recording-toolbar" data-run-id="{run_id_attr}">'
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="verify-all-steps" aria-label="全部驗證" '
        f'title="取消勾選會關閉所有步驟的驗證；勾選會全部開啟">'
        f"全部驗證</label>"
        '<button type="button" class="add-recording-step" '
        'title="新增步驟" aria-label="新增步驟">新增步驟</button>'
        "</div>"
    )


def _session_page_sources(run_root: Path) -> list[Path]:
    """Files that change the contents of ``session_steps.html``."""
    sources = [Path(__file__), run_root / "hand.csv", run_root / "report.json"]
    steps_dir = run_root / "steps"
    if steps_dir.is_dir():
        sources.extend(path for path in steps_dir.glob("*.json") if path.is_file())
    recording = _resolve_run_recording_dir(run_root, _load_run_report(run_root))
    if recording is not None:
        sources.extend(_recording_page_sources(recording))
    return sources


def _session_page_is_current(run_root: Path) -> bool:
    """True when ``session_steps.html`` is at least as new as its inputs."""
    html_path = session_html_path(run_root)
    try:
        html_mtime = html_path.stat().st_mtime
    except OSError:
        return False
    newest = 0.0
    for source in _session_page_sources(run_root):
        try:
            newest = max(newest, source.stat().st_mtime)
        except OSError:
            continue
    return html_mtime >= newest


def refresh_session_html_if_stale(run_root: Path) -> bool:
    """Rewrite ``session_steps.html`` when the run or its recording is newer."""
    run_root = Path(run_root)
    if not run_root.is_dir():
        return False
    if not (run_root / "hand.csv").is_file() and not (run_root / "report.json").is_file():
        return False
    if _session_page_is_current(run_root):
        return False
    write_session_html_from_run(run_root, update_index=False)
    return True


def _recording_event_title(run_root: Path, event: dict[str, Any]) -> str:
    raw_index = event.get("index")
    index = raw_index if isinstance(raw_index, int) else 0
    instruction = ""
    if index:
        analysis = _load_recording_analysis(run_root, index)
        if isinstance(analysis, dict):
            raw_instruction = analysis.get("instruction")
            if isinstance(raw_instruction, str) and raw_instruction.strip():
                instruction = raw_instruction.strip()
    if instruction:
        return instruction
    return _recording_kind_label(str(event.get("kind") or ""), event.get("click_count"))


def _recording_playback_frames(
    run_root: Path,
    events: list[dict[str, Any]],
    final_after_screenshot: str | None,
) -> list[dict[str, Any]]:
    """One frame per event screenshot, plus a distinct final-after shot."""
    frames: list[dict[str, Any]] = []
    last_resolved: Path | None = None
    for display_index, event in enumerate(events, start=1):
        shot = _resolve_recording_screenshot(str(event.get("screenshot_path") or ""), run_root)
        focus = _focus_rect_for_screenshot(event, shot, use_end=False)
        foreground = _foreground_rect_for_screenshot(
            event, shot, after=False, use_end=False, run_root=run_root
        )
        cursor = _local_cursor_for_screenshot(event, shot, use_end=False)
        raw_index = event.get("index")
        analysis = (
            _load_recording_analysis(run_root, raw_index)
            if isinstance(raw_index, int)
            else None
        )
        target, landmarks, peers = _resolve_recording_click_overlays(
            recording_root=run_root,
            event=event,
            analysis=analysis if isinstance(analysis, dict) else None,
            screenshot=shot,
            use_end=False,
        )
        display = _display_screenshot_with_focus_rect(
            shot,
            run_root,
            focus_rect=focus,
            cursor_xy=cursor,
            foreground_rect=foreground,
            target_rect=target,
            peer_rects=peers,
            landmarks=landmarks,
        )
        src = _relative_img_src(display, run_root)
        if shot is None or src is None:
            continue
        index = raw_index if isinstance(raw_index, int) else 0
        frames.append(
            {
                "src": src,
                "label": _recording_event_title(run_root, event),
                "anchor": f"event-{index}",
                "step": display_index,
            }
        )
        last_resolved = shot.resolve()
    if final_after_screenshot:
        final_shot = _resolve_recording_screenshot(final_after_screenshot, run_root)
        final_src = _relative_img_src(final_shot, run_root)
        if final_shot is not None and final_src is not None:
            resolved = final_shot.resolve()
            if last_resolved is None or resolved != last_resolved:
                frames.append(
                    {
                        "src": final_src,
                        "label": "完成",
                        "anchor": "",
                        "step": None,
                    }
                )
    return frames


def _operation_playback_shot(operation: dict[str, Any]) -> Path | None:
    """Screenshot that shows the action itself.

    Click often reuses the previous move's before image, so the before shot
    hides the move. The after shot is the screen once that action has happened.
    """
    after = operation.get("after")
    if isinstance(after, Path):
        return after
    before = operation.get("before")
    if isinstance(before, Path):
        return before
    return None


def _operation_playback_label(step_label: str, operation: dict[str, Any]) -> str:
    action = operation.get("action")
    action_text = action.strip() if isinstance(action, str) else ""
    if step_label and action_text:
        return f"{step_label} · {action_text}"
    return action_text or step_label


def _extend_operation_playback_frames(
    frames: list[dict[str, Any]],
    *,
    run_root: Path,
    operations: list[Any],
    label: str,
    anchor: str,
    step: int,
) -> None:
    """Append one frame per action, using that action's after screenshot."""
    live_ops = _with_prior_live_overlay_args(
        [op for op in operations if isinstance(op, dict)]
    )
    for operation in live_ops:
        shot = _operation_playback_shot(operation)
        if not isinstance(shot, Path):
            continue
        live_focus = operation.get("focus_rect_after")
        if not (isinstance(live_focus, tuple) and len(live_focus) == 4):
            live_focus = None
        live_foreground = operation.get("foreground_rect_after")
        if not (isinstance(live_foreground, tuple) and len(live_foreground) == 4):
            live_foreground = None
        args = operation.get("args")
        live_cursor = _cursor_xy_from_args(args)
        target = None
        landmarks: list[dict[str, Any]] = []
        peers: list[tuple[int, int, int, int]] = []
        action = str(operation.get("action") or "")
        if action in _LIVE_POINTER_OVERLAY_ACTIONS:
            target, landmarks, peers = _session_click_overlays_for_operation(
                operation=operation
            )
        display = _display_screenshot_with_focus_rect(
            shot,
            run_root,
            focus_rect=live_focus,
            cursor_xy=None if live_focus is not None else live_cursor,
            foreground_rect=live_foreground,
            target_rect=target,
            peer_rects=peers,
            landmarks=landmarks,
        )
        src = _relative_img_src(display, run_root)
        if src is None:
            continue
        frames.append(
            {
                "src": src,
                "label": _operation_playback_label(label, operation),
                "anchor": anchor,
                "step": step,
            }
        )


def _session_playback_frames(
    *,
    run_root: Path,
    instruction_groups: list[dict[str, Any]],
    smart_cycles: Any,
    smart_actor_count: int,
) -> list[dict[str, Any]]:
    """One frame per hand action, in the same order as the steps tab."""
    frames: list[dict[str, Any]] = []
    actor_group_index = 0
    shown = 0
    if isinstance(smart_cycles, list):
        for cycle in smart_cycles:
            if not isinstance(cycle, dict):
                continue
            shown += 1
            plan = cycle.get("plan") if isinstance(cycle.get("plan"), dict) else {}
            act = cycle.get("act") if isinstance(cycle.get("act"), dict) else {}
            instruction = plan.get("instruction") or act.get("instruction") or "—"
            label = str(instruction).strip() or "—"
            raw_number = cycle.get("cycle")
            step = raw_number if isinstance(raw_number, int) and raw_number > 0 else shown
            operations: list[Any] = []
            if act:
                group = (
                    instruction_groups[actor_group_index]
                    if actor_group_index < len(instruction_groups)
                    else None
                )
                actor_group_index += 1
                if isinstance(group, dict) and isinstance(group.get("operations"), list):
                    operations = group["operations"]
            _extend_operation_playback_frames(
                frames,
                run_root=run_root,
                operations=operations,
                label=label,
                anchor=f"smart-cycle-{shown}",
                step=step,
            )
    remaining = instruction_groups[min(smart_actor_count, len(instruction_groups)) :]
    for step_number, group in enumerate(remaining, start=smart_actor_count + 1):
        if not isinstance(group, dict):
            continue
        goal = group.get("goal")
        label = goal.strip() if isinstance(goal, str) and goal.strip() else _FALLBACK_GOAL
        operations = group.get("operations") if isinstance(group.get("operations"), list) else []
        _extend_operation_playback_frames(
            frames,
            run_root=run_root,
            operations=operations,
            label=label,
            anchor=f"step-{step_number}",
            step=step_number,
        )
    return frames


def _render_recording_playback_html(frames: list[dict[str, Any]]) -> str:
    if not frames:
        return '<p class="empty">尚無截圖。</p>'
    payload = json.dumps(frames, ensure_ascii=False).replace("<", "\\u003c")
    return (
        '<div class="playback" id="recording-playback">'
        '<div class="playback-frame">'
        '<img id="playback-image" alt="">'
        "</div>"
        '<p class="playback-caption" id="playback-caption"></p>'
        '<div class="playback-controls">'
        '<button type="button" id="playback-prev">上一步</button>'
        '<button type="button" id="playback-toggle">播放</button>'
        '<button type="button" id="playback-next">下一步</button>'
        '<button type="button" id="playback-goto">前往步驟</button>'
        "</div>"
        "</div>"
        f'<script type="application/json" id="recording-playback-frames">{payload}</script>'
    )


def write_recording_html_from_run(run_root: Path, *, update_index: bool = True) -> Path:
    """Build ``recording_steps.html`` from recorded events and optional analysis."""
    run_root = Path(run_root)
    run_root.mkdir(parents=True, exist_ok=True)

    events = _load_recording_events(run_root)
    manifest = _load_session_manifest(run_root)
    final_after_screenshot: str | None = None
    stopped_at_utc: str | None = None
    if isinstance(manifest, dict):
        raw_final_after = manifest.get("final_after_screenshot")
        if isinstance(raw_final_after, str) and raw_final_after.strip():
            final_after_screenshot = raw_final_after.strip()
        raw_stopped = manifest.get("stopped_at_utc")
        if isinstance(raw_stopped, str) and raw_stopped.strip():
            stopped_at_utc = raw_stopped.strip()
    events_html = [
        _render_recording_event_html(
            run_root=run_root,
            event=event,
            next_event=events[index + 1] if index + 1 < len(events) else None,
            display_index=index + 1,
            final_after_screenshot=final_after_screenshot,
            stopped_at_utc=stopped_at_utc,
        )
        for index, event in enumerate(events)
    ]
    title = escape(_resolve_recording_title(run_root))
    steps_inner = "\n".join(events_html) if events_html else '<p class="empty">尚無錄製事件。</p>'
    copy_all_disabled = "" if events_html else " disabled"
    run_id_attr = escape(run_root.name, quote=True)
    toolbar = (
        f'<div class="recording-toolbar" data-run-id="{run_id_attr}">'
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="select-all-steps" aria-label="全選步驟"'
        f"{copy_all_disabled}>"
        f"全選</label>"
        f'<label class="select-all-steps-label">'
        f'<input type="checkbox" class="verify-all-steps" aria-label="全部驗證"'
        f' title="取消勾選會關閉所有步驟的驗證；勾選會全部開啟"'
        f"{copy_all_disabled}>"
        f"全部驗證</label>"
        f'<span class="bulk-step-count">已選 0 筆</span>'
        f'<button type="button" class="bulk-delete-steps" disabled '
        f'title="刪除選取的步驟" aria-label="刪除選取的步驟">刪除選取</button>'
        f'<button type="button" class="copy-all-instructions"{copy_all_disabled} '
        'title="複製全部指令" aria-label="複製全部指令">複製全部指令</button>'
        '<button type="button" class="rename-recording" '
        'title="重新命名" aria-label="重新命名">重新命名</button>'
        '<button type="button" class="add-recording-step" '
        'title="新增步驟" aria-label="新增步驟">新增步驟</button>'
        "</div>"
    )
    tabs = _render_page_tabs_nav(include_playback=True)
    nav_href = _reports_index_href(run_root, fragment="#recordings")
    nav = _render_report_page_nav(
        nav_href=nav_href,
        run_id=run_root.name,
        kind_label="錄製",
        run_label=_resolve_recording_title(run_root),
        include_rebuild=True,
    )
    profile_body = _render_recording_time_profile_html(run_root, events, manifest)
    playback_body = _render_recording_playback_html(
        _recording_playback_frames(run_root, events, final_after_screenshot)
    )
    body = (
        f"{tabs}\n"
        f'<section class="tab-panel" data-tab="steps" id="tab-steps" role="tabpanel">\n'
        f"{toolbar}\n"
        f"{steps_inner}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="profile" id="tab-profile" role="tabpanel" hidden>\n'
        f"{profile_body}\n"
        f"</section>\n"
        f'<section class="tab-panel" data-tab="playback" id="tab-playback" role="tabpanel" hidden>\n'
        f"{playback_body}\n"
        f"</section>"
    )
    html = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hant">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{title}</title>\n"
        f"<style>\n{_STYLE}\n.empty {{ color: #8c959f; font-style: italic; }}\n</style>\n"
        "</head>\n<body>\n"
        f"{nav}"
        f"<h1>{title}</h1>\n"
        '<p class="intro">依錄製事件排列的操作紀錄。點選事件可展開細節與截圖。</p>\n'
        f"{body}\n"
        f"{_recording_add_dialog_html()}\n"
        f"<script>\n{_PAGE_TABS_SCRIPT}\n{_DELETE_PAGE_SCRIPT}\n"
        f"{_REBUILD_PAGE_SCRIPT}\n{_RECORDING_SCRIPT}\n{_RECORDING_PLAYBACK_SCRIPT}\n"
        f"</script>\n"
        "</body>\n</html>\n"
    )

    path = recording_html_path(run_root)
    path.write_text(html, encoding="utf-8")
    if update_index:
        parent = run_root.parent.resolve()
        write_runs_index_html(parent)
        try:
            from src.common.settings import resolve_recordings_dir, resolve_runs_dir

            recordings = resolve_recordings_dir()
            primary = resolve_runs_dir()
            if parent == recordings and parent != primary:
                write_runs_index_html(primary, recordings_root=recordings)
        except Exception:
            pass
    return path
