# Recording pipeline

How a live session becomes durable `events/`, `yolo_ocr/`, and `analysis/` artifacts.

For low-level capture threads (before-shot, settle UIA, idle hover), see [`RECORDING_LOOPS.md`](../RECORDING_LOOPS.md).

Interactive overview (open in a browser; switch Replay / Recording): [`uia-replay-path.html`](uia-replay-path.html).

## Overview

```mermaid
flowchart TD
  A[Hub: start RecordingSession] --> B[Live capture]
  B --> C[events/event_NNN.json<br/>screenshot + EFP + parents]
  C --> D[Vision prefetch<br/>yolo_ocr/event_NNN.json]
  A2[Hub: begin_stop / finalize_stop] --> E[session.json + final_after.jpeg]
  E --> F[analyze_recording_session]
  F --> G{usable press EFP?}
  G -->|yes| H["instruction （UIA） hub_source=uia_efp"]
  G -->|no| I["instruction （YOLO+OCR） no hub_source"]
  H --> W{weak EFP vs OCR?}
  W -->|disagree| I
  W -->|ok| J[analysis/event_NNN.json<br/>tool_calls + YOLO nearby + optional twin]
  I --> K[analysis/event_NNN.json<br/>tool_calls]
  J --> L[Ready for cache replay]
  K --> L
```

## Stages

| # | Stage | Entry | Main outputs |
|---|--------|--------|--------------|
| 1 | Start session | `app_main_hub` → `RecordingSession.start` | `events/`, `screenshots/`, `yolo_ocr/` |
| 2 | Live capture | mouse/keyboard → worker queue | `events/event_NNN.json` |
| 3 | Vision prefetch | `VisionPrefetchWorker` | `yolo_ocr/event_NNN.json` (often) |
| 4 | Stop / finalize | `begin_stop` → `finalize_stop` | `session.json`, `final_after.jpeg` |
| 5 | Analyze | `analyze_recording_session` | `analysis/event_NNN.json`, `report.json` |

---

## 1. Session start / stop

```mermaid
flowchart LR
  Start[start] --> Folders[Create run folders]
  Folders --> Worker[screen-recorder-worker]
  Worker --> Seed[seed_settle_windows]
  Seed --> Loops[Before-shot + pre-click loops]
  Loops --> Listeners[pynput mouse + keyboard]
  Listeners --> Accept[_accepting_input = True]
  Accept --> Prefetch[VisionPrefetchWorker]

  Stop1[begin_stop] --> Flush[Stop listeners / flush pending]
  Flush --> Stop2[finalize_stop]
  Stop2 --> Join[Join worker + window-step]
  Join --> Manifest[session.json]
  Manifest --> Drain[vision_prefetch.drain_and_stop]
  Drain --> Analyze{analyze=True?}
  Analyze -->|yes| RunAnalyze[analyze_screen_recording]
```

| Role | Path |
|------|------|
| Hub | `src/hub/recording.py` → `_start_recording` / `_stop_recording` |
| Capture | `src/recorder/capture/` → `RecordingSession` |
| Analyze entry | `main.py` → `analyze_screen_recording` → `orchestrator.analyze_recording_session` |

Press-time FindAll caches are removed (Phase 2); new recordings never attach a budgeted window FindAll snapshot.

---

## 2. Event capture

```mermaid
flowchart TD
  Mouse[Mouse / keyboard hooks] --> Q[Worker queue]
  Q --> Persist[_persist_queued_event]
  Persist --> JSON[events/event_NNN.json]
  Persist --> Shot[JPEG screenshot]
  Persist --> Notify[Notify hub → vision prefetch]
  Persist --> WinStep[window-step-N thread]
  WinStep --> Patch[Late-patch window_change / focused_element / signals]
```

A pointer event typically stores:

- `index`, `kind`, `cursor_xy`, button / modifiers / click count
- `screenshot_path`, `monitor_index`, `monitor_offset`, `click_window`
- `element_from_point` — Name / Value / bbox / control_type / **`parents`** (ControlView ancestor chain; worker probe, not the mouse hook). When the raw leaf cannot open the UIA hub (e.g. weak `CoreInput`), a budgeted point-child drill may promote a usable labeled descendant and attach **`efp_host`** (original leaf) plus capped **`children`**. If drill still cannot open the hub, a same-bbox named Textbox/ComboBox wrapper (immediate parent, bbox within 1px) may promote the leaf to a named `input` / `combo_box`, copying the wrapper Name and keeping the original unlabeled leaf in **`efp_host`**. Already-open hubs stay unchanged. Analysis and compile apply the same in-memory rewrite so older unlabeled WinForms field recordings can take the UIA path without rewriting `events/*.json`
- **no** `uia_snapshot` / `end_uia_snapshot` on new recordings (fields absent; FindAll walks are gone)
- later patches: `window_change`, `focused_element`, drag `end_*`

Idle vs live EFP: `_resolve_press_element_from_point` may prefer the pre-click idle latch when live Name/Value diverges after press (`idle_fallback` / `idle_only` / `live` in `record.log`).

Key APIs: `RecordingSession._persist_queued_event`, `models.write_event_json`, `element_from_point_name_value`.

---

## 3. Analyze session

```mermaid
flowchart TD
  A[analyze_recording_session] --> C[coalesce events]
  C --> V[vision: prepare_event_vision parallel]
  V --> T[text_choice LLM refine]
  T --> I[instruction: analyze_event_to_cache]
  I --> W[assemble: _write_event_analysis]
  W --> R[yolo_ocr_retry failed pointers]
  R --> Cache[ensure_recording_tool_cache]
  Cache --> Report[report.json + HTML]
```

### Per-event vision (`prepare_event_vision`)

1. Caption-button shortcut → skip vision  
2. Else cache hit (`try_rebuild_vision_from_cache`)  
3. Else `build_vision_context` → YOLO+OCR → `build_vision_context_at_point`

### Per-event instruction (`analyze_event_to_cache`)

Deterministic first (text / keys / window / caption / click|drag|scroll from vision).  
LLM only if those fail and pointer vision did not soft-fail.  
Prefix via `_prefix_instruction_vision_mode`: `（UIA）` or `（YOLO+OCR）`.

---

## 4. UIA vs YOLO at analyze time

Core decision in `_detect_recording_mouse_targets` (`vision_context/detect.py`):

```mermaid
flowchart TD
  YOLO[Always run YOLO+OCR on screenshot] --> EFP{efp_payload_opens_uia_hub?}
  EFP -->|yes| UIA["vision_path = uia<br/>primary source=uia_efp<br/>nearby = YOLO+OCR only<br/>optional yolo_ocr_fallback twin"]
  EFP -->|no| YO["vision_path = yolo_ocr<br/>primary = YOLO/OCR<br/>reason: 沒有可用的 EFP"]
  UIA --> Weak{_maybe_demote_uia_path_for_weak_efp_ocr_disagree}
  Weak -->|disagree| YO2["demote → yolo_ocr<br/>弱 EFP 且 OCR 與 UIA 目標不一致"]
  Weak -->|ok| Keep[keep UIA primary]
```

- **Sole UIA hub:** press-time EFP (`source` / `hub_source=uia_efp`). Opens when EFP is a usable labeled leaf, `data_item`, or WinForms scrollbar thumb (`Position` + bbox) — **no FindAll hub**; never `hub_source=findall`. A same-bbox named Textbox/ComboBox wrapper may first promote an unlabeled hover leaf (`tree_item` / empty Name) to a named `input` / `combo_box` so the hub can open.
- **Nearby / `landmark_geometry`:** YOLO+OCR peers only (`existing=[]` when injecting the EFP peer).
- **Weak-EFP demotion:** after a UIA path is chosen, OCR that clearly disagrees with the EFP hub can demote to `vision_path=yolo_ocr`.
- Compile stamps `hub_source=uia_efp` only for EFP primaries; emits EFP `name` / `value` / `parents` (never singular `parent` / `hub_parent`).
- **UIA-sourced target only:** on the UIA path `candidates[0]` is the `uia_efp` hub (or a box carrying its Name). An OCR/YOLO icon nested in an EFP Input no longer takes over (`_prefer_nested_icon_over_containing_input` skips when the hits include a `uia_efp` Input). When the click lands on such a nested icon, the instruction carries the click point as an offset from the field (`「…」文字所在的輸入欄左方18個像素的位置`, `primary_candidate_offset`); plain field-body clicks stay bare.
- **Primary guard:** if a UIA path still ends up with an OCR/YOLO-labeled primary, `_maybe_demote_uia_path_for_non_uia_primary` demotes the step to `vision_path=yolo_ocr` (`VISION_PATH_UIA_PRIMARY_NOT_UIA_REASON`) so a `（UIA）` line never names a non-UIA target. Unlabeled boxes and YOLO boxes that borrowed the EFP Name are left alone.
- The nested icon is still named on the YOLO+OCR side: the `yolo_ocr_fallback` twin and pure `yolo_ocr` steps rank YOLO/OCR detections only (no `uia_efp` peer), so the icon stays primary there.

Chrome icons such as `展開節點` are in `_CONTROL_CHROME_ICON_IDS` and can rank as the primary click target over overlapping OCR text when EFP is unusable.

Disk: `yolo_ocr/event_NNN.json` (candidates, `vision_path`, optional nested fallback, debug layers).

---

## 5. Analysis JSON + YOLO twin

`_write_event_analysis` writes `analysis/event_NNN.json`:

| Field | Meaning |
|-------|---------|
| `instruction` | Hub script line (`（UIA）` or `（YOLO+OCR）`) |
| `tool_calls` | From `compile_tool_calls` (`move_mouse` + `click`, etc.) |
| `yolo_ocr_fallback` | Twin `{instruction, tool_calls}` when UIA primary kept YOLO detections. It is built from YOLO/OCR only, so a nested icon under an EFP Input is named here (`（YOLO+OCR）…「空心圓圈、單選鈕」圖示…`) while the UIA `instruction` names the EFP field plus an offset |
| `vision` | Thin: `used_vision`, `candidate_text` (full candidates stay in `yolo_ocr/`) |
| `window_verify` | Foreground / appear-disappear checks |
| `landmark_geometry` | Inside `move_mouse` args when nearby / offset / scroll-hover |

`move_mouse` args also carry sole `hub_source=uia_efp` (when EFP hub), recorded EFP `name` / `value` / `parents`, and `click_window`. Pure YOLO steps omit `hub_source`.

Twin build: `build_yolo_ocr_fallback_from_vision` when `vision["yolo_ocr_fallback_vision"]` exists.

> **Note:** Budgeted window FindAll walks are gone. Same-run **EFP-based** YOLO→UIA repair can still arm at cache replay for pure `vision_path=yolo_ocr` steps (OCR confirm + live ElementFromPoint). Twins remain for soft-miss select. See [`replay-flow.md`](replay-flow.md).

---

## 6. Example: tree expand glyph

```mermaid
sequenceDiagram
  participant User
  participant Capture
  participant Vision
  participant Analyze
  participant Analysis as analysis/event_NNN.json

  User->>Capture: Click 展開節點 glyph
  Capture->>Capture: events/event_NNN.json + screenshot + EFP
  Capture->>Vision: prefetch / analyze YOLO+OCR
  Note over Vision: Icon chinese_id=展開節點<br/>UIA often insufficient at glyph
  Vision->>Analyze: vision_path=yolo_ocr (no usable EFP leaf)
  Analyze->>Analysis: （YOLO+OCR）「展開節點」圖示 tool_calls
  Note over Analysis: Stays YOLO unless live EFP repair promotes at replay
```

---

## Key files

| Concern | File | Functions |
|---------|------|-----------|
| Start/stop | `src/recorder/capture/lifecycle.py` | `RecordingSession.start`, `begin_stop`, `finalize_stop` |
| Hub | `src/hub/recording.py` | `_start_recording`, `_stop_recording` |
| Analyze | `src/recorder/orchestrator.py` | `analyze_recording_session`, `prepare_event_vision`, `_write_event_analysis` |
| Instructions | `src/recorder/analyze.py` | `analyze_event_to_cache`, `instruction_for_click` |
| UIA vs YOLO | `src/recorder/vision_context/` (`detect.py`, `uia_ranking.py`) | `_detect_recording_mouse_targets`, `_press_efp_opens_uia_hub`, `_maybe_demote_uia_path_for_weak_efp_ocr_disagree` |
| EFP probe | `src/recorder/uia_probe/` (`element_from_point.py`, `efp_payload.py`) | `element_from_point_name_value`, `efp_payload_opens_uia_hub` |
| Tool compile | `src/recorder/compile_tool_calls.py` | `compile_tool_calls`, `_move_mouse_call`, `_hub_source_from_vision` |
| Twin / repair | `src/recorder/uia_replay_repair.py` | `build_yolo_ocr_fallback_from_vision`, `yolo_ocr_fallback_slots`, `replay_repair_slots` |
| Geometry | `src/recorder/landmark_geometry.py` | `build_landmark_geometry` |

## Disk artifacts

| Path | When |
|------|------|
| `events/event_NNN.json` | Capture persist (+ window-step patches) |
| `signals/event_NNN_*.json` | Peeled from event debug |
| `screenshots/*`, `final_after.jpeg` | Capture / stop |
| `yolo_ocr/event_NNN.json` | Prefetch and/or analyze vision |
| `analysis/event_NNN.json` | Analyze assemble |
| `session.json`, `report.json`, `record.log` | Stop / analyze |
