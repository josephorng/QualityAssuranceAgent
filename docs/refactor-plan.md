# Plan: Split Large Modules into Packages

Goal: turn each multi-thousand-line module into a package folder of focused
submodules, **without changing behavior** and without breaking existing imports.

## Ground rules

1. **One file per PR/commit.** Each split is purely mechanical: move code, fix
   imports, nothing else. No renames, no logic changes, no "while I'm here" cleanups.
2. **Keep the old import path working.** `foo.py` becomes `foo/__init__.py`
   plus submodules, and `__init__.py` re-exports every name used outside the
   package (including `_private` names used by other modules or tests, because
   `from .x import *` skips underscore names, so list them explicitly).
3. **Split by responsibility, not by line count.** Aim for roughly 300 to 1,500
   lines per submodule. Put constants, dataclasses, and types in leaf modules
   (for example `_types.py` or `constants.py`) that import nothing else from
   the package, which prevents circular imports.
4. **Fix mock patch targets.** After a split, a function defined in
   `foo/scoring.py` looks up its helpers in `foo.scoring`, not `foo`. A test
   that does `patch("pkg.foo._helper")` then silently stops taking effect.
   Point patches at the submodule where the helper is *looked up*. When many
   tests patch names used across several submodules, replace
   `monkeypatch.setattr` with `patch_package_global` from
   `tests/package_patch.py`: it sets the name on the package and on every
   submodule that has it, which is exactly what one patch did on the old module.
   `patch_package` does the same for `mock.patch("pkg.name", ...)` (one mock,
   installed everywhere).
5. **Green before and after.** Run the module's tests before the split
   (baseline) and after. Run the full suite before merging.
6. **Verify the build with `nuitka-dev.bat`, not `nuitka.bat`.** The release
   script bumps `VERSION` and writes the version log, so keep it for real
   releases. Nuitka follows imports (no per-module `--include-module` flags),
   so new packages should be picked up automatically. Still, build once after
   the first split and once at the end, and smoke-test
   `dist\main.dist\ComputerAgent.exe`.

## Inventory and order

These counts were measured on 2026-12-23. "Test refs" counts occurrences of
`module.` in `tests/`, which is mostly `patch(...)` targets and shows how much
test churn a split will cause.

| # | File | Lines | Top-level defs | Test refs | Risk |
|---|------|------:|------:|------:|------|
| 1 | `src/recorder/stop_overlay.py` | 3,028 | 37 | 6 | Low |
| 2 | `src/common/runs_report_server.py` | 2,537 | 66 | 8 | Low |
| 3 | `app_ocr_viewer_tk.py` | 4,620 | 72 | 5 | Low |
| 4 | `src/common/session_html.py` | 8,965 | 190 | 3 | Low |
| 5 | `app_main_hub.py` | 5,622 | 15 | 0 | Low to medium (few, very large classes) |
| 6 | `src/recorder/verify_signals.py` | 4,635 | 170 | 39 | Medium |
| 7 | `src/recorder/uia_probe.py` | 6,944 | 231 | 50 | Medium |
| 8 | `src/recorder/vision_context.py` | 6,241 | 217 | 87 | Medium |
| 9 | `src/brain/module.py` | 3,146 | 13 | 114 | High (few huge classes, many patches) |
| 10 | `src/recorder/window_snapshot.py` | 3,017 | 137 | 173 | High |
| 11 | `src/recorder/capture.py` | 7,760 | 78 | 299 | High |
| 12 | `cua_mcp/select_mouse_target.py` | 10,594 | 244 | 194 | High (also 185 import lines repo-wide) |

Start with the low-risk files to settle on the pattern and catch tooling
surprises cheaply, then move to the high-risk ones.

## Per-file procedure (repeat for each file)

1. **Baseline:** run `pytest tests/test_<module>*.py -q` and record the result.
2. **Map the file:** list top-level functions and classes, group them by
   responsibility, and write the proposed submodule layout in the PR description.
3. **Find external users:** `rg "from <module> import|import <module>|<module>\."`
   across the repository to collect every name that must stay re-exported.
4. **Create the package:** slice the file by line ranges into submodules.
   Give each submodule the original import block plus imports of every
   top-level name from its siblings, then run
   `python -m ruff check <pkg> --select F401 --fix` to drop the unused ones.
   `git rm` the old file and write a short `__init__.py`. (`git mv` to
   `__init__.py` doesn't help: the facade is too small for git to detect a rename.)
5. **Wire imports:** use absolute imports (`from src.recorder.foo.bar import x`),
   because `src/` has no relative imports. `__init__.py` re-exports the public
   and externally used names and defines `__all__`. Check that sibling imports
   form no cycle, and that any global reassigned with `global x` is only used
   inside its own submodule (importing it elsewhere copies a stale value).
6. **Fix tests:** update `patch(...)` and `monkeypatch.setattr(...)` targets to
   the submodule where the name is *looked up*. Also watch for string targets
   such as `"pkg.foo.pyautogui.position"`, which break when `__init__.py` no
   longer imports `pyautogui`. When a test imports the module as an alias
   (`so`), pointing the alias at the right submodule is the smallest change.
7. **Prove nothing changed:** compare `ast.dump` of every non-import top-level
   statement in `git show HEAD:<old file>` against the new submodules. The
   lists must match exactly, and `ruff --select F` must report no undefined names.
   Where the module produces files, also run the old code (a `git worktree` of
   the previous commit) and the new code on copies of real data at the same
   path, and compare the outputs byte for byte.
8. **Verify:** run the module's tests, then the full `pytest -q`, then
   `python main.py` (and the relevant `app_*.py`) as a smoke test.
9. **Commit** with a message like `refactor(<module>): split into package (no behavior change)`.

## To-do list

### Phase 0: Preparation
- [x] Make sure the working tree is clean and create branch `refactor/split-large-modules`
- [x] Run the full test suite and save the baseline result (note pre-existing failures)
- [x] Build once with `nuitka-dev.bat` and confirm the baseline executable runs

**Baseline (2026-12-23, commit `c7aa9b4`):**
- Tests: 2,495 passed, 3 skipped, 1 failed in about 2 min 46 s. The failure,
  `tests/test_recorder_capture.py::test_ime_zh_to_en_keeps_shift_typed_letters`,
  is a known flaky test (it passed 2 of 3 runs in isolation), so ignore it when
  comparing results unless it fails consistently. A second flaky test,
  `tests/test_recorder_capture.py::test_right_hold_records_hold_event`, showed
  up later: a Windows "access denied" error while renaming a pending screenshot.
  It also passed 2 of 3 runs in isolation. More `RecordingSession` tests in
  that file are timing-dependent too (for example
  `test_text_input_reuses_pre_type_screenshot_from_prior_click` and
  `test_stop_seals_last_event_windows_after`); on the pre-split code, 1 of 4
  runs of the file failed.
- Build: `nuitka-dev.bat` succeeded in 11 min 57 s (cold compile). The app
  launched and was still running after 15 s, and the fault log held only the
  normal `session_start` marker.

### Phase 1: Low-risk splits
- [x] 1. `src/recorder/stop_overlay.py` (first split: also validates the Nuitka build)
- [x] 2. `src/common/runs_report_server.py`
- [x] 3. `app_ocr_viewer_tk.py` (moved into `src/ocr_viewer/`; `app_ocr_viewer_tk.py` is now a thin launcher)
- [x] 4. `src/common/session_html.py`
- [x] 5. `app_main_hub.py` (keep a thin entry point; split large classes into mixins or helper modules)

### Phase 2: Medium-risk splits
- [x] 6. `src/recorder/verify_signals.py`
- [x] 7. `src/recorder/uia_probe.py`
- [x] 8. `src/recorder/vision_context.py`

### Phase 3: High-risk splits
- [x] 9. `src/brain/module.py` (classes split into mixins; patches need careful retargeting)
- [x] 10. `src/recorder/window_snapshot.py`
- [x] 11. `src/recorder/capture.py`
- [x] 12. `cua_mcp/select_mouse_target.py`

### Phase 4: Split the large test files to mirror the new packages
- [x] `tests/test_select_mouse_target.py` (10,247 lines)
- [x] `tests/test_recorder_capture.py` (5,772 lines)
- [x] `tests/test_recorder_analyze.py` (5,440 lines)
- [x] `tests/test_recorder_window_snapshot.py` (4,505 lines)
- [x] `tests/test_session_html.py` (4,268 lines)
- [x] `tests/test_recorder_vision_context.py` (3,731 lines)
- [x] `tests/test_uia_probe.py` (3,312 lines)
- [x] `tests/test_runs_report_server.py` (2,734 lines)

### Phase 5: Wrap-up
- [x] Full test suite is green (or matches the Phase 0 baseline)
- [ ] Final `nuitka.bat` build, then a smoke test of record and replay (in the VM if needed) (build 1.0.0.192 done and the hub starts; record and replay still to check)
- [x] Optionally update callers to import from submodules directly, then slim down the re-exports (private names only; public names still come from the facades)
- [ ] Optional follow-up (needs real code changes, so outside this no-behavior-change refactor): break up `_find_mouse_point_attempt` in `cua_mcp/select_mouse_target/attempt.py`, one 2,634-line function
- [x] Update `README.md` / `docs/` with the new layout
- [x] Add a guideline (for example a Cursor rule) such as "keep modules under ~1,500 lines; split into a package when larger"

## Progress log

| Date | File | Result / notes |
|------|------|----------------|
| 2026-12-23 | `src/recorder/stop_overlay.py` | Split into 8 submodules (61 to 1,048 lines each): `_constants`, `geometry`, `edge_reveal`, `recording_stop`, `win32_helpers`, `uia_status`, `replay_frame`, `replay_control`. All 102 top-level statements moved unchanged (AST check). Retargeted 14 test references in `test_uia_status_led.py` and `test_recording_stop_overlay.py`. Full suite: 2,496 passed, 3 skipped. `nuitka-dev.bat` built all 8 submodules in 9 min 31 s, and the app launched cleanly. |
| 2026-12-23 | `src/common/runs_report_server.py` | Split into 9 submodules (83 to 695 lines each): `_constants`, `_shared`, `server`, `run_folders`, `event_delete`, `event_add`, `event_edits`, `event_targets`, `http_handler`. All 94 top-level statements moved unchanged (AST check). `__init__.py` re-exports 26 names, including `_delete_recording_event_files` for `rerecord_step.py`. Retargeted 8 patch strings in `test_runs_report_server.py`. Full suite: 2,496 passed, 3 skipped. |
| 2026-12-23 | `app_ocr_viewer_tk.py` | Moved into `src/ocr_viewer/` (13 submodules, 56 to 1,249 lines each), because `src/` is where the other packages live. `app_ocr_viewer_tk.py` is a 9-line launcher that still re-exports everything. `app_ocr_verify_tk.py` and two test files now import from `src.ocr_viewer`. Moved 3 line-classification helpers from `drawing` to `lines` to break an import cycle. All 100 top-level statements moved unchanged; the `__main__` block stays in the launcher. Both GUIs start. Avoided `test_*.py` module names because pytest has no config and would collect them. Full suite: 2,495 passed, 3 skipped, 1 flaky failure (see below). |
| 2026-12-23 | `src/common/session_html.py` | Split into 17 submodules (49 to 1,816 lines each). The CSS and JavaScript string constants (about 3,400 lines) went into `styles`, `page_scripts`, and `recording_script`, kept whole; `recording_script` is one 1,810-line JavaScript string. The three page writers share `pages` because they call each other; badge helpers moved to `summary_badges` to break a cycle. All 219 top-level statements moved unchanged. `__init__.py` still re-exports `recording_event_json_paths` (from `script_helper`) for `runs_report_server`. No test changes needed. A real session page (1.3 MB) and recording page (1.2 MB) rendered byte-identical with old and new code. Full suite: 2,496 passed, 3 skipped. |
| 2026-12-23 | `app_main_hub.py` | Moved into `src/hub/` (16 modules, 51 to 856 lines each). `MainHub` (269 methods) is now `main_hub.py` (`__init__` and `run_main_hub`) plus 13 method-only mixins grouped by feature: `startup`, `script_editor`, `smart_mode`, `layout`, `queue_panel`, `step_picker`, `status`, `run_buttons`, `recording`, `recording_analysis`, `replay_overlay`, `replay_edit`, `worker_runs`. Constants, `hub_ui.json` helpers, and `_WorkerArgs` are in `state`. The lazy recorder loader is in `recorder_stack`; 7 methods now read `recorder_stack.RecordingSession` (and similar) instead of module globals. A method-level AST check found 262 methods identical and the other 7 differing only by that `recorder_stack.` prefix; all 26 other top-level statements moved unchanged. `app_main_hub.py` is a 14-line launcher re-exporting `MainHub`, `run_main_hub`, and the three `_MODE_TAB_*` names. Retargeted 3 `request_step_jump` monkeypatches in `test_rerecord_step.py` to `src.hub.replay_edit`. The real hub launches, finishes deferred startup, and closes with no callback errors. Full suite: 2,496 passed, 3 skipped. `nuitka-dev.bat` compiled all 16 `src.hub` modules in 10 min 3 s, and the exe opened the hub window. Side effect: `run.log` caller tags for hub lines change from `[app_main_hub]` to `[hub/<module>]`; nothing parses these tags. Pre-existing bugs left as-is (also in the original): in `_start_recording_finalize_worker` (`recording.py:373`) and `_analyze_recording_worker` (`recording_analysis.py:66`), a `lambda` scheduled with `self.after` uses `exc` after the `except` block has deleted it, so the error dialog raises `NameError` instead of showing. |
| 2026-12-23 | `src/hub/recording.py`, `src/hub/recording_analysis.py` | Bug fix (separate commit, behavior change): the two error-dialog lambdas now bind `exc` as a default argument (`lambda e=exc: ...`), so recording-finalize and analysis failures show their dialog. Added `tests/test_hub_error_dialogs.py`; it fails without the fix. |
| 2026-12-23 | `src/recorder/verify_signals.py` | Split into 19 submodules (102 to 876 lines each): `_constants`, `scroll_observations`, `identity`, `win32_reads`, `capture_signals`, `verify_fields`, `scroll_format`, `pins`, `assertions`, `uia_patterns`, `scroll_thumb`, `scroll_position`, `scroll_host`, `scroll_set`, `uia_read`, `combo_set`, `spin_edit`, `expand_set`, `samples` (the file had grown to 5,154 lines). Moved 5 helpers next to their users to break 3 import cycles. The `global` pin state stays in `pins`. All 262 top-level statements moved unchanged. `__init__.py` re-exports 113 names, including 50 private names used by tests and other modules. Added `tests/package_patch.py` (`patch_package_global`) and switched 99 `monkeypatch.setattr` calls in 8 test files to it; retargeted 1 `patch` string to `capture_signals` and pointed one test's alias at `uia_patterns`. Affected test files: 447 passed. Full suite: 2,495 passed, 3 skipped, 2 failed; the failures are timing-dependent recording tests in `test_recorder_capture.py` (see below) that pass when rerun. Side effect: `run.log` tags from the scroll-host and thumb-refresh log helpers now include the submodule name. |
| 2026-12-23 | `src/recorder/uia_probe.py` | Split into 23 submodules (50 to 909 lines each; the file had grown to 7,662 lines): `_constants`, `_types`, `efp_payload`, `parents`, `com_variant`, `labels`, `rect_filters`, `element_props`, `timing`, `snapshot_labels`, `element_from_point`, `com_core`, `conditions`, `scrollbar_rects`, `walk`, `enumeration`, `focused`, `ocr_clip`, `snapshot`, `find_by_name`, `find_by_path`, `bring_into_view`, `find_controls`. Moved mid-file type aliases, constants, and timing `ContextVar`s into leaf modules (plus 5 small helpers) to break 11 import cycles. `_SNAPSHOT_FINDALL_BUSY` (rebound with `global`) stays in `snapshot` with its only user. All 386 top-level statements moved unchanged. `__init__.py` re-exports 220 names, including `_S_OK`/`_S_FALSE` (from `focus_point`) that tests read through the module. Switched 165 `monkeypatch.setattr` calls to `patch_package_global` and 17 `mock.patch` calls to the new `patch_package`; 5 test lines that reached `os`/`time`/`ctypes` through the module now use those modules directly. Full suite: 2,497 passed, 3 skipped. A first run had one order-dependent failure in `test_combo_uia_set_repair.py`: the combo pin is set only by a real UIA read that finds a combo box under the real mouse cursor, so it depends on the live desktop; it passed alone, 3 of 3 runs of its file, and in the full rerun. Live probes (ElementFromPoint, parents chain, focused element, whole-window snapshot, combo/edit finders) work. Separate commit `071e26f` removed the duplicated `__future__` import left in `verify_signals` submodules. |
| 2026-12-23 | `src/recorder/vision_context.py` | Split into 22 submodules (93 to 909 lines each): `_constants`, `text_cache`, `detections`, `nearest`, `click_primary`, `field_hints`, `nearby_hints`, `overlays`, `landmark_options`, `yolo_payload`, `instruction_text`, `destination`, `uia_ranking`, `scrollbar_press`, `recording_uia`, `detect`, `full_image`, `efp_peer`, `at_point`, `fallback`, `scrollbar_tracks`, `pipeline`. The functions call each other heavily, so 13 small shared helpers (point-in-box tests, dict/detection converters, bbox tuples) moved down into `detections`, YOLO payload loading got its own leaf module, and two YOLO-fallback builders moved to `fallback`; that broke 12 import cycles. Empty `if TYPE_CHECKING: pass` blocks left by ruff were removed; 3 modules keep the `numpy` type import. All 255 top-level statements moved unchanged. `__init__.py` re-exports 117 names, including `format_nearby_context_comment` (from `nearby_side`) imported by `test_recorder_analyze.py`. Switched 13 `monkeypatch.setattr` and 74 `mock.patch` calls to the package helpers; `patch_package` now also works for imported names that only submodules hold (`imread_bgr`, `_ocr_boxes_on_bgr`, …). Affected test files: 535 passed. Full suite: 2,497 passed, 3 skipped. Old and new code produced byte-identical results (14.7 MB of JSON) for 83 real events in 4 recordings: cache rebuild, YOLO/OCR vision, nearby hints, and the recording page's primary, landmark, and pick target options. |
| 2026-12-23 | `src/brain/module.py` | Before this split, `nuitka-dev.bat` built every `verify_signals`, `uia_probe`, and `vision_context` submodule in 10 min 6 s, and the app launched cleanly. Split `BrainModule` (3,327 lines) into a package of 15 modules (28 to 627 lines each): `_constants`, `helpers`, `step_types` (the `BrainRuntime`, `BrainStepResult`, and `DeferredWindowVerify` dataclasses), `brain_module` (`BrainModule` with `__init__` and the class docstring), plus 11 method-only mixins: `step_records`, `script_seed`, `skip_on_fail`, `runtime_steps`, `tool_parsing`, `cached_replay`, `loop`, `deferred_verify`, `window_verify`, `repairs`, `process_step`. No import cycles. All 77 methods are AST-identical to the original, and all 26 top-level statements moved unchanged. `__init__.py` re-exports 32 names, including 11 private constants and helpers that tests import. Switched 77 `monkeypatch.setattr` calls to `patch_package_global`; 37 patches of `"src.brain.module.asyncio.sleep"` (which always patched the shared `asyncio` module) now target `"asyncio.sleep"`. Affected test files: 131 passed. Full suite: 2,497 passed, 2 skipped (test collection is identical to the previous commit: 2,499 tests). Hub smoke test passed. |
| 2026-12-23 | `src/recorder/window_snapshot.py` | Split into 15 submodules (69 to 519 lines each): `_constants`, `types`, `win32`, `caption_buttons`, `title_bar_close`, `snapshot`, `diff`, `verify_entries`, `verify_predicate`, `verify_selectors`, `verify_satisfied`, `window_change`, `click_window`, `click_window_screen`, `ocr_roi`. To break 2 import cycles, `_window_info_from_hwnd` moved into `snapshot` and `_entry_identity`/`_entries_match` moved into `verify_entries`. All 178 top-level statements moved unchanged (AST check). `__init__.py` re-exports 77 names, including 14 private helpers and constants that tests import. Switched 80 `monkeypatch.setattr` calls to `patch_package_global` and 87 `patch` calls to `patch_package`; 6 patches that reached `ctypes.windll.user32`, `time.sleep`, and `os.name` through the module now target those directly (same effect). Affected test files: 803 passed. Full suite: 2,497 passed, 2 skipped. Hub smoke test passed. Live calls (snapshot of 31 windows, window under the cursor, caption button bounds) work. |
| 2026-12-23 | `src/recorder/capture.py` | Split the 8,324-line file into a package of 27 modules (69 to 683 lines each). Top-level code: `_constants`, `records`, `keys`, `screenshots`, `listeners`, `typing_focus`, `scroll_signals`. `RecordingSession` (6,566 lines, 192 methods) is now `recording_session` (state, `__init__`, public accessors) plus 18 method-only mixins: `lifecycle`, `key_recovery`, `uia_status`, `idle_efp`, `event_cache`, `press_capture`, `settle_frames`, `event_queue`, `pre_key`, `text_input`, `pending_gestures`, `deferred_work`, `press_efp`, `mouse_workers`, `typing_workers`, `window_step`, `mouse_callbacks`, `key_callbacks`. Event-debug and scroll re-read helpers call each other, so they share `scroll_signals`. Four static EFP helpers that call each other as `RecordingSession._...` stay in the main class so that lookup is unchanged. No name-mangled attributes. All 192 methods are AST-identical and all 121 top-level statements moved unchanged. `__init__.py` re-exports 51 names, including 29 private names used by other modules and tests (one test reads `_pending_capture_path` via `__import__`). Switched 27 `monkeypatch.setattr` calls to `patch_package_global` and 215 `patch` calls to `patch_package`; 57 patches of `pyautogui.position` and pynput `keyboard.Listener`/`mouse.Listener` through the module now target those modules directly (same effect). Affected test files: 197 passed. Full suite: 2,497 passed, 2 skipped. Hub smoke test passed. A live recording with real input hooks and two injected scroll notches gave the same result on old and new code: 2 scroll events, 18 files, matching `record.log` lines. |
| 2026-12-23 | `cua_mcp/select_mouse_target.py` | Split the 11,561-line file into 25 submodules (92 to 714 lines each, plus `attempt`): `_shared`, `vision_plan`, `detections`, `timing`, `yolo_prefetch`, `ocr_cache`, `ocr_pending`, `detect_bgr`, `similarity`, `overlays`, `candidate_filter`, `monitor_detect`, `landmarks`, `landmark_geometry`, `disambiguate`, `efp_identity`, `efp_scan`, `twin`, `geometry_verify`, `uia_first`, `uia_subtargets`, `capture_candidates`, `ui_change`, `find_point` (`find_mouse_point`, `resolve_mouse_point`), `attempt`. `attempt` is 2,791 lines because `_find_mouse_point_attempt` is one 2,634-line function; splitting it needs code changes, so it is listed as a Phase 5 follow-up. To break 3 import cycles, five message/threshold constants and the two click-window miss log helpers moved into `_shared`, and `_recapture_deferred_subtarget_yolo` moved into `capture_candidates`. All 292 top-level statements moved unchanged (AST check). `__init__.py` re-exports 153 package names plus 28 names the module imported (for example `UiDetection`, `YOLO_CLASS_TEXT`, `_log_info`), which tests read or patch through the `smt` alias. Switched 518 `monkeypatch.setattr` calls (string and alias forms) to `patch_package_global`. One test assigned `smt._probe_efp_leaf_at = ...` directly; after the split that no longer reached the caller, so the test used the live desktop and failed depending on order. It now uses `patch_package_global`; a scan found no other direct module assignments in tests for any split package. Affected test files: 674 passed. Full suite: 2,497 passed, 2 skipped. Hub smoke test passed. An old-vs-new detection comparison on real screenshots could not run: the Triton inference server refused connections, and old and new code failed identically. |
| 2026-12-24 | Nuitka check after Phase 3 | `nuitka-dev.bat` built every module of the four new Phase 3 packages (`src.brain.module` 16, `src.recorder.window_snapshot` 16, `src.recorder.capture` 27, `cua_mcp.select_mouse_target` 26, counting `__init__`) in 13 min 45 s, and `ComputerAgent.exe` launched and kept running. |
| 2026-12-24 | `tests/test_runs_report_server.py` | Phase 4 layout (chosen): each big test file is cut into contiguous topic chunks in the original test order, with flat unique names (`tests/test_<area>_<topic>.py`, because pytest here imports test files by base name), and its non-test helpers/fixtures move in order to `tests/<area>_support.py` (no `test_` prefix, so it is not collected). Split into `test_runs_report_server_delete.py` (32 tests, deletion endpoints) and `test_runs_report_server_event_edits.py` (33 tests, event edits, adds, and replay-overlay changes); 9 helpers moved to `runs_report_server_support.py`. All 65 tests are AST-identical and collected under the same names; helper statements are identical and in order. 65 passed. |
| 2026-12-24 | `tests/test_uia_probe.py` | Split into `test_uia_probe_find.py` (42 tests: control type sets, find by name/path, bring into view, element boxes), `test_uia_probe_efp_payloads.py` (46: EFP payloads, labels, scrollbar rects, rect filters), and `test_uia_probe_walk.py` (39: tree walks, EFP leaf promotion, parents, OCR clip); 6 helpers moved to `uia_probe_support.py`. All 127 tests AST-identical and collected under the same names; 127 passed. |
| 2026-12-24 | `tests/test_recorder_vision_context.py` | Split into `test_recorder_vision_context_click_primary.py` (43 tests: click primary, vision at a point, nearest candidates), `test_recorder_vision_context_uia_ranking.py` (40: recording UIA detections, UIA ranking, per-event pipeline), and `test_recorder_vision_context_hints.py` (50: field hints, instruction text, drag destinations, scrollbar tracks); 4 helpers moved to `recorder_vision_context_support.py`. All 133 tests AST-identical and collected under the same names; 133 passed. |
| 2026-12-24 | `tests/test_session_html.py` | Split into `test_session_html_session_and_index.py` (25 tests: session step pages, runs index), `test_session_html_recording_page.py` (24: recording page screenshots, overlays, verify conditions), and `test_session_html_recording_details.py` (36: tool calls, typed text candidates, step summaries); 9 helpers moved to `session_html_support.py`. All 85 tests AST-identical and collected under the same names; 85 passed. The one ruff warning (unused local `live`) was already in the original. |
| 2026-12-24 | `tests/test_recorder_window_snapshot.py` | Split into `test_recorder_window_snapshot_diff.py` (62 tests: diffs, caption buttons, window changes, OCR regions), `test_recorder_window_snapshot_click_window.py` (33: click-window matching), and `test_recorder_window_snapshot_verify.py` (45: window-verify predicates and selectors); 4 helpers moved to `recorder_window_snapshot_support.py`. The autouse fixture `_no_live_window_at_point` is imported into every chunk, and `pytest --setup-plan` confirms it runs for all 140 tests. All 140 tests AST-identical and collected under the same names; 140 passed. |
| 2026-12-24 | `tests/test_recorder_analyze.py` | Split into `test_recorder_analyze_nearby_hints.py` (41 tests), `test_recorder_analyze_session.py` (26: caption roles, whole-session analysis), `test_recorder_analyze_instruction_offsets.py` (60: click/drag/scroll offsets, scrollbar tracks), and `test_recorder_analyze_event_cache.py` (39: per-event cache analysis, outcomes, rebuilt pointer instructions); 14 helpers moved to `recorder_analyze_support.py`. All 166 tests AST-identical and collected under the same names; 166 passed. |
| 2026-12-24 | `tests/test_recorder_capture.py` | Split into `test_recorder_capture_keys_and_ime.py` (48 tests), `test_recorder_capture_text_and_scroll.py` (31: pending text edits, scroll gestures, re-reads), `test_recorder_capture_press_probes.py` (37: press-time EFP probes, scroll reads, pre-click shots), and `test_recorder_capture_typing_signals.py` (40: typing during gestures, ready signals, missed typing); 12 helpers moved to `recorder_capture_support.py`. A first attempt let ruff delete two unused imports inside test bodies (already unused in the original); the splitter now protects imports nested in functions, and the redo has all 156 tests AST-identical and collected under the same names. 156 passed; the 4 ruff warnings were already in the original. During the first attempt `test_click_after_cache_comes_from_next_gesture_before_cache` failed once together with the known-flaky `test_ime_zh_to_en_keeps_shift_typed_letters`; it then passed 5 of 5 runs alone and in the full file, so it joins the timing-sensitive list. |
| 2026-12-24 | `tests/test_select_mouse_target.py` | Split into 8 files: `_detection` (38 tests), `_labels_and_scrollbars` (80), `_similarity_and_landmarks` (67), `_resolve_point` (29), `_replay` (30), `_uia_first` (24), `_efp_twins` (21), `_uia_fallbacks` (24), each `tests/test_select_mouse_target<suffix>.py`; 21 helpers moved to `select_mouse_target_support.py`. All 313 tests AST-identical and collected under the same names; 313 passed. The 3 ruff warnings were already in the original. `test_toggle_subtarget_skip.py` imported two helpers from the old test module inside a function (missed by a top-level-only search); it now imports them from `select_mouse_target_support`. Full suite: 2,497 passed, 2 skipped (2,499 collected, same as before Phase 4). |
| 2026-12-24 | Docs | `README.md` gained a "Code layout" section (the 12 packages and what each holds) and a note on the split test files and `tests/package_patch.py`. Old single-file paths in `docs/recording-flow.md`, `docs/replay-flow.md`, `docs/uia-replay-path.html`, `RECORDING_LOOPS.md`, and `VERIFICATION.md` now point to the submodule that defines each named function. |
| 2026-12-24 | Cursor rules | Added `.cursor/rules/module-size-and-packages.mdc` (applies to `src/`, `cua_mcp/`, `app_*.py`: keep modules under ~1,500 lines, facade + submodule layout, mixins for huge classes, `global` and name-mangling cautions) and `.cursor/rules/tests-packages-and-patching.mdc` (applies to `tests/`: use `patch_package_global` / `patch_package`, patch stdlib/third-party objects directly, no direct module assignments, test file naming and `*_support.py` helpers). |
| 2026-12-24 | Callers import private names from submodules | 60 imports in 41 production files (`src/`, `cua_mcp/`, `scripts/`, `app_ocr_verify_tk.py`) that took private names from a package facade now import them from the defining submodule; public names still come from the facade. `_log_info` still comes from `cua_mcp.select_mouse_target` because a test captures logs by patching it there. `app_ocr_viewer_tk.py` no longer star-imports `src.ocr_viewer` (nothing imports the launcher). Ruff output unchanged; all 40 changed modules import; full suite: 2,497 passed, 2 skipped. |
| 2026-12-24 | Slimmed package facades | Removed 151 re-exports that nothing outside their package uses (mixin classes, internal helpers and constants, names whose callers now import from submodules) from 10 facades; `src.common.session_html` had none to drop and `src.hub` already exported nothing. Every removed name is still defined in its submodule. Kept `_pending_capture_path` (a test reads it through `__import__`). Ruff clean; all 306 modules under `src/`, `cua_mcp/` and the root scripts import; both OCR GUIs start; full suite: 2,497 passed, 2 skipped. |
| 2026-12-24 | Final `nuitka.bat` build | RELEASE build succeeded in 15:38 as `dist\ComputerAgent_v1.0.0.192_20261224_093050.exe` (96 MB, file version 1.0.0.192); the build script committed `VERSION`, `VERSION_LOG.md` and `version_state.json` as "Release v1.0.0.192 changelog." The exe starts and shows the hub window with the saved recordings. Record and replay not yet exercised in the exe. |
