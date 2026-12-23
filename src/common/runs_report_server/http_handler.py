"""Request handler that routes the report page API calls."""

from __future__ import annotations

import json
from http.server import SimpleHTTPRequestHandler
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from src.common.session_html import (
    refresh_session_html_if_stale,
)
from src.common.runs_report_server._constants import (
    _DELETE_PATH_RE,
    _BUG_PATH_RE,
    _RENAME_PATH_RE,
    _REBUILD_PATH_RE,
    _LANDMARKS_PATH_RE,
    _EVENT_DELETE_PATH_RE,
    _EVENTS_BULK_DELETE_PATH_RE,
    _EVENT_TEXT_PATH_RE,
    _EVENT_EXPECTED_OUTCOME_PATH_RE,
    _EVENT_VERIFY_CONDITIONS_PATH_RE,
    _RECORDING_VERIFICATIONS_PATH_RE,
    _EVENT_INSTRUCTION_PATH_RE,
    _EVENT_CHAR_TARGET_PATH_RE,
    _EVENT_STEP_FAIL_POLICY_PATH_RE,
    _EVENT_YOLO_OCR_PATH_RE,
    _EVENT_PICK_TARGET_PATH_RE,
    _EVENT_ADD_PATH_RE,
)
from src.common.runs_report_server.run_folders import (
    delete_run_report_folder,
    _static_allowed_roots,
    rename_recording_folder,
    rebuild_recording_html_report,
    zip_run_report_to_bug_share,
)
from src.common.runs_report_server.event_delete import (
    delete_recording_events,
    delete_recording_event,
)
from src.common.runs_report_server.event_add import (
    add_recording_event,
)
from src.common.runs_report_server.event_edits import (
    apply_recording_event_landmarks,
    apply_recording_event_text,
    apply_recording_event_step_fail_policy,
    apply_recording_event_expected_outcome,
    apply_recording_event_verify_conditions,
    apply_recording_verifications,
    apply_recording_event_instruction,
    apply_recording_event_char_target,
)
from src.common.runs_report_server.event_targets import (
    rerun_recording_event_yolo_ocr,
    pick_recording_event_target,
)


def _make_handler(runs_root: Path) -> type[SimpleHTTPRequestHandler]:
    root = runs_root.resolve()
    allowed_roots = _static_allowed_roots(root)
    denied_path = str((root / ".runs-report-denied" / "missing").resolve())

    class RunsReportHandler(SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(root), **kwargs)

        def translate_path(self, path: str) -> str:  # noqa: A003
            translated = Path(super().translate_path(path)).resolve()
            for allowed in allowed_roots:
                try:
                    translated.relative_to(allowed)
                except ValueError:
                    continue
                return str(translated)
            return denied_path

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            # Keep hub console quiet during normal browsing.
            return

        def handle(self) -> None:  # noqa: A003
            try:
                super().handle()
            except ConnectionError:
                # Browser closed the socket after the handler finished the
                # mutation (common on Windows while a large delete was in flight).
                return

        def do_GET(self) -> None:  # noqa: N802
            self._refresh_requested_session_html()
            super().do_GET()

        def do_HEAD(self) -> None:  # noqa: N802
            self._refresh_requested_session_html()
            super().do_HEAD()

        def _refresh_requested_session_html(self) -> None:
            parsed = urlparse(self.path)
            if Path(unquote(parsed.path)).name != "session_steps.html":
                return
            try:
                translated = Path(self.translate_path(parsed.path))
            except (OSError, ValueError):
                return
            if translated.name != "session_steps.html":
                return
            try:
                refresh_session_html_if_stale(translated.parent)
            except (OSError, ValueError):
                return

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)
            delete_match = _DELETE_PATH_RE.fullmatch(path)
            bug_match = _BUG_PATH_RE.fullmatch(path)
            landmarks_match = _LANDMARKS_PATH_RE.fullmatch(path)
            event_text_match = _EVENT_TEXT_PATH_RE.fullmatch(path)
            event_outcome_match = _EVENT_EXPECTED_OUTCOME_PATH_RE.fullmatch(path)
            event_verify_match = _EVENT_VERIFY_CONDITIONS_PATH_RE.fullmatch(path)
            recording_verifications_match = _RECORDING_VERIFICATIONS_PATH_RE.fullmatch(path)
            event_instruction_match = _EVENT_INSTRUCTION_PATH_RE.fullmatch(path)
            event_char_target_match = _EVENT_CHAR_TARGET_PATH_RE.fullmatch(path)
            event_step_fail_policy_match = _EVENT_STEP_FAIL_POLICY_PATH_RE.fullmatch(path)
            event_yolo_ocr_match = _EVENT_YOLO_OCR_PATH_RE.fullmatch(path)
            event_pick_target_match = _EVENT_PICK_TARGET_PATH_RE.fullmatch(path)
            event_delete_match = _EVENT_DELETE_PATH_RE.fullmatch(path)
            events_bulk_delete_match = _EVENTS_BULK_DELETE_PATH_RE.fullmatch(path)
            event_add_match = _EVENT_ADD_PATH_RE.fullmatch(path)

            if delete_match is not None:
                run_id = delete_match.group(1)
                try:
                    deleted = delete_run_report_folder(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, "deleted": deleted.name})
                return

            if bug_match is not None:
                run_id = bug_match.group(1)
                try:
                    dest = zip_run_report_to_bug_share(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(
                    200,
                    {"ok": True, "run_id": run_id, "copied_to": str(dest)},
                )
                return

            rename_match = _RENAME_PATH_RE.fullmatch(path)
            if rename_match is not None:
                run_id = rename_match.group(1)
                try:
                    body = self._read_json_body()
                    result = rename_recording_folder(
                        root, run_id, body.get("name")
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            rebuild_match = _REBUILD_PATH_RE.fullmatch(path)
            if rebuild_match is not None:
                run_id = rebuild_match.group(1)
                try:
                    result = rebuild_recording_html_report(root, run_id)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if landmarks_match is not None:
                run_id = landmarks_match.group(1)
                event_index_raw = landmarks_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_landmarks(
                        root,
                        run_id,
                        event_index,
                        selected=body.get("selected"),
                        selected_end=body.get("selected_end"),
                        primary_index=body.get("primary_index"),
                        primary_end_index=body.get("primary_end_index"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_text_match is not None:
                run_id = event_text_match.group(1)
                event_index_raw = event_text_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_text(
                        root,
                        run_id,
                        event_index,
                        text=body.get("text"),
                        source=body.get("source"),
                        choice_text=body.get("choice_text"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_outcome_match is not None:
                run_id = event_outcome_match.group(1)
                event_index_raw = event_outcome_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_expected_outcome(
                        root,
                        run_id,
                        event_index,
                        expected_outcome=body.get("expected_outcome"),
                        use_expected_outcome=body.get("use_expected_outcome"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_verify_match is not None:
                run_id = event_verify_match.group(1)
                event_index_raw = event_verify_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_verify_conditions(
                        root,
                        run_id,
                        event_index,
                        disabled=body.get("disabled"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if recording_verifications_match is not None:
                run_id = recording_verifications_match.group(1)
                try:
                    body = self._read_json_body()
                    result = apply_recording_verifications(
                        root,
                        run_id,
                        enabled=body.get("enabled"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_instruction_match is not None:
                run_id = event_instruction_match.group(1)
                event_index_raw = event_instruction_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_instruction(
                        root,
                        run_id,
                        event_index,
                        instruction=body.get("instruction"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_char_target_match is not None:
                run_id = event_char_target_match.group(1)
                event_index_raw = event_char_target_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_char_target(
                        root,
                        run_id,
                        event_index,
                        use_char_target=body.get("use_char_target"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_step_fail_policy_match is not None:
                run_id = event_step_fail_policy_match.group(1)
                event_index_raw = event_step_fail_policy_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = apply_recording_event_step_fail_policy(
                        root,
                        run_id,
                        event_index,
                        skip_on_fail=body.get("skip_on_fail"),
                        continue_only_on_fail=body.get("continue_only_on_fail"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_yolo_ocr_match is not None:
                run_id = event_yolo_ocr_match.group(1)
                event_index_raw = event_yolo_ocr_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    result = rerun_recording_event_yolo_ocr(root, run_id, event_index)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_pick_target_match is not None:
                run_id = event_pick_target_match.group(1)
                event_index_raw = event_pick_target_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    body = self._read_json_body()
                    result = pick_recording_event_target(
                        root,
                        run_id,
                        event_index,
                        primary_index=body.get("primary_index"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except RuntimeError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_add_match is not None:
                run_id = event_add_match.group(1)
                try:
                    body = self._read_json_body()
                    result = add_recording_event(
                        root,
                        run_id,
                        kind=body.get("kind"),
                        after_event_index=body.get("after_event_index"),
                        instruction=body.get("instruction"),
                        expected_outcome=body.get("expected_outcome"),
                        text=body.get("text"),
                        key=body.get("key"),
                        keys=body.get("keys"),
                        scroll_delta=body.get("scroll_delta"),
                        duration_seconds=body.get("duration_seconds"),
                        presence=body.get("presence"),
                        then_action=body.get("then_action"),
                    )
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if events_bulk_delete_match is not None:
                run_id = events_bulk_delete_match.group(1)
                try:
                    body = self._read_json_body()
                    raw_indices = body.get("event_indices")
                    if not isinstance(raw_indices, list):
                        raise ValueError("event_indices must be a list")
                    event_indices: list[int] = []
                    for item in raw_indices:
                        if isinstance(item, bool) or not isinstance(item, int):
                            raise ValueError("invalid event index")
                        event_indices.append(item)
                    result = delete_recording_events(root, run_id, event_indices)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            if event_delete_match is not None:
                run_id = event_delete_match.group(1)
                event_index_raw = event_delete_match.group(2)
                try:
                    event_index = int(event_index_raw)
                    result = delete_recording_event(root, run_id, event_index)
                except ValueError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(500, {"ok": False, "error": str(exc)})
                    return
                self._send_json(200, {"ok": True, **result})
                return

            self._send_json(404, {"ok": False, "error": "not found"})

        def _read_json_body(self) -> dict[str, Any]:
            length_raw = self.headers.get("Content-Length", "0")
            try:
                length = int(length_raw)
            except ValueError as exc:
                raise ValueError("invalid content length") from exc
            if length < 0 or length > 1_000_000:
                raise ValueError("invalid content length")
            raw = self.rfile.read(length) if length else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid json body") from exc
            if not isinstance(payload, dict):
                raise ValueError("json body must be an object")
            return payload

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

    return RunsReportHandler
