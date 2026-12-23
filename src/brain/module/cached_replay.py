"""Replay cached tool calls for a script step."""

from __future__ import annotations

import json
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

from cua_mcp.select_mouse_target import (
    require_similarity_match,
)
from src.common.io_utils import read_json
from src.common.models import (
    ToolCommand,
)
from src.common.runtime_context import (
    SCRIPT_PATH_ENV,
)
from src.recorder.window_snapshot import (
    omit_click_window_from_tool_calls,
    window_verify_condition_enabled,
)

from src.brain.module.helpers import (
    ROLE_USER,
    ROLE_TOOL,
    ROLE_ASSISTANT,
    stamp_message,
)


class CachedReplayMixin:
    """Replay cached tool calls for a script step."""

    def _cached_calls_omitting_disabled_click_window(
        self,
        cached_calls: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Drop locate ``click_window`` ROI args when the step checkbox is off."""
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if not script_path_raw:
            return cached_calls
        try:
            from src.common.script_helper import recording_run_dir

            recording_dir = recording_run_dir(Path(script_path_raw))
            event_ids = self._script_event_indices
            step_index = self._script_step_index
            event_index = (
                event_ids[step_index]
                if 0 <= step_index < len(event_ids)
                and isinstance(event_ids[step_index], int)
                else None
            )
            if recording_dir is None or event_index is None:
                return cached_calls
            analysis = read_json(
                Path(recording_dir) / "analysis" / f"event_{int(event_index):03d}.json",
                None,
            )
            if not isinstance(analysis, dict):
                return cached_calls
            if window_verify_condition_enabled(
                analysis.get("window_verify_disabled"),
                "click_window",
            ):
                return cached_calls
            stripped = omit_click_window_from_tool_calls(cached_calls)
            self.manager.log_info(
                "click_window disabled; omitting locate ROI "
                f"event={int(event_index)}"
            )
            return stripped
        except Exception as exc:
            self.manager.log_info(
                f"click_window disable strip skipped: {exc}"
            )
            return cached_calls

    async def _try_replay_cached_tools(
        self,
        goal: str,
        cached_calls: list[dict[str, Any]],
    ) -> Literal["ok", "fallback", "anchor_miss", "hold_retry"]:
        """Execute cached tool calls in order.

        ``ok`` means every tool succeeded. ``hold_retry`` means ``move_mouse``
        failed; the caller holds the step so the overlay counts down and the
        same step runs again, without asking the model to pick another window.
        ``anchor_miss`` means some other recorded target had no similarity
        match; the caller must fail the step instead of asking the model to
        re-pick visually. ``fallback`` is any other replay failure, which still
        goes to the decide loop.
        """
        cached_calls = self._cached_calls_omitting_disabled_click_window(cached_calls)
        all_image_paths = await self._eye.capture_separated_images()
        before_screenshot = self._primary_decision_screenshot(all_image_paths)
        # Matching recording: this step's before is the previous step's after.
        await self._seal_pending_after_with_before(before_screenshot)
        messages: list[dict[str, Any]] = [
            stamp_message(
                {
                    "role": ROLE_USER,
                    "content": f"Cache replay for task: {goal}",
                    "images": all_image_paths,
                    "cache_replay": True,
                }
            ),
            stamp_message(
                {
                    "role": ROLE_ASSISTANT,
                    "tool_calls": [
                        {
                            "function": {
                                "name": call["name"],
                                "arguments": call["arguments"],
                            }
                        }
                        for call in cached_calls
                    ],
                    "cache_replay": True,
                }
            ),
        ]

        repair_binding = nullcontext()
        fallback_binding = nullcontext()
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if not script_path_raw:
            self.manager.log_info(
                "UIA replay repair setup skipped: SCRIPT_PATH unset"
            )
        else:
            try:
                from src.common.script_helper import recording_run_dir
                from src.recorder.uia_replay_repair import (
                    bind_uia_replay_repairs,
                    bind_yolo_ocr_fallbacks,
                    replay_repair_slots,
                    yolo_ocr_fallback_slots,
                )

                recording_dir = recording_run_dir(Path(script_path_raw))
                event_ids = self._script_event_indices
                step_index = self._script_step_index
                event_index = (
                    event_ids[step_index]
                    if 0 <= step_index < len(event_ids)
                    and isinstance(event_ids[step_index], int)
                    else None
                )
                if recording_dir is not None and event_index is not None:
                    slots = replay_repair_slots(
                        recording_dir, int(event_index), cached_calls
                    )
                    if slots:
                        armed = sum(1 for slot in slots if slot is not None)
                        repair_binding = bind_uia_replay_repairs(slots)
                        self.manager.log_info(
                            "UIA replay repair slots bound "
                            f"event={int(event_index)} "
                            f"armed={armed}/{len(slots)} "
                            f"dir={recording_dir}"
                        )
                    else:
                        self.manager.log_info(
                            "UIA replay repair no slots "
                            f"event={int(event_index)} dir={recording_dir}"
                        )
                    fallback_slots = yolo_ocr_fallback_slots(
                        recording_dir, int(event_index), cached_calls
                    )
                    if fallback_slots:
                        fallback_binding = bind_yolo_ocr_fallbacks(fallback_slots)
                elif recording_dir is None:
                    self.manager.log_info(
                        "UIA replay repair setup skipped: "
                        f"recording_dir unresolved script={script_path_raw!r}"
                    )
                else:
                    self.manager.log_info(
                        "UIA replay repair setup skipped: "
                        f"no event_index step={step_index} "
                        f"event_ids={len(event_ids)}"
                    )
            except Exception as exc:
                self.manager.log_info(f"UIA replay repair setup skipped: {exc}")

        try:
            with repair_binding, fallback_binding:
                with require_similarity_match():
                    for call in cached_calls:
                        arguments = self._normalize_tool_arguments(call.get("arguments"))
                        try:
                            normalized_name = await self._normalize_tool_name(
                                call["name"], arguments
                            )
                        except Exception as e:
                            self.manager.log_error(
                                f"Cache replay: error normalizing tool name: {e}"
                            )
                            self._save_step_messages(messages)
                            return "fallback"
                        arguments = self._enrich_tool_arguments(
                            normalized_name, arguments, goal
                        )
                        result = await self._hand.execute_tool_command(
                            ToolCommand(
                                action=normalized_name,
                                args=arguments,
                                screenshot_before_path=before_screenshot,
                            )
                        )
                        self._mark_pending_after_capture()
                        self._remember_replay_press_point(result)
                        self._remember_close_windows_success(result)
                        messages.append(
                            stamp_message(
                                {
                                    "role": ROLE_TOOL,
                                    "content": json.dumps(
                                        self.sanitize_execution_result(result),
                                        ensure_ascii=False,
                                    ),
                                }
                            )
                        )
                        if not result.ok:
                            self._append_failed_tool_call(
                                result.action,
                                self._step_transcript_counter,
                                self._script_step_index,
                            )
                            self._save_step_messages(messages)
                            if result.action == "move_mouse":
                                message = (result.message or "").strip()
                                self._hold_step_retry_reason = (
                                    message or "move_mouse failed"
                                )
                                return "hold_retry"
                            if self._is_recorded_anchor_miss(result):
                                return "anchor_miss"
                            return "fallback"
                        skip_rest, skip_reason = (
                            self._should_skip_following_actions(result)
                        )
                        if skip_rest:
                            self._step_skipped_following_actions = True
                            self.manager.log_info(
                                "Cache replay: canceling remaining tool call(s) "
                                f"after {result.action} "
                                f"({skip_reason or 'already_in_state'})"
                            )
                            break

            self._save_step_messages(messages)
            return "ok"
        finally:
            await self._flush_eye_pending_saves()
