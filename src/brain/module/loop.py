"""The LLM tool loop for one step."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from cua_mcp.tools import (
    get_mode_tool_functions,
)
from src.common.models import (
    ToolCommand,
)
from src.common.instruction_tool_cache import (
    extract_tool_calls_from_messages,
    lookup_tool_calls,
    upsert_tool_calls,
)
from src.common.prompting import get_prompt
from src.common.runtime_context import (
    SCRIPT_PATH_ENV,
    use_tool_cache_enabled,
)

from src.brain.module.helpers import (
    ROLE_USER,
    ROLE_TOOL,
    _MAX_INNER_DECIDE_STEPS,
    stamp_message,
)


class LoopMixin:
    """The LLM tool loop for one step."""

    async def loop(self) -> bool:
        """Run the capture → LLM (with tools) → execute tools loop until the model returns no tool calls or cap is hit."""
        if self._hand is None:
            raise RuntimeError("BrainModule requires hand=HandModule(...) for the decide/execute loop")
        if self._eye is None:
            raise RuntimeError("BrainModule requires eye=EyeModule(...) to capture screenshots for the decide loop")

        self._hold_step_retry_reason = None
        self._step_skipped_following_actions = False
        goal = self._current_goal()
        first_prompt = get_prompt("brain_decide_action").format(task=goal)
        second_prompt = get_prompt("brain_decide_action_2").format(task=goal)
        tool_functions = get_mode_tool_functions()
        tool_names = {tool.__name__ for tool in tool_functions}
        if "move_mouse_visual" in tool_names and "move_mouse" not in tool_names:
            mode_tool_policy = (
                "\n\nMode tool policy: move_mouse is unavailable. Use move_mouse_visual "
                "for movement to a named on-screen target."
            )
        elif "move_mouse" in tool_names and "move_mouse_visual" not in tool_names:
            mode_tool_policy = (
                "\n\nMode tool policy: move_mouse_visual is unavailable. Use move_mouse "
                "for movement to a named on-screen target."
            )
        else:
            mode_tool_policy = ""
        first_prompt += mode_tool_policy
        second_prompt += mode_tool_policy

        # Recording runs always prefer compiled tool calls from the recording folder.
        # The hub "use tool cache" flag only gates the global runs/instruction cache.
        # Do not call ensure_recording_tool_cache here: main.py ensures once at run
        # start, and hub edits rebuild the cache on save. Re-ensuring every step
        # re-parses huge analysis JSON (window_snapshot_debug) for no benefit.
        cached_calls = None
        script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
        if script_path_raw:
            from src.common.script_helper import recording_run_dir
            from src.recorder.compile_tool_calls import recording_tool_cache_path

            recording_dir = recording_run_dir(Path(script_path_raw))
            if recording_dir is not None:
                cached_calls = lookup_tool_calls(
                    goal, path=recording_tool_cache_path(recording_dir)
                )
        if not cached_calls and use_tool_cache_enabled():
            cached_calls = lookup_tool_calls(goal)
        if cached_calls:
            self.manager.log_info(
                f"Instruction tool cache hit ({len(cached_calls)} tool call(s)); replaying"
            )
            replay = await self._try_replay_cached_tools(goal, cached_calls)
            if replay == "ok":
                return True
            if replay == "hold_retry":
                self.manager.log_info(
                    "Cache replay move_mouse failed; holding step for overlay retry"
                )
                return False
            if replay == "anchor_miss":
                self.manager.log_info(
                    "Cache replay found no similarity match for the recorded target; "
                    "failing the step"
                )
                return False
            self.manager.log_info("Cache replay failed; falling back to LLM decide loop")

        messages: list[dict[str, Any]] = []
        step_succeeded = False
        llm_path_used = False
        # Actions that returned ok=false and have not succeeded on a later retry.
        unresolved_tool_failures: set[str] = set()

        for _ in range(_MAX_INNER_DECIDE_STEPS):
            try:
                llm_path_used = True
                all_image_paths = await self._eye.capture_separated_images()
                before_screenshot = self._primary_decision_screenshot(all_image_paths)
                # Matching recording: this decide-frame seals the previous last-tool after.
                await self._seal_pending_after_with_before(before_screenshot)
                user_content = first_prompt if not messages else second_prompt
                messages.append(
                    stamp_message(
                        {
                            "role": ROLE_USER,
                            "content": user_content,
                            "images": all_image_paths,
                        }
                    )
                )
                response_message = await self.ollama.chat_messages(
                    self.settings.brain_lm,
                    messages=messages,
                    tools=tool_functions,
                )
                if not response_message:
                    self.manager.log_error("LLM returned empty response")
                    break
                response_message_dict = stamp_message(self.sanitize_message(response_message))
                messages.append(response_message_dict)

                raw_tool_calls = list(response_message.tool_calls or [])
                real_tool_calls = [
                    call
                    for call in raw_tool_calls
                    if not self._is_pseudo_end_tool_name(
                        getattr(getattr(call, "function", None), "name", None)
                    )
                ]
                pseudo_end_calls = [
                    call
                    for call in raw_tool_calls
                    if self._is_pseudo_end_tool_name(
                        getattr(getattr(call, "function", None), "name", None)
                    )
                ]

                if not raw_tool_calls:
                    outcome = self._parse_step_outcome(
                        getattr(response_message, "content", None)
                    )
                    step_succeeded = self._resolve_step_success_from_outcome(
                        outcome,
                        unresolved_tool_failures,
                        missing_outcome_message=(
                            "Decide loop ended without tools but step outcome JSON was "
                            "missing/invalid"
                        ),
                    )
                    break

                if not real_tool_calls and pseudo_end_calls:
                    end_call = pseudo_end_calls[0]
                    end_name = getattr(end_call.function, "name", "finish")
                    end_args = dict(getattr(end_call.function, "arguments", {}) or {})
                    outcome = self._parse_step_outcome_from_arguments(end_args)
                    if outcome is None:
                        outcome = self._parse_step_outcome(
                            getattr(response_message, "content", None)
                        )
                    self.manager.log_info(
                        f"Model emitted pseudo end tool '{end_name}'; treating arguments "
                        "as step outcome JSON (not executing)"
                    )
                    step_succeeded = self._resolve_step_success_from_outcome(
                        outcome,
                        unresolved_tool_failures,
                        missing_outcome_message=(
                            f"Pseudo end tool '{end_name}' lacked valid status/reason"
                        ),
                    )
                    break

                if pseudo_end_calls:
                    ignored = ", ".join(
                        sorted(
                            {
                                str(getattr(call.function, "name", "finish"))
                                for call in pseudo_end_calls
                            }
                        )
                    )
                    self.manager.log_info(
                        f"Ignoring pseudo end tool(s) mixed with real tools: {ignored}"
                    )

                abort_step = False
                for tool_call in real_tool_calls:
                    arguments = self._normalize_tool_arguments(
                        tool_call.function.arguments
                    )
                    try:
                        normalized_name = await self._normalize_tool_name(
                            tool_call.function.name, arguments
                        )
                    except Exception as e:
                        self.manager.log_error(f"Error normalizing tool name: {e}")
                        step_succeeded = False
                        abort_step = True
                        break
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
                        unresolved_tool_failures.add(result.action)
                        # Do not run dependent follow-ups (e.g. click after failed move_mouse).
                        # Continue the decide loop so the model can retry or end as failed.
                        break
                    unresolved_tool_failures.discard(result.action)
                if abort_step:
                    break
                continue
            finally:
                self._save_step_messages(messages)
        else:
            self.manager.log_info(
                f"Brain inner loop reached max steps ({_MAX_INNER_DECIDE_STEPS}) without model completion"
            )
            step_succeeded = False

        if step_succeeded and llm_path_used:
            tool_calls = extract_tool_calls_from_messages(messages)
            if tool_calls:
                upsert_tool_calls(goal, tool_calls, source_run_id=self.run_id)
                self.manager.log_info(
                    f"Instruction tool cache updated ({len(tool_calls)} tool call(s))"
                )
                script_path_raw = (os.environ.get(SCRIPT_PATH_ENV) or "").strip()
                if script_path_raw:
                    from src.common.script_helper import recording_run_dir
                    from src.recorder.compile_tool_calls import (
                        mirror_tool_calls_into_recording,
                    )

                    recording_dir = recording_run_dir(Path(script_path_raw))
                    if recording_dir is not None:
                        mirror_tool_calls_into_recording(
                            recording_dir,
                            goal,
                            tool_calls,
                            source_run_id=self.run_id,
                        )
                        self.manager.log_info(
                            "Recording instruction tool cache updated "
                            f"({len(tool_calls)} tool call(s))"
                        )

        await self._flush_eye_pending_saves()
        return step_succeeded
