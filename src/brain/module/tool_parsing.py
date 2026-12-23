"""Tool name/argument normalization, message sanitizing, and step outcome parsing."""

from __future__ import annotations

import re
from typing import Any

from cua_mcp.select_mouse_target import (
    RECORDED_ANCHOR_MISS_MESSAGE,
)
from cua_mcp.tools import (
    TOOL_FUNCTIONS,
    mcp_server,
)
from ollama import Message
from pydantic import ValidationError
from cua_mcp.llm_json import extract_json_object_string, parse_json_object, repair_json_object_text
from src.common.models import (
    BrainStepOutcome,
    ExecutionResult,
    ScriptStepVerifyResult,
)
from src.common.llm_text import strip_llm_quote_wrappers
from src.common.nearby_side import enrich_tool_arguments_from_goal

from src.brain.module.helpers import (
    ROLE_THINKING,
    _PSEUDO_END_TOOL_NAMES,
    prune_nulls,
)


class ToolParsingMixin:
    """Tool name/argument normalization, message sanitizing, and step outcome parsing."""

    @staticmethod
    def _normalize_tool_arguments(arguments: dict[str, Any] | None) -> dict[str, Any]:
        """Copy tool args and strip model quote-wrapper tokens like ``<|"|>``."""
        raw = dict(arguments) if isinstance(arguments, dict) else {}
        cleaned = strip_llm_quote_wrappers(raw)
        return cleaned if isinstance(cleaned, dict) else raw

    def _enrich_tool_arguments(
        self, tool_name: str, arguments: dict[str, Any], goal: str
    ) -> dict[str, Any]:
        """Restore directed nearby sides from the step goal when the model stripped them."""
        enriched = enrich_tool_arguments_from_goal(tool_name, arguments, goal)
        for key in (
            "nearby_objects",
            "start_nearby_objects",
            "destination_nearby_objects",
        ):
            before = arguments.get(key)
            after = enriched.get(key)
            if after is not None and after != before:
                self.manager.log_info(
                    f"{tool_name}: restored nearby sides from goal "
                    f"{key}={before!r} -> {after!r}"
                )
        return enriched

    async def _normalize_tool_name(self, tool_name: str, arguments: dict | None = None) -> str:
        """
        Normalize model-emitted tool names to canonical callable names.

        Some model/tool providers return names like `action:click` while local
        tool registration uses `click`.
        """
        candidate = tool_name.strip()
        tools = await mcp_server.list_tools()        
        tool_names = [tool.name for tool in tools]
        if candidate in tool_names:
            return candidate
        if ":" in candidate:
            suffix = candidate.rsplit(":", 1)[-1].strip()
            if suffix in tool_names:
                return suffix
        # Some providers return wrapper tokens (e.g. "type") and place the
        # real action in arguments.
        args = arguments if isinstance(arguments, dict) else {}
        for key in ("action", "tool", "name", "type"):
            value = args.get(key)
            if not isinstance(value, str):
                continue
            value = value.strip()
            if value in tool_names:
                return value
            if ":" in value:
                suffix = value.rsplit(":", 1)[-1].strip()
                if suffix in tool_names:
                    return suffix
        return candidate

    async def _validate_tool_functions_match_mcp(self) -> None:
        """Ensure MCP-registered tool names match `TOOL_FUNCTIONS`; raises if they diverge."""
        tool_names = {tool.name for tool in await mcp_server.list_tools()}
        tool_functions = {tool_function.__name__ for tool_function in TOOL_FUNCTIONS}
        if tool_names != tool_functions:
            only_in_tool_names = tool_names - tool_functions
            only_in_tool_functions = tool_functions - tool_names
            self.manager.log_error(
                f"Tool names and tool functions do not match.\n"
                f"Only in tool names: {only_in_tool_names}\n"
                f"Only in tool functions: {only_in_tool_functions}"
            )
            raise RuntimeError("Tool names and tool functions do not match")

    def sanitize_execution_result(self, result: ExecutionResult) -> dict[str, Any]:
        """Strip noisy or redundant fields from tool execution results before logging into chat."""
        result_dict = result.model_dump()
        result_dict.pop("timestamp")
        result_dict.pop("screenshot_name", None)
        result_dict.pop("screenshot_before_path", None)
        result_dict.pop("screenshot_after_path", None)
        result_dict = prune_nulls(result_dict)       
        return result_dict
    
    def sanitize_message(self, message: Message) -> dict[str, Any]:
        """Prepare an Ollama assistant message dict for persistence (drops empty keys and thinking role)."""
        message_dict = message.model_dump()
        message_dict.pop(ROLE_THINKING)
        pop_list = []
        for key, value in message_dict.items():
            if not value:
                pop_list.append(key)
        for key in pop_list:
                message_dict.pop(key)
        return message_dict

    @staticmethod
    def _parse_json_object_from_model_content(content: str) -> dict[str, Any]:
        """Parse a JSON object from model text, stripping optional markdown code fences."""
        return parse_json_object(
            content,
            empty_error="Model returned empty content; expected a JSON object",
            decode_error_prefix="Model JSON decode failed",
        )

    @staticmethod
    def _recover_step_outcome_payload(content: str) -> dict[str, Any] | None:
        """Best-effort extract of status/reason when model JSON is malformed.

        Handles common LLM mistakes such as unescaped quotes inside ``reason``.
        """
        text = repair_json_object_text(content) or extract_json_object_string(content)
        status_match = re.search(r'"status"\s*:\s*"(completed|failed)"', text)
        if not status_match:
            return None
        reason = ""
        reason_match = re.search(r'"reason"\s*:\s*"(.*)"\s*}\s*$', text, re.DOTALL)
        if reason_match:
            reason = reason_match.group(1)
        return {"status": status_match.group(1), "reason": reason}

    @staticmethod
    def _is_pseudo_end_tool_name(tool_name: str | None) -> bool:
        """True for invented end-of-step tool names (not registered MCP tools)."""
        if not tool_name:
            return False
        return tool_name.strip().lower() in _PSEUDO_END_TOOL_NAMES

    def _parse_step_outcome(self, content: str | None) -> BrainStepOutcome | None:
        """Parse a structured step finish reply, or None if content is missing/invalid."""
        if not (content or "").strip():
            return None
        try:
            payload = self._parse_json_object_from_model_content(content or "")
            return BrainStepOutcome.model_validate(payload)
        except (ValueError, ValidationError, TypeError) as e:
            recovered = self._recover_step_outcome_payload(content or "")
            if recovered is not None:
                try:
                    outcome = BrainStepOutcome.model_validate(recovered)
                    self.manager.log_info(
                        "Step outcome JSON was malformed; recovered status/reason via fallback parser"
                    )
                    return outcome
                except (ValidationError, TypeError):
                    pass
            self.manager.log_error(f"Step outcome JSON parse/validation failed: {e}")
            return None

    def _parse_step_outcome_from_arguments(
        self, arguments: dict[str, Any] | None
    ) -> BrainStepOutcome | None:
        """Parse step outcome from a pseudo end-tool's arguments (status/reason)."""
        if not isinstance(arguments, dict):
            return None
        try:
            return BrainStepOutcome.model_validate(arguments)
        except (ValidationError, TypeError):
            status = arguments.get("status")
            if status not in ("completed", "failed"):
                return None
            reason = arguments.get("reason", "")
            if reason is None:
                reason = ""
            try:
                return BrainStepOutcome(status=status, reason=str(reason))
            except (ValidationError, TypeError):
                return None

    def _resolve_step_success_from_outcome(
        self,
        outcome: BrainStepOutcome | None,
        unresolved_tool_failures: set[str],
        *,
        missing_outcome_message: str,
    ) -> bool:
        """Apply a parsed step outcome to success/failure, logging the decision."""
        if outcome is None:
            self.manager.log_error(missing_outcome_message)
            return False
        if outcome.status == "completed":
            if unresolved_tool_failures:
                failed = ", ".join(sorted(unresolved_tool_failures))
                self.manager.log_info(
                    f"Model marked completed but unresolved tool failure(s) remain "
                    f"({failed}); treating step as failed. Model reason: {outcome.reason}"
                )
                return False
            self.manager.log_info(f"Step marked completed by model: {outcome.reason}")
            return True
        self.manager.log_info(f"Step marked failed by model: {outcome.reason}")
        return False

    def _apply_verify_branch(self, result: ScriptStepVerifyResult) -> bool:
        """Apply verification `branch` to `_script_step_index`. Returns whether all script lines are done.

        ``abort`` leaves the index unchanged; callers must treat it as a hard stop
        (``step_finished=False``) rather than continuing the script.
        """
        n = len(self.script_lines)
        idx = self._script_step_index

        if result.branch == "abort":
            self.manager.log_info(
                f"Verify: branch=abort; holding step and stopping run. {result.reason}"
            )
        elif result.branch == "smart":
            # Primary handling is in process_step (nested recovery); hold index like retry.
            self.manager.log_info(
                f"Verify: branch=smart; holding step for nested recovery. {result.reason}"
            )
        elif result.accomplished:
            if result.branch != "advance":
                self.manager.log_info(
                    f"Verify: accomplished with branch={result.branch}; advancing to next line. {result.reason}"
                )
            self._script_step_index = idx + 1
        elif result.branch == "retry":
            pass
        elif result.branch == "skip":
            self._script_step_index = idx + 1
        elif result.branch == "goto":
            assert result.target_step is not None
            target_0 = result.target_step - 1
            self._script_step_index = max(0, min(target_0, n - 1))
        elif result.branch == "advance":
            self.manager.log_info(
                f"Verify: not accomplished but branch=advance; holding step. {result.reason}"
            )

        run_complete = self._script_step_index >= n
        self.manager.log_info(
            f"Verify branch applied: index={self._script_step_index}/{n} "
            f"accomplished={result.accomplished} branch={result.branch} run_complete={run_complete} "
            f"reason={result.reason}"
        )
        return run_complete

    @staticmethod
    def _is_recorded_anchor_miss(result: ExecutionResult) -> bool:
        message = result.message or ""
        return RECORDED_ANCHOR_MISS_MESSAGE in message

    @staticmethod
    def _should_skip_following_actions(
        result: ExecutionResult,
    ) -> tuple[bool, str]:
        args = result.args if isinstance(result.args, dict) else None
        if not args or not bool(args.get("skip_following_actions")):
            return False, ""
        reason = str(args.get("skip_reason") or "").strip()
        return True, reason

    def _consume_hold_step_retry(self) -> ScriptStepVerifyResult | None:
        """Take a move_mouse replay failure that should pause and retry this step."""
        reason = getattr(self, "_hold_step_retry_reason", None)
        self._hold_step_retry_reason = None
        if not isinstance(reason, str) or not reason.strip():
            return None
        return ScriptStepVerifyResult(
            accomplished=False,
            branch="retry",
            target_step=None,
            clearly_unmet=True,
            reason=reason.strip(),
        )
