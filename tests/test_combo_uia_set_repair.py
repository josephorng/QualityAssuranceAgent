"""UIA ComboBox ValuePattern verify + one-shot repair helpers and brain hooks."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from src.brain.module import (
    BrainModule,
    DeferredWindowVerify,
    _SIGNAL_POLL_MIN_SECONDS,
    _WINDOW_VERIFY_POLL_INTERVAL_SECONDS,
    _reason_is_combo_value_miss,
)
from src.common.models import ScriptStepVerifyResult
from src.recorder.verify_signals import (
    _combo_verify_field,
    capture_slow_signals,
    focused_values_match,
    last_committed_combo_value,
    note_committed_combo_from_signals,
    predicate_has_signal_assertions,
    remember_committed_combo_value,
    signal_assertions_satisfied,
    signal_verify_fields,
    strip_combo_if_combolbox,
)
from package_patch import patch_package_global


def _brain() -> BrainModule:
    brain = BrainModule.__new__(BrainModule)
    brain.manager = MagicMock()
    brain.manager.log_info = MagicMock()
    brain.manager.log_error = MagicMock()
    brain.settings = MagicMock(script_max_step_attempts=3)
    brain._script_step_index = 7
    brain._step_transcript_counter = 1
    brain._replay_press_point_window = None
    brain._deferred_window_verify = None
    brain._step_close_windows_ok = False
    brain._update_step_metadata = MagicMock()
    brain._append_step_messages = MagicMock()
    brain._hand = MagicMock()
    brain._hand.capture_after_for_last_action = AsyncMock(return_value=None)
    brain._hand.assign_after_for_last_action = AsyncMock(return_value=None)
    brain.script_lines = ["combo step"]
    brain.script_expected_outcomes = [None]
    brain.script_baseline_after_paths = [None]
    brain.script_window_verifies = [{"combo_value": "Taipei"}]
    brain.script_event_indices = []
    brain._script_event_indices = []
    brain._pending_after_capture = False
    brain._hold_step_retry_reason = None
    return brain


def _combo_miss() -> ScriptStepVerifyResult:
    return ScriptStepVerifyResult(
        accomplished=False,
        branch="retry",
        target_step=None,
        clearly_unmet=True,
        reason="window verify missed combo_value",
    )


def test_capture_slow_signals_requests_want_combo(monkeypatch) -> None:
    """Settle cache must sample combo_value so sealed click after can promote it."""
    calls: list[dict] = []

    def _fake_read_uia_fields(**kwargs: object) -> dict:
        calls.append(dict(kwargs))
        return {"combo_value": "Taipei", "focused": {"name": "", "value": "Taipei"}}

    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_uia_fields",
        _fake_read_uia_fields,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._read_clipboard",
        lambda: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._point_identity",
        lambda _xy: {
            "class_name": "Form",
            "title": "App",
            "process_name": "app.exe",
        },
    )

    remember_committed_combo_value(None)
    sample = capture_slow_signals(cursor_xy=(10, 20))
    assert sample.get("combo_value") == "Taipei"
    assert last_committed_combo_value() == "Taipei"
    assert calls and calls[0].get("want_combo") is True
    assert calls[0].get("want_focused") is True
    assert calls[0].get("cursor_xy") == (10, 20)

    calls.clear()
    capture_slow_signals(cursor_xy=None)
    assert calls and calls[0].get("want_combo") is False


def test_capture_slow_signals_strips_combo_under_combolbox(monkeypatch) -> None:
    """Open ComboLBox settle must not keep hover combo_value."""
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals.read_uia_fields",
        lambda **_kwargs: {"combo_value": "HoveredRow", "combo_name": "x"},
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._read_clipboard",
        lambda: None,
    )
    patch_package_global(
        monkeypatch,
        "src.recorder.verify_signals._point_identity",
        lambda _xy: {
            "class_name": "ComboLBox",
            "title": "",
            "process_name": "app.exe",
        },
    )
    remember_committed_combo_value("CommittedOld")
    sample = capture_slow_signals(cursor_xy=(1, 2))
    assert "combo_value" not in sample
    assert "combo_name" not in sample
    assert last_committed_combo_value() == "CommittedOld"


def test_strip_combo_if_combolbox() -> None:
    kept = {
        "combo_value": "A",
        "point_window": {"class_name": "Form"},
    }
    assert strip_combo_if_combolbox(kept) is kept
    stripped = strip_combo_if_combolbox(
        {
            "combo_value": "Hover",
            "combo_name": "n",
            "point_window": {"class_name": "ComboLBox"},
            "foreground": {"title": "x"},
        }
    )
    assert stripped is not None
    assert "combo_value" not in stripped
    assert "combo_name" not in stripped
    assert stripped["foreground"]["title"] == "x"


def test_reason_is_combo_value_miss_gating() -> None:
    assert _reason_is_combo_value_miss("window verify missed combo_value") is True
    assert _reason_is_combo_value_miss("window verify missed combo_value: x") is True
    assert _reason_is_combo_value_miss("window verify missed scroll") is False
    assert _reason_is_combo_value_miss("window verify missed foreground") is False
    assert _reason_is_combo_value_miss(None) is False
    assert _reason_is_combo_value_miss("") is False


def test_combo_verify_field_only_combolbox_list_picks() -> None:
    remember_committed_combo_value(None)
    before = {
        "point_window": {"class_name": "ComboLBox", "title": "", "process_name": "app"},
        "combo_value": "Old",
    }
    after = {"combo_value": "Taipei"}
    assert _combo_verify_field(before, after) == "Taipei"
    # Chrome / sealed delta without ComboLBox before must not promote (event 003).
    assert _combo_verify_field({"combo_value": "Old"}, {"combo_value": "New"}) is None
    assert _combo_verify_field(
        {
            "point_window": {"class_name": "Form"},
            "combo_value": "Old",
        },
        {"combo_value": "New"},
    ) is None
    assert _combo_verify_field(
        {
            "point_window": {"class_name": "ComboLBox"},
            "combo_value": "Same",
        },
        {"combo_value": "Same"},
    ) is None
    # Missing before combo_value: use committed cache.
    remember_committed_combo_value("CommittedOld")
    assert (
        _combo_verify_field(
            {"point_window": {"class_name": "ComboLBox"}},
            {"combo_value": "Taipei"},
        )
        == "Taipei"
    )
    assert (
        _combo_verify_field(
            {"point_window": {"class_name": "ComboLBox"}},
            {"combo_value": "CommittedOld"},
        )
        is None
    )
    note_committed_combo_from_signals(
        {
            "combo_value": "ClosedHost",
            "point_window": {"class_name": "Form"},
        }
    )
    assert last_committed_combo_value() == "ClosedHost"


def test_signal_verify_fields_promotes_combo_value_for_clicks() -> None:
    before = {
        "point_window": {"class_name": "ComboLBox", "title": "", "process_name": "app"},
        "combo_value": "Old",
    }
    after = {
        "point_window": {"class_name": "Form", "title": "App", "process_name": "app"},
        "combo_value": "Taipei",
    }
    fields = signal_verify_fields(before, after, kind="click")
    assert fields.get("combo_value") == "Taipei"
    assert predicate_has_signal_assertions(fields)

    no_combo = signal_verify_fields(
        {"combo_value": "A"},
        {"combo_value": "B"},
        kind="scroll",
    )
    assert "combo_value" not in no_combo


def test_signal_assertions_satisfied_combo_value() -> None:
    recorded = {"combo_value": "Taipei"}
    ok, reason = signal_assertions_satisfied(
        recorded, {"combo_value": "Taipei"}
    )
    assert ok is True
    assert reason == ""

    ok, reason = signal_assertions_satisfied(
        recorded, {"combo_value": "Taipei City"}
    )
    assert ok is True  # focused_values_match prefix
    assert focused_values_match("Taipei", "Taipei City")

    ok, reason = signal_assertions_satisfied(recorded, {"combo_value": "Other"})
    assert ok is False
    assert reason == "window verify missed combo_value"

    ok, reason = signal_assertions_satisfied(recorded, {})
    assert ok is False
    assert reason == "window verify missed combo_value"


@pytest.mark.asyncio
async def test_poll_window_verify_combo_set_once_then_advances(
    monkeypatch,
) -> None:
    brain = _brain()
    observations = [
        (_combo_miss(), []),
        (None, []),
    ]

    async def _observe(*_args: object, **_kwargs: object):
        assert observations
        return observations.pop(0)

    brain._window_verify_observation = _observe  # type: ignore[method-assign]
    set_mock = AsyncMock(return_value=True)
    brain._retry_set_recorded_combo = set_mock  # type: ignore[method-assign]
    sleep_mock = AsyncMock()
    monkeypatch.setattr("src.brain.module.asyncio.sleep", sleep_mock)

    result = await brain._poll_window_verify(
        [],
        {"combo_value": "Taipei"},
        settle_after=float(_SIGNAL_POLL_MIN_SECONDS),
        script_step_index=7,
    )

    assert result is None
    assert set_mock.await_count == 1
    set_mock.assert_awaited_once_with({"combo_value": "Taipei"})
    assert sleep_mock.await_count == 1
    assert sleep_mock.await_args_list[0].args[0] == pytest.approx(
        _WINDOW_VERIFY_POLL_INTERVAL_SECONDS
    )


@pytest.mark.asyncio
async def test_poll_window_verify_combo_set_at_most_once(
    monkeypatch,
) -> None:
    brain = _brain()
    miss = _combo_miss()

    async def _observe(*_args: object, **_kwargs: object):
        return miss, []

    brain._window_verify_observation = _observe  # type: ignore[method-assign]
    set_mock = AsyncMock(return_value=False)
    brain._retry_set_recorded_combo = set_mock  # type: ignore[method-assign]
    sleep_mock = AsyncMock()
    monkeypatch.setattr("src.brain.module.asyncio.sleep", sleep_mock)

    result = await brain._poll_window_verify(
        [],
        {"combo_value": "Taipei"},
        settle_after=float(_SIGNAL_POLL_MIN_SECONDS),
        script_step_index=7,
    )

    assert result is not None
    assert result.reason == "window verify missed combo_value"
    assert set_mock.await_count == 1


@pytest.mark.asyncio
async def test_poll_window_verify_skips_combo_set_for_non_combo_miss(
    monkeypatch,
) -> None:
    brain = _brain()
    miss = ScriptStepVerifyResult(
        accomplished=False,
        branch="retry",
        target_step=None,
        clearly_unmet=True,
        reason="window verify missed foreground",
    )

    async def _observe(*_args: object, **_kwargs: object):
        return miss, []

    brain._window_verify_observation = _observe  # type: ignore[method-assign]
    set_mock = AsyncMock(return_value=True)
    brain._retry_set_recorded_combo = set_mock  # type: ignore[method-assign]
    sleep_mock = AsyncMock()
    monkeypatch.setattr("src.brain.module.asyncio.sleep", sleep_mock)

    result = await brain._poll_window_verify(
        [],
        {"foreground": {"title": "x", "class_name": "y", "process_name": "z"}},
        settle_after=float(_SIGNAL_POLL_MIN_SECONDS),
        script_step_index=0,
    )

    assert result is not None
    assert "foreground" in result.reason
    assert set_mock.await_count == 0


@pytest.mark.asyncio
async def test_deferred_combo_set_advances_without_full_retry() -> None:
    brain = _brain()
    recorded = {"combo_value": "Taipei"}
    brain._deferred_window_verify = DeferredWindowVerify(
        script_step_index=0,
        windows_before=[],
        recorded=recorded,
        replay_press_point_window=None,
        step_close_windows_ok=False,
    )
    observations = [
        (_combo_miss(), []),
        (None, []),
    ]

    async def _observe(*_args: object, **_kwargs: object):
        assert observations
        return observations.pop(0)

    brain._window_verify_observation = _observe  # type: ignore[method-assign]
    set_mock = AsyncMock(return_value=True)
    brain._retry_set_recorded_combo = set_mock  # type: ignore[method-assign]
    brain._apply_verify_branch = MagicMock(return_value=False)  # type: ignore[method-assign]
    brain._auto_advance_verify_result = MagicMock(  # type: ignore[method-assign]
        return_value=ScriptStepVerifyResult(
            accomplished=True,
            branch="advance",
            target_step=None,
            clearly_unmet=False,
            reason="Actor completed the step with all tools ok; window verify passed.",
        )
    )
    brain._current_goal = MagicMock(return_value="combo")  # type: ignore[method-assign]
    brain._current_expected_outcome = MagicMock(return_value=None)  # type: ignore[method-assign]
    brain._current_baseline_after_path = MagicMock(return_value=None)  # type: ignore[method-assign]
    brain._script_step_attempt_number = MagicMock(return_value=1)  # type: ignore[method-assign]
    brain._clear_deferred_window_verify = MagicMock()  # type: ignore[method-assign]

    result = await brain._try_deferred_window_verify_after_countdown(
        transcript_counter=1,
        script_step_index=0,
        started_iso="2026-01-01T00:00:00+00:00",
        started_at=0.0,
    )

    assert result is not None
    assert result.step_finished is True
    assert set_mock.await_count == 1
    set_mock.assert_awaited_once_with(recorded)
    brain._apply_verify_branch.assert_called_once()


@pytest.mark.asyncio
async def test_retry_set_recorded_combo_prefers_set_value(monkeypatch) -> None:
    brain = _brain()
    calls: list[dict] = []

    def _fake_set(**kwargs: object) -> bool:
        calls.append(dict(kwargs))
        return True

    monkeypatch.setattr("src.brain.module.set_combo_value", _fake_set)

    ok = await brain._retry_set_recorded_combo(
        {"combo_value": "Taipei", "combo_list_item_name": "Taipei"}
    )

    assert ok is True
    assert calls == [
        {
            "cursor_xy": None,
            "value": "Taipei",
            "list_item_name": "Taipei",
        }
    ]


@pytest.mark.asyncio
async def test_retry_set_recorded_combo_commits_open_popup_with_enter(monkeypatch) -> None:
    brain = _brain()
    calls: list[dict] = []
    pressed: list[str] = []

    def _fake_set(**kwargs: object) -> bool:
        calls.append(dict(kwargs))
        return True

    monkeypatch.setattr("src.brain.module.set_combo_value", _fake_set)
    monkeypatch.setattr("src.brain.module.combo_popup_open_at", lambda _pin: True)
    monkeypatch.setattr("pyautogui.press", lambda key: pressed.append(key))

    ok = await brain._retry_set_recorded_combo({"combo_value": "Taipei"})

    assert ok is True
    assert [c.get("select_only", False) for c in calls] == [False, True]
    assert calls[1]["list_item_name"] == "Taipei"
    assert pressed == ["enter"]
