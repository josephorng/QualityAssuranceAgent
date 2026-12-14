from pathlib import Path
from types import SimpleNamespace

from app_main_hub import MainHub


class _FakeButton:
    def __init__(self) -> None:
        self.text = "全選"
        self.state = "normal"

    def configure(self, **kwargs: object) -> None:
        if "text" in kwargs:
            self.text = str(kwargs["text"])
        if "state" in kwargs:
            self.state = str(kwargs["state"])


def _hub_with_queue(paths: list[Path], enabled: list[bool]) -> MainHub:
    hub = MainHub.__new__(MainHub)
    hub._queue_paths = list(paths)
    hub._queue_enabled = list(enabled)
    hub._worker_thread = None
    hub._queue_select_all_btn = _FakeButton()
    hub._queue_list_frame = None
    hub._persist_hub_ui_state = lambda: None  # type: ignore[method-assign]
    hub._refresh_queue_list = (  # type: ignore[method-assign]
        lambda **_kwargs: hub._update_queue_select_all_button()
    )
    return hub


def test_queue_select_all_button_label_follows_enabled_state() -> None:
    hub = _hub_with_queue(
        [Path("a.txt"), Path("b.txt")],
        [True, True],
    )
    hub._update_queue_select_all_button()
    assert hub._queue_select_all_btn.text == "取消全選"
    assert hub._queue_select_all_btn.state == "normal"

    hub._queue_enabled = [True, False]
    hub._update_queue_select_all_button()
    assert hub._queue_select_all_btn.text == "全選"


def test_queue_toggle_select_all_selects_then_clears() -> None:
    hub = _hub_with_queue(
        [Path("a.txt"), Path("b.txt"), Path("c.txt")],
        [True, False, False],
    )
    hub._update_queue_select_all_button()
    assert hub._queue_select_all_btn.text == "全選"

    hub._queue_toggle_select_all()
    assert hub._queue_enabled == [True, True, True]
    assert hub._queue_select_all_btn.text == "取消全選"

    hub._queue_toggle_select_all()
    assert hub._queue_enabled == [False, False, False]
    assert hub._queue_select_all_btn.text == "全選"


def test_queue_select_all_button_disabled_when_empty_or_busy() -> None:
    hub = _hub_with_queue([], [])
    hub._update_queue_select_all_button()
    assert hub._queue_select_all_btn.text == "全選"
    assert hub._queue_select_all_btn.state == "disabled"

    hub._queue_paths = [Path("a.txt")]
    hub._queue_enabled = [True]
    hub._worker_thread = SimpleNamespace(is_alive=lambda: True)
    hub._update_queue_select_all_button()
    assert hub._queue_select_all_btn.state == "disabled"
    hub._queue_toggle_select_all()
    assert hub._queue_enabled == [True]
