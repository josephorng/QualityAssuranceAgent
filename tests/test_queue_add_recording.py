from pathlib import Path

from app_main_hub import MainHub, _MODE_TAB_QUEUE


class _Status:
    def __init__(self) -> None:
        self.text = ""

    def configure(self, **kwargs: object) -> None:
        if "text" in kwargs:
            self.text = str(kwargs["text"])


class _ModeTabs:
    def __init__(self) -> None:
        self.selected = ""

    def set(self, value: str) -> None:
        self.selected = value


def _recording_dir(tmp_path: Path, name: str) -> Path:
    folder = tmp_path / name
    folder.mkdir()
    (folder / "session.json").write_text("{}", encoding="utf-8")
    return folder


def _hub_for_queue_add() -> MainHub:
    hub = MainHub.__new__(MainHub)
    hub._queue_paths = []
    hub._queue_enabled = []
    hub._queue_status_by_index = {}
    hub._queue_run_root_by_index = {}
    hub._status = _Status()
    hub._mode_tabs = _ModeTabs()
    hub._refresh_queue_list = lambda **_kwargs: None  # type: ignore[method-assign]
    hub._persist_hub_ui_state = lambda: None  # type: ignore[method-assign]
    return hub


def test_queue_add_recording_allows_the_same_folder_more_than_once(tmp_path: Path) -> None:
    rec = _recording_dir(tmp_path, "login")
    hub = _hub_for_queue_add()
    hub._ask_recording_directories = lambda **_kwargs: [rec]  # type: ignore[method-assign]

    hub._queue_add_recording()
    hub._queue_add_recording()

    assert hub._queue_paths == [rec, rec]
    assert hub._queue_enabled == [True, True]
    assert hub._status.text.startswith("已加入錄製")


def test_append_recording_to_queue_allows_the_same_folder_more_than_once(
    tmp_path: Path,
) -> None:
    rec = _recording_dir(tmp_path, "checkout")
    hub = _hub_for_queue_add()

    hub._append_recording_to_queue(rec)
    hub._append_recording_to_queue(rec)

    assert hub._queue_paths == [rec, rec]
    assert hub._queue_enabled == [True, True]
    assert hub._mode_tabs.selected == _MODE_TAB_QUEUE
    assert hub._status.text.startswith("已加入錄製")
