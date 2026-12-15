from pathlib import Path
from types import SimpleNamespace

from app_main_hub import MainHub


class _Status:
    def __init__(self) -> None:
        self.text = ""

    def configure(self, **kwargs: object) -> None:
        if "text" in kwargs:
            self.text = str(kwargs["text"])


def _hub_with_queue(paths: list[Path], enabled: list[bool] | None = None) -> MainHub:
    hub = MainHub.__new__(MainHub)
    hub._queue_paths = list(paths)
    hub._queue_enabled = list(enabled) if enabled is not None else [True] * len(paths)
    hub._queue_selected = None
    hub._queue_status_by_index = {0: "ok"}
    hub._queue_run_root_by_index = {}
    hub._worker_thread = None
    hub._status = _Status()
    hub._refresh_queue_list = lambda **_kwargs: None  # type: ignore[method-assign]
    hub._persist_hub_ui_state = lambda: None  # type: ignore[method-assign]
    return hub


def test_queue_duplicate_at_inserts_the_same_recording_after_the_original(
    tmp_path: Path,
) -> None:
    rec = tmp_path / "login"
    rec.mkdir()
    other = tmp_path / "checkout"
    other.mkdir()
    hub = _hub_with_queue([rec, other], [True, False])

    hub._queue_duplicate_at(0)

    assert hub._queue_paths == [rec, rec, other]
    assert hub._queue_enabled == [True, True, False]
    assert hub._queue_selected == 1
    assert hub._queue_status_by_index == {}
    assert hub._status.text.startswith("已複製")


def test_queue_duplicate_at_ignores_invalid_index_and_busy_worker(tmp_path: Path) -> None:
    rec = tmp_path / "login"
    rec.mkdir()
    hub = _hub_with_queue([rec])

    hub._queue_duplicate_at(-1)
    hub._queue_duplicate_at(3)
    assert hub._queue_paths == [rec]

    hub._worker_thread = SimpleNamespace(is_alive=lambda: True)
    hub._queue_duplicate_at(0)
    assert hub._queue_paths == [rec]
    assert hub._status.text == ""
