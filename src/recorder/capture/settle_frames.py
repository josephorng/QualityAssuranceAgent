"""Raw before shots and published/latched settle frames."""

from __future__ import annotations

from pathlib import Path

from src.recorder.frame_similarity import last_settle_frame_path
from src.recorder.capture.records import (
    _RawBeforeShot,
)
from src.recorder.capture.screenshots import (
    _monitor_at_point,
    _capture_screenshot_at_point,
)


class SettleFramesMixin:
    """Raw before shots and published/latched settle frames."""


    def _alloc_before_shot_frame_id(self) -> int:
        with self._lock:
            self._before_shot_frame_id += 1
            return int(self._before_shot_frame_id)

    def _install_raw_before_shot(self, frame: _RawBeforeShot) -> bool:
        """Install a grab-only raw frame for ``frame.monitor_index``."""
        mon_key = int(frame.monitor_index)
        with self._lock:
            self._last_settle_frames[mon_key] = frame
            self._last_settle_frame = frame
        return True

    def _publish_last_settle_frame(
        self,
        source: Path,
        mon_index: int,
        mon_offset: tuple[int, int],
        *,
        event_index: int | None = None,
    ) -> bool:
        """Copy a finalize/stop JPEG to the durable debug path.

        Does not update per-monitor click pins (those are raw frames from the
        before-shot loop). ``mon_index`` / ``mon_offset`` / ``event_index`` are
        accepted for call-site compatibility.
        """
        _ = mon_index, mon_offset, event_index
        with self._lock:
            run_dir = self._run_dir
        if run_dir is None or not source.is_file():
            return False
        durable = last_settle_frame_path(run_dir)
        durable.parent.mkdir(parents=True, exist_ok=True)
        try:
            import shutil

            if source.resolve() != durable.resolve():
                shutil.copy2(source, durable)
        except OSError:
            return False
        return True

    def _latest_settle_frame_for_monitor(
        self,
        monitor_index: int,
    ) -> _RawBeforeShot | None:
        """Return the newest published before-shot for ``monitor_index``."""
        mon_key = int(monitor_index)
        with self._lock:
            published = self._last_settle_frames.get(mon_key)
            if published is not None:
                return published
            last = self._last_settle_frame
            if last is not None and int(last.monitor_index) == mon_key:
                return last
        return None

    def _latch_settle_frame(
        self,
        x: int,
        y: int,
    ) -> tuple[_RawBeforeShot | None, str]:
        """Pin the newest finished before-shot for the click's monitor.

        Hook-safe: no capture, no encode, no log I/O. The note string is logged
        later on the worker when the frame is adopted (or when adopt falls back).
        """
        click_mon = self._monitor_index_for_point(x, y)
        if click_mon is None:
            return None, f"miss xy=({int(x)},{int(y)}) reason=no_click_monitor"
        with self._lock:
            published = self._last_settle_frames.get(int(click_mon))
            if published is None:
                last = self._last_settle_frame
                if last is not None and int(last.monitor_index) == int(click_mon):
                    published = last
            if published is None:
                published_mons = sorted(int(k) for k in self._last_settle_frames.keys())
                last = self._last_settle_frame
                last_mon = int(last.monitor_index) if last is not None else None
                return (
                    None,
                    f"miss xy=({int(x)},{int(y)}) reason=no_frame_for_mon "
                    f"click_mon={int(click_mon)} published_mons={published_mons} "
                    f"last_mon={last_mon}",
                )
            frame_id = int(published.frame_id)
            self._settle_pins[frame_id] = self._settle_pins.get(frame_id, 0) + 1
            return (
                published,
                f"ok xy=({int(x)},{int(y)}) frame_id={frame_id} "
                f"mon={int(published.monitor_index)} "
                f"offset={tuple(published.monitor_offset)} "
                f"size={tuple(published.size)}",
            )

    def _log_before_shot(self, run_dir: Path | None, text: str) -> None:
        """Append a before-shot debug line; never raise (worker / tests)."""
        if run_dir is None:
            return
        log_fn = getattr(self, "_log", None)
        if not callable(log_fn):
            return
        try:
            log_fn(run_dir, f"before-shot {text}")
        except Exception:
            pass

    def _log_before_shot_finalize(
        self,
        run_dir: Path | None,
        *,
        event_index: int | None,
        press_seq: int | None,
        pending_shot: tuple[str, int, tuple[int, int]] | None,
        side: str,
    ) -> None:
        """Log whether emit reused the press pending JPEG or live-captures."""
        if pending_shot is None:
            self._log_before_shot(
                run_dir,
                f"finalize side={side} event={event_index} press_seq={press_seq} "
                f"pending=missing path=live_capture",
            )
            return
        src = Path(pending_shot[0])
        if src.is_file():
            self._log_before_shot(
                run_dir,
                f"finalize side={side} event={event_index} press_seq={press_seq} "
                f"pending=ok mon={pending_shot[1]} src={src.name}",
            )
            return
        self._log_before_shot(
            run_dir,
            f"finalize side={side} event={event_index} press_seq={press_seq} "
            f"pending=missing_file src={src.name} path=live_capture",
        )

    def _unpin_settle_frame(
        self,
        info: _RawBeforeShot | None,
    ) -> None:
        if info is None:
            return
        frame_id = int(info.frame_id)
        with self._lock:
            count = self._settle_pins.get(frame_id, 0) - 1
            if count > 0:
                self._settle_pins[frame_id] = count
                return
            self._settle_pins.pop(frame_id, None)

    def _encode_raw_before_shot(
        self,
        frame: _RawBeforeShot,
        dest: Path,
        *,
        write_durable: bool = True,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        """JPEG-encode a raw before-shot to ``dest`` (worker / adopt path)."""
        try:
            from PIL import Image

            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if dest.is_file():
                    dest.unlink()
            except OSError:
                pass
            img = Image.frombytes("RGB", frame.size, frame.rgb)
            img.save(dest, format="JPEG")
            if write_durable:
                with self._lock:
                    run_dir = self._run_dir
                if run_dir is not None:
                    durable = last_settle_frame_path(run_dir)
                    try:
                        import shutil

                        if dest.resolve() != durable.resolve():
                            shutil.copy2(dest, durable)
                    except OSError:
                        pass
            return (
                (
                    str(dest),
                    int(frame.monitor_index),
                    (int(frame.monitor_offset[0]), int(frame.monitor_offset[1])),
                ),
                "encode_ok",
            )
        except Exception as exc:
            return None, f"encode_fail {type(exc).__name__}: {exc}"

    def _take_latched_settle_frame(
        self,
        latched: _RawBeforeShot | None,
        x: int,
        y: int,
        dest: Path,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        """Encode the raw frame pinned at the hook when it matches the click monitor."""
        if latched is None:
            return None, "adopt_skip reason=no_latched_frame"
        try:
            click_mon = self._monitor_index_for_point(x, y)
            if click_mon is None:
                return None, (
                    f"adopt_skip reason=no_click_monitor_at_adopt "
                    f"latched_mon={int(latched.monitor_index)} "
                    f"xy=({int(x)},{int(y)})"
                )
            if int(latched.monitor_index) != int(click_mon):
                return None, (
                    f"adopt_skip reason=monitor_mismatch "
                    f"latched_mon={int(latched.monitor_index)} "
                    f"click_mon={int(click_mon)} xy=({int(x)},{int(y)})"
                )
            encoded, encode_note = self._encode_raw_before_shot(latched, dest)
            if encoded is None:
                return None, (
                    f"adopt_skip reason=encode_fail "
                    f"frame_id={int(latched.frame_id)} mon={int(latched.monitor_index)} "
                    f"{encode_note}"
                )
            return encoded, (
                f"adopt_ok frame_id={int(latched.frame_id)} "
                f"mon={int(latched.monitor_index)} dest={dest.name}"
            )
        except Exception as exc:
            return None, f"adopt_skip reason=exception {type(exc).__name__}: {exc}"
        finally:
            self._unpin_settle_frame(latched)

    def _copy_published_settle_frame(
        self,
        published: _RawBeforeShot,
        dest: Path,
    ) -> tuple[tuple[str, int, tuple[int, int]] | None, str]:
        encoded, encode_note = self._encode_raw_before_shot(published, dest)
        if encoded is None:
            return None, (
                f"published_encode_fail frame_id={int(published.frame_id)} "
                f"mon={int(published.monitor_index)} {encode_note}"
            )
        return encoded, (
            f"published_ok frame_id={int(published.frame_id)} "
            f"mon={int(published.monitor_index)} dest={dest.name}"
        )

    def _pending_screenshot_from_settle_or_capture(
        self,
        run_dir: Path,
        x: int,
        y: int,
        dest: Path,
        settle_frame: _RawBeforeShot | None = None,
        *,
        settle_latch_note: str | None = None,
        press_seq: int | None = None,
    ) -> tuple[str, int, tuple[int, int]]:
        """Adopt the before-shot frame pinned at the hook (JPEG on the worker).

        That frame is the newest before-shot loop sample for this click's
        monitor finished before mouse-down. If the pin is missing or the wrong
        monitor, reuse the latest published frame for the click monitor.
        Otherwise grab live.
        """
        prefix = f"press_seq={press_seq} " if press_seq is not None else ""
        if settle_latch_note:
            self._log_before_shot(run_dir, f"{prefix}latch {settle_latch_note}")
        taken, adopt_note = self._take_latched_settle_frame(settle_frame, x, y, dest)
        if taken is not None:
            self._log_before_shot(run_dir, f"{prefix}path=latched {adopt_note}")
            return taken
        self._log_before_shot(run_dir, f"{prefix}{adopt_note}")
        click_mon = self._monitor_index_for_point(x, y)
        if click_mon is None:
            try:
                click_mon, _, _, _, _ = _monitor_at_point(x, y)
            except Exception:
                click_mon = None
        if click_mon is not None:
            last = self._latest_settle_frame_for_monitor(int(click_mon))
            if last is not None:
                copied, published_note = self._copy_published_settle_frame(last, dest)
                if copied is not None:
                    self._log_before_shot(
                        run_dir,
                        f"{prefix}path=published_fallback "
                        f"click_mon={int(click_mon)} {published_note}",
                    )
                    return copied
                self._log_before_shot(
                    run_dir,
                    f"{prefix}published_fallback_failed "
                    f"click_mon={int(click_mon)} {published_note}",
                )
        self._log_before_shot(
            run_dir,
            f"{prefix}path=live_fallback xy=({int(x)},{int(y)}) "
            f"click_mon={click_mon} dest={dest.name}",
        )
        return _capture_screenshot_at_point(x, y, dest)
