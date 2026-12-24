"""Window snapshot dataclasses and title/identity keys."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any
from src.recorder.window_snapshot._constants import (
    CaptionBounds,
    RectXywh,
)


@dataclass(frozen=True)
class WindowInfo:
    hwnd: int
    title: str
    pid: int | None
    left: int
    top: int
    width: int
    height: int
    is_minimized: bool
    is_maximized: bool
    # Screen-space caption min/max/close strip when known (DWM); else hit-test falls back.
    caption_button_bounds: CaptionBounds | None = None
    class_name: str = ""
    # Executable file name. A full snapshot fills this from one process list,
    # not an OpenProcess call per hwnd.
    process_name: str | None = None

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def contains_point(self, x: int, y: int) -> bool:
        if self.width <= 0 or self.height <= 0:
            return False
        return self.left <= x < self.left + self.width and self.top <= y < self.top + self.height

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if data.get("caption_button_bounds") is None:
            data.pop("caption_button_bounds", None)
        return data

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> WindowInfo:
        bounds_raw = raw.get("caption_button_bounds")
        bounds: CaptionBounds | None = None
        if isinstance(bounds_raw, (list, tuple)) and len(bounds_raw) == 4:
            bounds = (
                int(bounds_raw[0]),
                int(bounds_raw[1]),
                int(bounds_raw[2]),
                int(bounds_raw[3]),
            )
        return cls(
            hwnd=int(raw["hwnd"]),
            title=str(raw.get("title", "")),
            pid=int(raw["pid"]) if raw.get("pid") is not None else None,
            left=int(raw.get("left", 0)),
            top=int(raw.get("top", 0)),
            width=int(raw.get("width", 0)),
            height=int(raw.get("height", 0)),
            is_minimized=bool(raw.get("is_minimized", False)),
            is_maximized=bool(raw.get("is_maximized", False)),
            caption_button_bounds=bounds,
            class_name=str(raw.get("class_name", "") or ""),
            process_name=(
                str(raw["process_name"]) if raw.get("process_name") else None
            ),
        )


@dataclass(frozen=True)
class ClickWindowInfo:
    """Press-time window under the cursor (screen coords) for ROI gating / replay."""

    hwnd: int
    title: str
    process_name: str | None
    left: int
    top: int
    width: int
    height: int
    is_maximized: bool
    is_taskbar: bool = False
    is_flyout: bool = False
    class_name: str = ""

    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def screen_rect(self) -> RectXywh:
        return (int(self.left), int(self.top), int(self.width), int(self.height))

    def to_dict(self) -> dict[str, Any]:
        return {
            "hwnd": int(self.hwnd),
            "title": self.title,
            "process_name": self.process_name,
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
            "is_maximized": bool(self.is_maximized),
            "is_taskbar": bool(self.is_taskbar),
            "is_flyout": bool(self.is_flyout),
            "class_name": self.class_name,
        }

    def to_local_payload(
        self,
        monitor_offset: tuple[int, int] = (0, 0),
    ) -> dict[str, Any]:
        """Serialize with image-local ``rect`` xywh for the given monitor origin."""
        ox, oy = int(monitor_offset[0]), int(monitor_offset[1])
        return {
            "hwnd": int(self.hwnd),
            "title": self.title,
            "process_name": self.process_name,
            "rect": [
                int(self.left) - ox,
                int(self.top) - oy,
                int(self.width),
                int(self.height),
            ],
            "is_maximized": bool(self.is_maximized),
            "is_taskbar": bool(self.is_taskbar),
            "is_flyout": bool(self.is_flyout),
            "class_name": self.class_name,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ClickWindowInfo | None:
        if not isinstance(raw, dict):
            return None
        rect = raw.get("rect")
        if isinstance(rect, (list, tuple)) and len(rect) == 4:
            left, top, width, height = (int(v) for v in rect)
        else:
            try:
                left = int(raw.get("left", 0))
                top = int(raw.get("top", 0))
                width = int(raw.get("width", 0))
                height = int(raw.get("height", 0))
            except (TypeError, ValueError):
                return None
        hwnd_raw = raw.get("hwnd")
        try:
            hwnd = int(hwnd_raw) if hwnd_raw is not None else 0
        except (TypeError, ValueError):
            hwnd = 0
        process_name = raw.get("process_name")
        return cls(
            hwnd=hwnd,
            title=str(raw.get("title", "") or ""),
            process_name=str(process_name) if process_name else None,
            left=left,
            top=top,
            width=width,
            height=height,
            is_maximized=bool(raw.get("is_maximized", False)),
            is_taskbar=bool(raw.get("is_taskbar", False)),
            is_flyout=bool(raw.get("is_flyout", False)),
            class_name=str(raw.get("class_name", "") or ""),
        )


@dataclass(frozen=True)
class WindowStateChange:
    action: str
    title: str
    confidence: str
    # Only set for close: True when click hit the title-bar caption button strip.
    from_title_bar_close: bool | None = None
    process_name: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "action": self.action,
            "title": self.title,
            "confidence": self.confidence,
        }
        if self.from_title_bar_close is not None:
            data["from_title_bar_close"] = self.from_title_bar_close
        if self.process_name:
            data["process_name"] = self.process_name
        return data


def _state_change(
    action: str,
    win: WindowInfo,
    *,
    confidence: str,
    title: str | None = None,
    from_title_bar_close: bool | None = None,
) -> WindowStateChange:
    resolved_title = title if title is not None else (win.title or f"hwnd:{win.hwnd}")
    process = (win.process_name or "").strip() or None
    return WindowStateChange(
        action=action,
        title=resolved_title,
        confidence=confidence,
        from_title_bar_close=from_title_bar_close,
        process_name=process,
    )


@dataclass(frozen=True)
class WindowDiffResult:
    change: WindowStateChange | None
    debug: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "change": self.change.to_dict() if self.change is not None else None,
            "debug": self.debug,
        }


def _normalize_title(title: str) -> str:
    return " ".join(title.strip().lower().split())


# WPF registers ``HwndWrapper[App.exe;;<guid>]`` with a fresh GUID per launch.
_CLASS_NAME_GUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)


def _normalize_class_name(class_name: str) -> str:
    return _CLASS_NAME_GUID_RE.sub("", class_name.strip())


def _window_identity_key(win: WindowInfo) -> tuple[int | None, str]:
    return (win.pid, _normalize_title(win.title))
