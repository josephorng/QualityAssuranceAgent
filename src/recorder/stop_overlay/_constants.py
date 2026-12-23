"""Win32 flags, colors, sizes, and timings shared by the overlays."""

from __future__ import annotations





# Windows: keep recording HUD out of BitBlt/mss screenshots (Win10 2004+).
# Skip on RDP / Enhanced Session / VM guests — those view paths treat the
# affinity as "not on a monitor", so the UIA LED + EFP strip vanish.
# While affinity is off, mss grabs hide the LED and cursor ring for the
# BitBlt itself so the recording still does not contain them.
_WDA_EXCLUDEFROMCAPTURE = 0x00000011
_SW_HIDE = 0
_SW_SHOWNA = 8
_GWL_EXSTYLE = -20
_WS_EX_LAYERED = 0x00080000
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_LWA_ALPHA = 0x00000002
_SM_REMOTESESSION = 0x1000
# Keep the cursor ring above context menus / 快顯視窗 in the topmost band.
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_SHOWWINDOW = 0x0040
_SWP_NOOWNERZORDER = 0x0200
# "0" / "false" / "no" forces the strip into capture (and onto RDP/VM viewers).
_UIA_STATUS_EXCLUDE_FROM_CAPTURE_ENV = "CUA_UIA_STATUS_EXCLUDE_FROM_CAPTURE"
_VM_PRODUCT_MARKERS = (
    "virtual",
    "vmware",
    "virtualbox",
    "vbox",
    "hyper-v",
    "hyperv",
    "kvm",
    "qemu",
    "xen",
    "parallels",
    "bochs",
)

_UIA_LED_COLORS = {
    "red": "#e74c3c",
    "yellow": "#f1c40f",
    "green": "#2ecc71",
}
_UIA_LED_PULSE_COLORS = {
    "attach": "#27ae60",
    "miss": "#e67e22",
}
_UIA_LED_SIZE = 14
_UIA_STATUS_PULSE_MS = 350
# Hollow ring that tracks the cursor tip and mirrors LED / pulse colors.
_UIA_CURSOR_RING_SIZE = 24
_UIA_CURSOR_RING_STROKE = 3
_UIA_CURSOR_RING_POLL_MS = 50
# Chromakey for Tk ``-transparentcolor`` (must not match ring outline colors).
_UIA_CURSOR_RING_CHROMA = "#ff00ff"
# EFP (+ parent/scroll) strip; keep generous so the plate can grow to fit.
_UIA_EFP_LABEL_WIDTH = 256
_UIA_BG_LABEL_WIDTH = 36
_UIA_BG_LABEL_COLOR = "#f39c12"
_UIA_STATUS_MIN_WIDTH = 240
_UIA_STATUS_MIN_HEIGHT = 32

_EDGE_TRIGGER_PX = 4
_HIDE_DELAY_MS = 450
_POLL_MS = 80
_UIA_STATUS_POLL_MS = 120
_OVERLAY_MARGIN = 16
_UIA_STATUS_CURSOR_PAD_PX = 20
_UIA_STATUS_SLOTS = ("center", "left", "right")
# Inflate overlay rects so a click target is treated as overlapping before it is fully covered.
_REPLAY_OVERLAY_POINTER_PAD_PX = 20
_REPLAY_CONTROL_SLOTS = ("center", "left", "right")
_REPLAY_BADGE_SLOTS = ("left", "center")
_REPLAY_BADGE_AVOID_REACH_PX = 8
_REPLAY_BADGE_AVOID_HOLD_S = 2.0
_REPLAY_BADGE_POLL_MS = 80
_MONITORS_CACHE_TTL_S = 2.0
_STEP_SNIPPET_LIMIT = 42
_STEP_ERROR_LIMIT = 160
_ERROR_SHOW_MS = 3000

_REPLAY_FRAME_COLOR = "#e6a700"
_REPLAY_FRAME_YOLO_OCR_COLOR = "#f472b6"
_REPLAY_FRAME_THICKNESS = 4
_REPLAY_FRAME_BADGE_TEXT = "重播中"
_REPLAY_FRAME_BADGE_MARGIN = 12
_REPLAY_FRAME_BADGE_FG = "#1a1a1a"
_REPLAY_FRAME_HARDEN_MS = 50
_REPLAY_FRAME_BADGE_MIN_WIDTH = 120
_REPLAY_FRAME_BADGE_MIN_HEIGHT = 28
