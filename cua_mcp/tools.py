from __future__ import annotations

import webbrowser
from typing import Any

from mcp.server.fastmcp import FastMCP

from src.common.runtime_context import is_runtime_command_mode, is_smart_mode
from cua_mcp.tool_module import (
    _click,
    _check_object_exists,
    _cursor_position,
    _double_click,
    _drag,
    _hold_key,
    _hold_mouse,
    _hotkey,
    _key,
    _left_mouse_down,
    _left_mouse_up,
    _list_storage_files,
    _middle_click,
    _move_mouse,
    _move_mouse_visual,
    _type_text,
    _press_key,
    _read_storage_text,
    _right_click,
    _scroll,
    _set_combo_box_value,
    _set_date_input_value,
    _store_image,
    _store_clipboard_text,
    _store_text,
    _triple_click,
    _wait,
    _zoom,
    _maximize_windows,
    _close_windows,
    _minimize_windows,
)

mcp_server = FastMCP("ComputerUseAgent")


def _with_instruction(result: dict[str, Any], instruction: str) -> dict[str, Any]:
    """Attach ``instruction`` without dropping the tool payload.

    ``dict.update`` returns ``None``. Returning that from a tool discards fields
    such as press-time ``point_window`` that replay verification needs.
    """
    merged = dict(result)
    merged["instruction"] = instruction
    return merged


@mcp_server.tool()
def click(
    button: str = "left",
    modifiers: list[str] | None = None,
    clicks: int = 1,
    instruction: str = "",
):
    '''
    Click at the current cursor (點擊 / 點選). Use after move_mouse.
    Default is a single click. For 連按N下 when N is not 2 or 3, pass clicks=N
    (e.g. 連按4下 → clicks=4). Prefer double_click for 連按2下 and triple_click
    for 連按3下.
    For Ctrl+click or Shift+click, pass modifiers=["ctrl"] or modifiers=["shift"].
    '''
    return _with_instruction(
        _click(button=button, modifiers=modifiers, clicks=clicks),
        instruction,
    )


@mcp_server.tool()
def type_text(
    text: str,
    instruction: str = "",
):
    '''
    Type or paste text into the focused input.
    '''
    return _with_instruction(_type_text(text=text), instruction)


@mcp_server.tool()
def press_key(
    key: str,
    instruction: str = "",
):
    '''
    Press a single keyboard key.
    '''
    return _with_instruction(_press_key(key=key), instruction)


@mcp_server.tool()
def hotkey(
    keys: list[str] | str,
    instruction: str = "",
):
    '''
    Press a keyboard shortcut combination.

    keys: key names as a list (e.g. ["win", "e"]) or string such as "win+e",
    "win,e", or "[win,e]".
    '''
    return _with_instruction(_hotkey(keys=keys), instruction)


@mcp_server.tool()
def set_combo_box_value(
    combo_name: str,
    value: str,
    x: int,
    y: int,
    shown: str = "",
    instruction: str = "",
):
    '''
    Set a dropdown (combobox) to a value directly (將「X」下拉選單設為「Y」).
    combo_name is the combobox UIA Name; (x, y) is a screen point on the combobox;
    shown is the text the combobox displayed before the pick (identifies unnamed web selects).
    '''
    return _with_instruction(
        _set_combo_box_value(combo_name=combo_name, value=value, x=x, y=y, shown=shown),
        instruction,
    )


@mcp_server.tool()
def set_date_input_value(
    input_name: str,
    value: str,
    x: int,
    y: int,
    instruction: str = "",
):
    '''
    Set a date/time input to a value directly (將「X」日期欄位設為「Y」).
    input_name is the input's UIA Name; (x, y) is a screen point on the input;
    value uses the HTML input format (2027-01-07, 2027-01-07T15:58, 15:58, 2027-01, 2027-W01).
    '''
    return _with_instruction(
        _set_date_input_value(input_name=input_name, value=value, x=x, y=y),
        instruction,
    )


@mcp_server.tool()
def wait(
    seconds: float,
    instruction: str = "",
):
    '''
    Pause execution for a number of seconds.
    '''
    return _with_instruction(_wait(seconds=seconds), instruction)


@mcp_server.tool()
def store_text(
    text: str,
    instruction: str = "",
    title: str = "",
    tags: list[str] | None = None,
):
    '''
    Save text to run storage.
    '''
    return _with_instruction(
        _store_text(text=text, title=title, tags=tags),
        instruction,
    )


@mcp_server.tool()
def store_clipboard_text(
    instruction: str = "",
    title: str = "",
    tags: list[str] | None = None,
    file_name: str = "",
):
    '''
    Save current clipboard text to run storage.
    '''
    return _with_instruction(
        _store_clipboard_text(title=title, tags=tags, file_name=file_name),
        instruction,
    )


@mcp_server.tool()
def store_image(
    image_path: str,
    instruction: str = "",
    summary: str = "",
    alias: str = "",
    tags: list[str] | None = None,
):
    '''
    Save an image reference to run storage.
    '''
    return _with_instruction(
        _store_image(
            image_path=image_path,
            summary=summary,
            alias=alias,
            tags=tags,
        ),
        instruction,
    )


# --- CUA action vocabulary (see ToolCommand / agent schema) ---


@mcp_server.tool()
def key(
    key: str,
    instruction: str = "",
):
    '''
    Press and release one key.
    '''
    return _with_instruction(_key(key=key), instruction)


@mcp_server.tool()
async def move_mouse(
    instruction: str,
    nearby_objects: list[str] | None = None,
    click_window: dict | None = None,
    landmark_geometry: dict | None = None,
    anchor_text: str | None = None,
    control_type: str | None = None,
    vision_mode: str | None = None,
    name: str | None = None,
    value: str | None = None,
    hub_source: str | None = None,
    parents: list | None = None,
    efp_control_type: str | None = None,
    efp_toggle_state: str | None = None,
):
    '''
    Take a screenshot, detect UI targets (text, element, input, scrollbar), and move
    the mouse cursor to the best match for the instruction.

    instruction: primary target phrase (e.g. 「資料夾」圖示), including any relative
    pixel offsets in Traditional Chinese when needed (e.g. 「資料夾」圖示左方5個像素、下方55個像素的位置),
    or a scrollbar track percent (e.g. 滾動條的60%處). Adjacent content belongs in
    nearby_objects (e.g. ["在「資產總覽」文字的右邊"]), not in the instruction anchor.
    nearby_objects: optional list of nearby landmark labels used to disambiguate the
    target. When the goal gives a side (左邊/右邊/上面/下面/左上方/右上方/左下方/右下方/裡面),
    keep it as a directed phrase (e.g. ["在「joseph」文字的下面", "在「確定」文字的上面",
    "在輸入欄的裡面"]);
    do not strip the side down to an undirected label like ["「joseph」文字"].
    Undirected labels are fine only when the goal has no side
    (e.g. ["「Edge」圖示", "「Copilot」圖示"]). Prefer this over embedding
    （附近有…） comments inside instruction.
    click_window: optional press-time window payload from recording (local rect) used
    to gate OCR/enhance to that window during replay. When it is set and no live
    window matches, the move fails instead of searching other windows.
    landmark_geometry: optional recorded scale-normalized constellation (landmark↔landmark
    and landmark→target vectors) used during cache replay when the anchor is missing.
    anchor_text: optional recorded accessible name (e.g. "[檔案] 索引標籤"). When set,
    matching uses this string directly instead of re-deriving a name from instruction.
    control_type: optional recorded control token (button, list_item, icon, …) used with
    anchor_text for typed UIA/YOLO matching.
    vision_mode: optional "uia" or "yolo_ocr"; overrides a （UIA）/（YOLO+OCR） prefix.
    name: optional recorded ElementFromPoint UIA Name (identity for EFP path).
    value: optional recorded ElementFromPoint UIA Value (identity for EFP path).
    hub_source: optional sole UIA hub provenance — only ``uia_efp`` when set.
    parents: optional ControlView ancestor chain of the EFP leaf (immediate parent
    first → root), each ``{control_type?, name?, automation_id?}``.
    '''
    duration: float = 0.0
    result = await _move_mouse(
        instruction=instruction,
        nearby_objects=nearby_objects,
        duration=duration,
        click_window=click_window,
        landmark_geometry=landmark_geometry,
        anchor_text=anchor_text,
        control_type=control_type,
        vision_mode=vision_mode,
        name=name,
        value=value,
        hub_source=hub_source,
        parents=parents,
        efp_control_type=efp_control_type,
        efp_toggle_state=efp_toggle_state,
    )
    result["instruction"] = instruction
    return result


@mcp_server.tool()
async def move_mouse_visual(
    instruction: str,
):
    """
    Visual fallback for ambiguous targets. Capture fresh screenshot(s), run YOLO/OCR,
    show the full indexed candidate list and screenshot(s) to the multimodal LLM once,
    then move to the center of the candidate selected by that LLM.

    Use when normal move_mouse repeatedly fails to match a visible target. Skips
    target parsing, similarity filtering, and nearby-object filtering. When the
    chosen target has label-similar peers, runs similar_function_describe to
    re-rank among those peers before moving.
    """
    duration: float = 0.0
    return await _move_mouse_visual(
        instruction=instruction,
        duration=duration,
    )


@mcp_server.tool()
async def check_object_exists(
    instruction: str,
    nearby_objects: list[str] | None = None,
):
    '''
    Check whether the UI target matching instruction is currently on screen.
    Returns exists true/false; does not move or click.
    Use when the step depends on whether something is visible; the brain decides
    whether to continue based on exists and the full step wording (e.g. 如果畫面上有… / 如果畫面上沒有…).

    instruction: primary target phrase to look for (e.g. 「取代目的地中的檔案」文字).
    nearby_objects: optional list of nearby landmark labels used to disambiguate the
    target (e.g. ["「取消」文字", "「略過」文字"]). Prefer this over embedding
    （附近有…） comments inside instruction.
    '''
    return await _check_object_exists(
        instruction=instruction,
        nearby_objects=nearby_objects,
    )


@mcp_server.tool()
async def drag(
    start_instruction: str,
    destination_instruction: str,
    start_nearby_objects: list[str] | None = None,
    destination_nearby_objects: list[str] | None = None,
    start_click_window: dict | None = None,
    destination_click_window: dict | None = None,
    duration: float = 0.5,
    button: str = "left",
    start_hub_source: str | None = None,
    start_landmark_geometry: dict | None = None,
    start_control_type: str | None = None,
    start_name: str | None = None,
    start_value: str | None = None,
    start_parents: list | None = None,
):
    '''
    Drag from the UI target matching start_instruction to the target matching
    destination_instruction. It will move the mouse cursor to the start_instruction and then drag to the destination_instruction.
    start_instruction: the source phrase, including any relative pixel offsets in Traditional Chinese (e.g. 「OneNote」文字左方5個像素、下方55個像素的位置) or scrollbar track percent (e.g. 滾動條的20%處)
    destination_instruction: the destination phrase, including any relative pixel offsets in Traditional Chinese (e.g. 「OneNote」文字左方5個像素、下方55個像素的位置) or scrollbar track percent (e.g. 滾動條的80%處 or bare 80%處 when pinning to the start scrollbar)
    start_nearby_objects: optional list of nearby landmark labels used to disambiguate the
    drag source (e.g. ["「Desktop」文字"]). Prefer this over embedding （起點附近有…）
    comments inside start_instruction.
    destination_nearby_objects: optional list of nearby landmark labels used to disambiguate
    the drag destination (e.g. ["「新增文字文件txt」文字"]). Prefer this over embedding
    （附近有…） / （終點附近有…） comments inside destination_instruction.
    start_click_window: optional press-time window payload from recording (local rect) used
    to gate OCR/enhance to the drag source window during replay, same as move_mouse click_window.
    destination_click_window: optional release-time window payload from recording (local rect)
    used to gate OCR/enhance to the drop window during replay.
    start_hub_source / start_landmark_geometry / start_control_type / start_name /
    start_value / start_parents: optional recorded UIA identity for the start
    target (same meaning as move_mouse). Scrollbar drags carry these so replay can
    run constellation-EFP and ancestor-path lookup before YOLO+OCR.
    '''
    return await _drag(
        start_instruction=start_instruction,
        destination_instruction=destination_instruction,
        start_nearby_objects=start_nearby_objects,
        destination_nearby_objects=destination_nearby_objects,
        start_click_window=start_click_window,
        destination_click_window=destination_click_window,
        duration=duration,
        button=button,
        start_hub_source=start_hub_source,
        start_landmark_geometry=start_landmark_geometry,
        start_control_type=start_control_type,
        start_name=start_name,
        start_value=start_value,
        start_parents=start_parents,
    )


@mcp_server.tool()
def right_click(
    instruction: str = "",
):
    '''
    Right-click at the current cursor position.
    '''
    return _with_instruction(_right_click(), instruction)


@mcp_server.tool()
def middle_click(
    instruction: str = "",
):
    '''
    Middle-click at the current cursor position.
    '''
    return _with_instruction(_middle_click(), instruction)


@mcp_server.tool()
def double_click(
    modifiers: list[str] | None = None,
    instruction: str = "",
):
    '''
    Double-click at the current cursor position (連按2下).
    Do not use for a normal single click (點擊 / 點選) — use click instead.
    For Ctrl+double-click or Shift+double-click, pass modifiers=["ctrl"] or modifiers=["shift"].
    '''
    return _with_instruction(_double_click(modifiers=modifiers), instruction)


@mcp_server.tool()
def triple_click(
    modifiers: list[str] | None = None,
    instruction: str = "",
):
    '''
    Triple-click at the current cursor position (連按3下).
    For Ctrl+triple-click or Shift+triple-click, pass modifiers=["ctrl"] or modifiers=["shift"].
    '''
    return _with_instruction(_triple_click(modifiers=modifiers), instruction)


@mcp_server.tool()
def cursor_position(
    instruction: str = "",
):
    '''
    Get the current mouse cursor coordinates.
    '''
    return _cursor_position(instruction=instruction)


@mcp_server.tool()
def left_mouse_down(
    instruction: str = "",
):
    '''
    Press and hold the left mouse button.
    '''
    return _with_instruction(_left_mouse_down(), instruction)


@mcp_server.tool()
def left_mouse_up(
    instruction: str = "",
):
    '''
    Release the left mouse button.
    '''
    return _with_instruction(_left_mouse_up(), instruction)


@mcp_server.tool()
def scroll(
    clicks: int = 0,
    instruction: str = "",
    # Plain ``dict``: ollama builds a schema model from these string annotations
    # in its own module, where ``Any`` is undefined.
    scroll_host: dict | None = None,
    vertical: float | None = None,
    horizontal: float | None = None,
    scroll_source: str | None = None,
):
    '''
    Scroll the mouse wheel at the current cursor, or scroll a recorded
    ``scroll_host`` directly to ``vertical``/``horizontal`` when provided.
    Positive ``clicks`` move the document downward (toward the bottom);
    negative move upward. Each unit is roughly one wheel detent.
    '''
    if isinstance(scroll_host, dict) and scroll_host and (
        vertical is not None or horizontal is not None
    ):
        from cua_mcp.hand_tools import scroll_host_to_position

        return _with_instruction(
            scroll_host_to_position(
                scroll_host=scroll_host,
                vertical=vertical,
                horizontal=horizontal,
                scroll_source=scroll_source,
            ),
            instruction,
        )
    return _with_instruction(_scroll(clicks=clicks), instruction)


@mcp_server.tool()
def hold_key(
    key: str,
    seconds: float,
    instruction: str = "",
):
    '''
    Hold a keyboard key for a duration.
    '''
    return _with_instruction(_hold_key(key=key, seconds=seconds), instruction)


@mcp_server.tool()
def hold_mouse(
    seconds: float,
    button: str = "left",
    modifiers: list[str] | None = None,
    instruction: str = "",
):
    '''
    Press and hold a mouse button for a duration, then release.
    Optional modifiers (e.g. ["ctrl"], ["shift"]) are held for the duration.
    '''
    return _with_instruction(
        _hold_mouse(seconds=seconds, button=button, modifiers=modifiers),
        instruction,
    )


@mcp_server.tool()
def zoom(
    scroll_clicks: int,
    instruction: str = "",
):
    '''
    Zoom in or out using mouse wheel input.
    '''
    return _with_instruction(_zoom(scroll_clicks=scroll_clicks), instruction)


@mcp_server.tool()
async def maximize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
):
    '''
    Maximize windows matching the title text. Set the window_title_contains
    to "all" to maximize all windows. Optional process_name (e.g. Notepad.exe)
    narrows many title matches or falls back when the title is not found.
    '''
    return _with_instruction(
        await _maximize_windows(
            window_title_contains=window_title_contains,
            instruction=instruction,
            process_name=process_name,
        ),
        instruction,
    )


@mcp_server.tool()
async def close_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
    max_windows: int = 0,
):
    '''
    Close windows matching the title text. Set the window_title_contains to
    "all" to close all windows. Optional process_name (e.g. Notepad.exe)
    narrows many title matches or falls back when the title is not found.
    Optional max_windows > 0 closes at most that many (topmost first).
    '''
    return _with_instruction(
        await _close_windows(
            window_title_contains=window_title_contains,
            instruction=instruction,
            process_name=process_name,
            max_windows=max_windows,
        ),
        instruction,
    )


@mcp_server.tool()
async def minimize_windows(
    window_title_contains: str,
    instruction: str = "",
    process_name: str = "",
):
    '''
    Minimize windows matching the title text. Set the window_title_contains
    to "all" to minimize all windows. Optional process_name (e.g. Notepad.exe)
    narrows many title matches or falls back when the title is not found.
    '''
    return _with_instruction(
        await _minimize_windows(
            window_title_contains=window_title_contains,
            instruction=instruction,
            process_name=process_name,
        ),
        instruction,
    )


@mcp_server.tool()
def open_website(
    url: str,
    new: int = 0,
    autoraise: bool = True,
    instruction: str = "",
):
    '''
    Open a URL in the default web browser.
    '''
    normalized = (url or "").strip()
    if not normalized:
        raise ValueError("url must be a non-empty string")
    if "://" not in normalized:
        normalized = f"https://{normalized}"

    ok = webbrowser.open(normalized, new=new, autoraise=autoraise)
    return {
        "status": "opened" if ok else "not_opened",
        "url": normalized,
        "new": new,
        "autoraise": autoraise,
        "instruction": instruction,
    }


@mcp_server.tool()
def list_storage_files(
    pattern: str = "*",
    max_results: int = 200,
    instruction: str = "",
):
    '''
    List files in run storage.
    '''
    return _with_instruction(
        _list_storage_files(pattern=pattern, max_results=max_results),
        instruction,
    )


@mcp_server.tool()
def open_storage_text(
    file_name: str,
    max_chars: int = 20000,
    encoding: str = "utf-8",
    instruction: str = "",
):
    '''
    Read a text file from run storage.
    '''
    return _with_instruction(
        _read_storage_text(
            file_name=file_name,
            max_chars=max_chars,
            encoding=encoding,
        ),
        instruction,
    )


TOOL_FUNCTIONS: list[callable[..., Any]] = [
    click,
    type_text,
    press_key,
    hotkey,
    set_combo_box_value,
    set_date_input_value,
    wait,
    store_text,
    store_clipboard_text,
    store_image,
    key,
    move_mouse,
    move_mouse_visual,
    check_object_exists,
    drag,
    right_click,
    cursor_position,
    left_mouse_down,
    left_mouse_up,
    scroll,
    hold_key,
    hold_mouse,
    zoom,
    maximize_windows,
    close_windows,
    minimize_windows,
    triple_click,
    middle_click,
    double_click,
    open_website,
]


def get_mode_tool_functions() -> list[callable[..., Any]]:
    """Return the action tools exposed to the model for the active run mode."""
    if is_smart_mode():
        hidden_names = {"move_mouse"}
    elif not is_runtime_command_mode():
        hidden_names = {"move_mouse_visual"}
    else:
        hidden_names = set()
    return [tool for tool in TOOL_FUNCTIONS if tool.__name__ not in hidden_names]


def get_mode_tool_names() -> set[str]:
    """Return action tool names exposed to the model for the active run mode."""
    return {tool.__name__ for tool in get_mode_tool_functions()}


VERIFICATION_TOOLS: list[callable[..., Any]] = [
    list_storage_files,
    open_storage_text,
]

if __name__ == "__main__":
    mcp_server.run(transport="stdio")
