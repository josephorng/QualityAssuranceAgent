from __future__ import annotations

import asyncio
import ctypes
import faulthandler
import json
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

CRASH_LOG_FILENAME = "ComputerAgent_crash.log"
FAULT_LOG_FILENAME = "ComputerAgent_fault.log"


def _application_dir_for_crash_log() -> Path:
    """Directory containing the distributed exe (onefile-safe), or project root in dev."""
    # Nuitka onefile runs from a temp unpack dir; argv[0] is still the launched .exe.
    if getattr(sys, "frozen", False) or globals().get("__compiled__") is not None:
        if sys.argv:
            launched = Path(sys.argv[0]).expanduser()
            try:
                launched = launched.resolve()
            except OSError:
                pass
            if launched.suffix.lower() == ".exe" and launched.parent.is_dir():
                return launched.parent
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _crash_log_path() -> Path:
    return _application_dir_for_crash_log() / CRASH_LOG_FILENAME


def _fault_log_path() -> Path:
    return _application_dir_for_crash_log() / FAULT_LOG_FILENAME


_FAULT_HEARTBEAT_INTERVAL_S = 60.0
_fault_log_path_active: Path | None = None
_fault_heartbeat_stop = threading.Event()

# Transient COM/RPC failures raised as first-chance SEH during UIA.
# HRESULT forms (0x8001xxxx) and NTSTATUS RPC_NT_* forms (0xC002xxxx).
#
# These are RaiseException-based: returning EXCEPTION_CONTINUE_EXECUTION
# re-enters the raise and stack-overflows (seen as many 0x8001010d then
# "stack overflow" while a target window is still creating). Let structured
# exception handlers convert them to HRESULT via EXCEPTION_CONTINUE_SEARCH.
#
# EXCEPTION_BREAKPOINT (0x80000003) is a real int3; skip it with
# CONTINUE_EXECUTION after advancing Rip/Eip.
#
# On Windows we do not use faulthandler.enable()'s VEH: it dumps every
# error-bit SEH (including these COM codes) as "Windows fatal exception".
# Our VEH silences the non-fatal list and dump_traceback's real fatals.
_RPC_E_CALL_REJECTED = 0x80010001
_RPC_E_SERVERCALL_RETRYLATER = 0x8001010A
_RPC_E_CANTCALLOUT_ININPUTSYNCCALL = 0x8001010D
_RPC_NT_SERVER_UNAVAILABLE = 0xC0020015
_RPC_NT_CALL_FAILED = 0xC0020017
_RPC_NT_CALL_FAILED_DNE = 0xC0020018
_RPC_NT_INTERNAL_ERROR = 0xC0020043
_EXCEPTION_BREAKPOINT = 0x80000003
_EXCEPTION_NONCONTINUABLE = 0x1
_EXCEPTION_ACCESS_VIOLATION = 0xC0000005
_EXCEPTION_ILLEGAL_INSTRUCTION = 0xC000001D
_EXCEPTION_INT_DIVIDE_BY_ZERO = 0xC0000094
_EXCEPTION_PRIV_INSTRUCTION = 0xC0000096
_EXCEPTION_STACK_OVERFLOW = 0xC00000FD
_STATUS_HEAP_CORRUPTION = 0xC0000374
_STATUS_STACK_BUFFER_OVERRUN = 0xC0000409
# AMD64 CONTEXT.Rip / x86 CONTEXT.Eip offsets (winnt.h).
_CONTEXT_RIP_OFFSET = 0xF8
_CONTEXT_EIP_OFFSET = 0xB8
_NONFATAL_COM_EXCEPTION_CODES = frozenset(
    {
        _RPC_E_CALL_REJECTED,
        _RPC_E_SERVERCALL_RETRYLATER,
        _RPC_E_CANTCALLOUT_ININPUTSYNCCALL,
        _RPC_NT_SERVER_UNAVAILABLE,
        _RPC_NT_CALL_FAILED,
        _RPC_NT_CALL_FAILED_DNE,
        _RPC_NT_INTERNAL_ERROR,
        _EXCEPTION_BREAKPOINT,
    }
)
_FATAL_WINDOWS_EXCEPTION_CODES = frozenset(
    {
        _EXCEPTION_ACCESS_VIOLATION,
        _EXCEPTION_ILLEGAL_INSTRUCTION,
        _EXCEPTION_INT_DIVIDE_BY_ZERO,
        _EXCEPTION_PRIV_INSTRUCTION,
        _EXCEPTION_STACK_OVERFLOW,
        _STATUS_HEAP_CORRUPTION,
        _STATUS_STACK_BUFFER_OVERRUN,
    }
)
_EXCEPTION_CONTINUE_EXECUTION = -1
_EXCEPTION_CONTINUE_SEARCH = 0
# Keep the WINFUNCTYPE callback alive for the process lifetime.
_nonfatal_com_veh_handler: Any = None
_nonfatal_com_veh_handle: Any = None
_fault_dump_file: Any = None
_fault_dump_lock = threading.Lock()
_fault_dump_in_progress = False


def _advance_past_breakpoint(context_addr: int) -> None:
    """Skip the 1-byte int3 (0xCC) so CONTINUE_EXECUTION does not re-hit it."""
    if not context_addr:
        return
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        rip = ctypes.c_uint64.from_address(context_addr + _CONTEXT_RIP_OFFSET)
        rip.value += 1
    else:
        eip = ctypes.c_uint32.from_address(context_addr + _CONTEXT_EIP_OFFSET)
        eip.value += 1


def _dump_windows_fatal(code: int) -> None:
    """Write a faulthandler-style dump for real fatals (not transient COM SEH)."""
    global _fault_dump_in_progress
    fault_file = _fault_dump_file
    if fault_file is None:
        return
    with _fault_dump_lock:
        if _fault_dump_in_progress:
            return
        _fault_dump_in_progress = True
    try:
        try:
            fault_file.write(f"Windows fatal exception: code 0x{code:08x}\n")
            fault_file.flush()
        except OSError:
            pass
        try:
            faulthandler.dump_traceback(file=fault_file, all_threads=True)
        except Exception:
            pass
    finally:
        _fault_dump_in_progress = False


_native_veh_stub_keepalive: list[Any] = []
_unhandled_filter_callback: Any = None


def _build_native_veh_stub() -> bytes:
    """x64 machine code for the VEH, with no Python calls.

    ``LONG stub(EXCEPTION_POINTERS *p)``:
      * ``EXCEPTION_BREAKPOINT``: if continuable, ``CONTEXT.Rip += 1`` and
        return ``EXCEPTION_CONTINUE_EXECUTION``; else ``CONTINUE_SEARCH``.
      * everything else (including transient COM codes, and first-chance
        access violations that native code handles itself): ``CONTINUE_SEARCH``.
    """
    code = bytearray()
    code += b"\x48\x8b\x01"  # mov rax, [rcx]        ; ExceptionRecord
    code += b"\x8b\x10"  # mov edx, [rax]             ; ExceptionCode
    code += b"\x81\xfa" + _EXCEPTION_BREAKPOINT.to_bytes(4, "little")  # cmp edx, imm32
    code += b"\x75"  # jne ret_search (rel8, patched)
    jne_pos = len(code)
    code += b"\x00"
    code += b"\xf7\x40\x04\x01\x00\x00\x00"  # test dword [rax+4], NONCONTINUABLE
    code += b"\x75"  # jnz ret_search (rel8, patched)
    jnz_pos = len(code)
    code += b"\x00"
    code += b"\x48\x8b\x51\x08"  # mov rdx, [rcx+8]  ; ContextRecord
    code += b"\x48\x83\x82" + _CONTEXT_RIP_OFFSET.to_bytes(4, "little") + b"\x01"
    code += b"\xb8\xff\xff\xff\xff"  # mov eax, -1 (CONTINUE_EXECUTION)
    code += b"\xc3"  # ret

    ret_search = len(code)
    code[jne_pos] = ret_search - (jne_pos + 1)
    code[jnz_pos] = ret_search - (jnz_pos + 1)
    code += b"\x31\xc0"  # xor eax, eax (CONTINUE_SEARCH)
    code += b"\xc3"  # ret
    return bytes(code)


def _allocate_native_veh_stub() -> int:
    """Copy the native VEH stub into executable memory; 0 if unavailable (non-x64)."""
    if os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return 0
    try:
        stub = _build_native_veh_stub()
        virtual_alloc = ctypes.windll.kernel32.VirtualAlloc
        virtual_alloc.restype = ctypes.c_void_p
        virtual_alloc.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_ulong,
            ctypes.c_ulong,
        ]
        # MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE
        mem = virtual_alloc(None, len(stub), 0x3000, 0x40)
        if not mem:
            return 0
        ctypes.memmove(mem, stub, len(stub))
        _native_veh_stub_keepalive.append(mem)
        return int(mem)
    except Exception:
        return 0


def _install_unhandled_exception_dump() -> None:
    """Dump Python stacks only for SEH that no handler handled (the process dies).

    A VEH sees *first-chance* exceptions, many of which are benign: native code
    (Winsock, gevent, COM, drivers) routinely takes and handles an access
    violation internally. Dumping from the VEH treated those as fatal. The
    unhandled-exception filter only runs when nothing handled it, so it is the
    right place to dump.
    """
    global _unhandled_filter_callback
    if os.name != "nt" or _unhandled_filter_callback is not None:
        return
    filter_type = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)

    @filter_type
    def _filter(exc_ptrs: int) -> int:
        try:
            code = 0
            if exc_ptrs:
                record_addr = ctypes.c_void_p.from_address(exc_ptrs).value
                if record_addr:
                    code = ctypes.c_ulong.from_address(record_addr).value
            _dump_windows_fatal(code & 0xFFFFFFFF)
        except Exception:
            pass
        return _EXCEPTION_CONTINUE_SEARCH

    set_filter = ctypes.windll.kernel32.SetUnhandledExceptionFilter
    set_filter.argtypes = [filter_type]
    set_filter.restype = ctypes.c_void_p
    set_filter(_filter)
    _unhandled_filter_callback = _filter


def _install_nonfatal_com_veh() -> None:
    """Windows VEH: skip int3 breakpoints; let transient COM SEH propagate.

    COM allowlist codes use ``EXCEPTION_CONTINUE_SEARCH`` so ole32 can turn
    ``RaiseException(hr)`` into a failed HRESULT. ``CONTINUE_EXECUTION`` on
    those codes re-raises until stack overflow. Breakpoints skip the int3 via
    ``CONTINUE_EXECUTION``.

    A VEH runs on *every* first-chance SEH on whatever thread raised it,
    including while CPython has an exception pending (e.g. a socket
    ``TimeoutError``). Entering a Python callback then fails with
    ``SystemError: ... returned a result with an exception set`` and clobbers
    the pending exception (this crashed recording during Triton inference). So
    on x64 the VEH is a native stub that never calls Python; real fatals are
    dumped from the unhandled-exception filter instead.
    """
    global _nonfatal_com_veh_handler, _nonfatal_com_veh_handle
    if os.name != "nt":
        return
    if _nonfatal_com_veh_handle is not None:
        return

    _install_unhandled_exception_dump()

    add_veh = ctypes.windll.kernel32.AddVectoredExceptionHandler
    add_veh.restype = ctypes.c_void_p

    stub_mem = _allocate_native_veh_stub()
    if stub_mem:
        add_veh.argtypes = [ctypes.c_ulong, ctypes.c_void_p]
        handle = add_veh(1, stub_mem)
        if handle:
            _nonfatal_com_veh_handle = handle
        return

    # 32-bit fallback: Python handler restricted to breakpoints.
    handler_type = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)

    @handler_type
    def _handler(exc_ptrs: int) -> int:
        try:
            record_addr = ctypes.c_void_p.from_address(exc_ptrs).value
            if not record_addr:
                return _EXCEPTION_CONTINUE_SEARCH
            code = ctypes.c_ulong.from_address(record_addr).value & 0xFFFFFFFF
            flags = ctypes.c_ulong.from_address(record_addr + 4).value & 0xFFFFFFFF
            if code == _EXCEPTION_BREAKPOINT and not flags & _EXCEPTION_NONCONTINUABLE:
                ctx = ctypes.c_void_p.from_address(
                    exc_ptrs + ctypes.sizeof(ctypes.c_void_p)
                ).value
                _advance_past_breakpoint(int(ctx) if ctx else 0)
                return _EXCEPTION_CONTINUE_EXECUTION
        except Exception:
            pass
        return _EXCEPTION_CONTINUE_SEARCH

    add_veh.argtypes = [ctypes.c_ulong, handler_type]
    handle = add_veh(1, _handler)
    if handle:
        _nonfatal_com_veh_handler = _handler
        _nonfatal_com_veh_handle = handle


def _write_fault_marker(path: Path, kind: str, **fields: Any) -> None:
    """Append a human-readable marker. Safe under concurrent faulthandler dumps."""
    parts = [
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        f"kind={kind}",
        f"pid={os.getpid()}",
    ]
    for key, value in fields.items():
        parts.append(f"{key}={value!r}")
    line = "--- " + " ".join(parts) + " ---\n"
    try:
        with open(path, "a", encoding="utf-8", errors="replace") as handle:
            handle.write(line)
            handle.flush()
    except OSError:
        pass


def _fault_heartbeat_loop(path: Path) -> None:
    """Periodic timestamps so SEH dumps (no built-in time) can be bracketed."""
    while not _fault_heartbeat_stop.wait(_FAULT_HEARTBEAT_INTERVAL_S):
        _write_fault_marker(path, "heartbeat")


def _install_faulthandler() -> None:
    """Dump native / fatal-error traces (segfaults bypass sys.excepthook).

    On Windows, skip ``faulthandler.enable`` (its VEH treats transient COM
    SEH as fatal dumps). A custom VEH silences those and dumps real fatals.
    Elsewhere, use faulthandler as usual. Session banner + heartbeat bracket
    dumps that have no timestamps of their own.
    """
    global _fault_log_path_active, _fault_dump_file
    candidates = [_fault_log_path(), Path(tempfile.gettempdir()) / FAULT_LOG_FILENAME]
    for path in candidates:
        try:
            # Keep the handle open for the process lifetime; dumps need it.
            fault_file = open(path, "a", encoding="utf-8", errors="replace")
            _fault_dump_file = fault_file
            if os.name == "nt":
                _install_nonfatal_com_veh()
            else:
                faulthandler.enable(file=fault_file, all_threads=True)
            _fault_log_path_active = path
            _write_fault_marker(
                path,
                "session_start",
                executable=sys.executable,
                cwd=os.getcwd(),
                frozen=getattr(sys, "frozen", False),
            )
            _fault_heartbeat_stop.clear()
            threading.Thread(
                target=_fault_heartbeat_loop,
                args=(path,),
                name="cua-fault-heartbeat",
                daemon=True,
            ).start()
            return
        except OSError:
            continue


def write_crash_log(
    exc: BaseException | None = None,
    *,
    exc_info: tuple[type[BaseException], BaseException, Any] | None = None,
) -> Path | None:
    """Write a crash report to ComputerAgent_crash.log (exe dir, else %TEMP%)."""
    if exc_info is not None:
        tb_text = "".join(traceback.format_exception(*exc_info))
    elif exc is not None:
        tb_text = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    else:
        tb_text = "".join(traceback.format_exception(*sys.exc_info()))

    lines = [
        f"timestamp_utc={datetime.now(timezone.utc).isoformat()}",
        f"executable={sys.executable!r}",
        f"cwd={os.getcwd()!r}",
        f"frozen={getattr(sys, 'frozen', False)!r}",
        "",
        tb_text.rstrip(),
        "",
    ]
    text = "\n".join(lines)
    candidates = [_crash_log_path(), Path(tempfile.gettempdir()) / CRASH_LOG_FILENAME]
    for path in candidates:
        try:
            path.write_text(text, encoding="utf-8")
            return path
        except OSError:
            continue
    return None


def _ensure_stdio_streams() -> None:
    """Windows GUI builds (--windows-console-mode=disable) leave stdout/stderr as None.

    CustomTkinter writes font warnings to sys.stderr; without a stream that raises
    AttributeError: 'NoneType' object has no attribute 'write'.
    """
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8", errors="replace")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8", errors="replace")


def _install_crash_logging() -> None:
    """Log uncaught exceptions (main thread and other threads) to ComputerAgent_crash.log."""

    def _excepthook(
        exc_type: type[BaseException],
        exc: BaseException,
        tb: Any,
    ) -> None:
        write_crash_log(exc_info=(exc_type, exc, tb))
        try:
            dismiss_nuitka_onefile_splash()
        except Exception:
            pass
        sys.__excepthook__(exc_type, exc, tb)

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is not None and args.exc_value is not None:
            write_crash_log(exc_info=(args.exc_type, args.exc_value, args.exc_traceback))
        previous(args)

    previous = threading.excepthook
    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook


def clear_runs_folder(runs_root: Path) -> None:
    runs_root.mkdir(parents=True, exist_ok=True)
    for item in runs_root.iterdir():
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def prepare_run_session(
    *,
    runs_root: Path,
    task: str,
    runtime_mode: bool,
    selected_script_path: Path | None,
    script_steps: list[str] | None,
    eye_monitor_indices: list[int],
    clear_runs_root: bool,
    run_folder_name: str | None = None,
    smart_mode: bool = False,
    smart_goal: str | None = None,
) -> tuple[Any, Any, str]:
    """Create run directory, set process env for script/runtime/smart mode and monitor selection."""
    from src.common.run_state import RunStateManager
    from src.common.runtime_context import (
        RUNTIME_COMMAND_MODE_ENV,
        SCRIPT_BASELINE_AFTER_ENV,
        SCRIPT_EVENT_INDICES_ENV,
        SCRIPT_LINES_ENV,
        SCRIPT_OUTCOMES_ENV,
        SCRIPT_PATH_ENV,
        SCRIPT_WINDOW_VERIFY_ENV,
        SMART_GOAL_ENV,
        SMART_MODE_ENV,
        set_runtime_env,
    )

    if clear_runs_root:
        clear_runs_folder(runs_root)
    if not eye_monitor_indices:
        raise ValueError("eye_monitor_indices must be non-empty")
    if smart_mode and runtime_mode:
        raise ValueError("smart_mode and runtime_mode are mutually exclusive")
    manager = RunStateManager(runs_root=runs_root)
    paths = manager.init_run(task, run_folder_name)
    run_id = paths.root.name

    set_runtime_env(paths.root, run_id)
    os.environ.pop(RUNTIME_COMMAND_MODE_ENV, None)
    os.environ.pop(SMART_MODE_ENV, None)
    os.environ.pop(SMART_GOAL_ENV, None)
    os.environ.pop(SCRIPT_PATH_ENV, None)
    os.environ.pop(SCRIPT_LINES_ENV, None)
    os.environ.pop(SCRIPT_OUTCOMES_ENV, None)
    os.environ.pop(SCRIPT_BASELINE_AFTER_ENV, None)
    os.environ.pop(SCRIPT_WINDOW_VERIFY_ENV, None)
    os.environ.pop(SCRIPT_EVENT_INDICES_ENV, None)

    if smart_mode:
        goal = (smart_goal or task or "").strip()
        if not goal:
            raise ValueError("Smart mode requires a non-empty goal")
        os.environ[SMART_MODE_ENV] = "1"
        os.environ[SMART_GOAL_ENV] = goal
        if selected_script_path is not None:
            os.environ[SCRIPT_PATH_ENV] = str(selected_script_path)
    elif runtime_mode:
        os.environ[RUNTIME_COMMAND_MODE_ENV] = "1"
    else:
        if selected_script_path is None or script_steps is None:
            raise ValueError("Script mode requires selected_script_path and script_steps")
        os.environ[SCRIPT_PATH_ENV] = str(selected_script_path)
        os.environ[SCRIPT_LINES_ENV] = json.dumps(script_steps, ensure_ascii=False)
        from src.common.script_helper import (
            collect_recording_baseline_after_paths,
            collect_recording_instruction_event_indices,
            collect_recording_script_text,
            collect_recording_window_verifies,
            parse_script_steps_with_outcomes,
            recording_run_dir,
        )

        rec = recording_run_dir(selected_script_path)
        if rec is not None:
            script_raw = collect_recording_script_text(rec)
            try:
                from src.recorder.compile_tool_calls import ensure_recording_tool_cache

                ensure_recording_tool_cache(rec)
            except Exception as exc:
                manager.log_info(f"ensure_recording_tool_cache failed: {exc}")
        else:
            try:
                script_raw = Path(selected_script_path).read_text(encoding="utf-8")
            except OSError:
                script_raw = "\n".join(script_steps)
        _steps, outcomes = parse_script_steps_with_outcomes(script_raw)
        if len(outcomes) != len(script_steps):
            outcomes = [None] * len(script_steps)
        os.environ[SCRIPT_OUTCOMES_ENV] = json.dumps(outcomes, ensure_ascii=False)
        if rec is not None:
            baselines = collect_recording_baseline_after_paths(rec)
            if len(baselines) != len(script_steps):
                baselines = [None] * len(script_steps)
            os.environ[SCRIPT_BASELINE_AFTER_ENV] = json.dumps(baselines, ensure_ascii=False)
            verifies = collect_recording_window_verifies(rec)
            if len(verifies) != len(script_steps):
                verifies = [{} for _ in script_steps]
            os.environ[SCRIPT_WINDOW_VERIFY_ENV] = json.dumps(verifies, ensure_ascii=False)
            event_indices = collect_recording_instruction_event_indices(rec)
            if len(event_indices) != len(script_steps):
                event_indices = [None] * len(script_steps)
            os.environ[SCRIPT_EVENT_INDICES_ENV] = json.dumps(
                event_indices, ensure_ascii=False
            )
    primary = eye_monitor_indices[0]
    os.environ["EYE_MONITOR_INDEX"] = str(primary)
    if len(eye_monitor_indices) > 1:
        os.environ["EYE_MONITOR_INDICES"] = ",".join(str(i) for i in eye_monitor_indices)
    else:
        os.environ.pop("EYE_MONITOR_INDICES", None)
    manager.log_info(f"Eye capture monitors primary={primary} all={eye_monitor_indices}")
    return manager, paths, run_id


_coordinator_loop_lock = threading.Lock()
_coordinator_loop: asyncio.AbstractEventLoop | None = None
_coordinator_main_task: asyncio.Task[None] | None = None


def request_coordinator_cancel() -> bool:
    """Cancel the coordinator task created by ``run_coordinator_sync`` (safe from another thread)."""
    with _coordinator_loop_lock:
        loop = _coordinator_loop
        task = _coordinator_main_task
    if loop is None or task is None:
        return False
    try:
        if loop.is_closed():
            return False
        loop.call_soon_threadsafe(task.cancel)
        return True
    except RuntimeError:
        return False


def run_coordinator_sync(*, smart_mode: bool = False) -> None:
    """Run one coordinator lifecycle; caller must set env and ``prepare_run_session`` first."""
    from src.common.llm_factory import reset_llm_client
    from src.common.run_state import reset_run_state_manager
    from src.runtime.coordinator import RuntimeCoordinator

    reset_run_state_manager()
    # ``asyncio.run`` closes its loop when the run ends; drop LLM clients so the next
    # run builds fresh async transports instead of reusing ones bound to a closed loop.
    reset_llm_client()

    async def _main() -> None:
        global _coordinator_loop, _coordinator_main_task
        loop = asyncio.get_running_loop()
        task = asyncio.current_task()
        with _coordinator_loop_lock:
            _coordinator_loop = loop
            _coordinator_main_task = task
        try:
            if smart_mode:
                from src.runtime.smart_coordinator import SmartCoordinator

                coordinator: Any = SmartCoordinator()
            else:
                coordinator = RuntimeCoordinator()
            await coordinator.run()
        finally:
            with _coordinator_loop_lock:
                _coordinator_loop = None
                _coordinator_main_task = None

    from cua_mcp import hand_tools

    hand_tools.backup_clipboard()
    try:
        asyncio.run(_main())
    finally:
        hand_tools.restore_clipboard()


def _force_close_nuitka_splash_windows(target_pids: set[int]) -> None:
    """Hide Nuitka Splash HWNDs owned by ``target_pids``.

    Nuitka paints via ``UpdateLayeredWindow``. On VMs the parent may never DestroyWindow
    after the feedback file is deleted, and ``SetLayeredWindowAttributes`` does not clear
    ``UpdateLayeredWindow`` content. Wipe with ``UpdateLayeredWindow`` (transparent 1x1),
    then strip ``WS_VISIBLE`` / hide / move off-screen — no parent message pump required.
    """
    if os.name != "nt" or not target_pids:
        return
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    SW_HIDE = 0
    GWL_STYLE = -16
    GWL_EXSTYLE = -20
    SWP_NOZORDER = 0x0004
    SWP_NOACTIVATE = 0x0010
    SWP_HIDEWINDOW = 0x0080
    SWP_FRAMECHANGED = 0x0020
    WS_VISIBLE = 0x10000000
    WS_EX_LAYERED = 0x00080000
    ULW_ALPHA = 0x00000002
    AC_SRC_OVER = 0x00
    AC_SRC_ALPHA = 0x01

    class _POINT(ctypes.Structure):
        _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]

    class _SIZE(ctypes.Structure):
        _fields_ = [("cx", ctypes.c_long), ("cy", ctypes.c_long)]

    class _BLENDFUNCTION(ctypes.Structure):
        _fields_ = [
            ("BlendOp", ctypes.c_byte),
            ("BlendFlags", ctypes.c_byte),
            ("SourceConstantAlpha", ctypes.c_byte),
            ("AlphaFormat", ctypes.c_byte),
        ]

    def _wipe_layered(hwnd: int) -> None:
        """Replace UpdateLayeredWindow content with a transparent 1x1 bitmap."""
        hdc_screen = user32.GetDC(0)
        if not hdc_screen:
            return
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            user32.ReleaseDC(0, hdc_screen)
            return
        # 32bpp top-down DIB; pixel left as 0 => fully transparent.
        class _BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.c_uint32),
                ("biWidth", ctypes.c_int32),
                ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16),
                ("biBitCount", ctypes.c_uint16),
                ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32),
                ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32),
                ("biClrUsed", ctypes.c_uint32),
                ("biClrImportant", ctypes.c_uint32),
            ]

        class _BITMAPINFO(ctypes.Structure):
            _fields_ = [("bmiHeader", _BITMAPINFOHEADER), ("bmiColors", ctypes.c_uint32 * 1)]

        bmi = _BITMAPINFO()
        bmi.bmiHeader.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.bmiHeader.biWidth = 1
        bmi.bmiHeader.biHeight = -1
        bmi.bmiHeader.biPlanes = 1
        bmi.bmiHeader.biBitCount = 32
        bmi.bmiHeader.biCompression = 0  # BI_RGB
        bits = ctypes.c_void_p()
        hbmp = gdi32.CreateDIBSection(hdc_mem, ctypes.byref(bmi), 0, ctypes.byref(bits), None, 0)
        if not hbmp:
            gdi32.DeleteDC(hdc_mem)
            user32.ReleaseDC(0, hdc_screen)
            return
        old = gdi32.SelectObject(hdc_mem, hbmp)
        pt_dst = _POINT(-32000, -32000)
        size = _SIZE(1, 1)
        pt_src = _POINT(0, 0)
        blend = _BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
        user32.UpdateLayeredWindow(
            hwnd,
            hdc_screen,
            ctypes.byref(pt_dst),
            ctypes.byref(size),
            hdc_mem,
            ctypes.byref(pt_src),
            0,
            ctypes.byref(blend),
            ULW_ALPHA,
        )
        gdi32.SelectObject(hdc_mem, old)
        gdi32.DeleteObject(hbmp)
        gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(0, hdc_screen)

    @ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def _enum(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindow(hwnd):
            return True
        cls = ctypes.create_unicode_buffer(256)
        if user32.GetClassNameW(hwnd, cls, 256) <= 0 or cls.value != "Splash":
            return True
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if int(pid.value) not in target_pids:
            return True

        style_before = int(user32.GetWindowLongW(hwnd, GWL_STYLE))
        exstyle_before = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE))
        if exstyle_before & WS_EX_LAYERED:
            _wipe_layered(hwnd)

        user32.SetWindowLongW(hwnd, GWL_STYLE, style_before & ~WS_VISIBLE)
        user32.ShowWindow(hwnd, SW_HIDE)
        user32.SetWindowPos(
            hwnd,
            0,
            -32000,
            -32000,
            1,
            1,
            SWP_NOZORDER | SWP_NOACTIVATE | SWP_HIDEWINDOW | SWP_FRAMECHANGED,
        )
        return True

    user32.EnumWindows(_enum, 0)


def dismiss_nuitka_onefile_splash() -> None:
    """Close Nuitka's onefile splash once the hub window is ready (Windows onefile builds only)."""
    parent = os.environ.get("NUITKA_ONEFILE_PARENT")
    if not parent:
        return
    try:
        pid = int(parent)
    except ValueError:
        return
    splash_filename = os.path.join(
        tempfile.gettempdir(),
        f"onefile_{pid}_splash_feedback.tmp",
    )
    if os.path.exists(splash_filename):
        try:
            os.unlink(splash_filename)
        except OSError:
            pass

    # Nuitka parent should DestroyWindow after the indicator file vanishes, but on some
    # VMs the Splash HWND stays visible even after a successful unlink.
    force_pids = {pid, os.getpid()}
    try:
        ppid = os.getppid()
        if ppid:
            force_pids.add(int(ppid))
    except Exception:
        pass
    _force_close_nuitka_splash_windows(force_pids)


def analyze_screen_recording(
    run_dir: Path,
    *,
    on_progress: Callable[[int, int, str], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Analyze a finished screen recording session and write hub-script instructions."""
    from src.common.llm_factory import reset_llm_client
    from src.recorder.orchestrator import analyze_recording_session

    # Mirror run_coordinator_sync: rebuild the LLM client from agent settings and
    # avoid reusing async transports bound to a prior asyncio.run() loop.
    reset_llm_client()

    return asyncio.run(
        analyze_recording_session(
            run_dir,
            on_progress=on_progress,
            should_cancel=should_cancel,
        )
    )


def launch_gui() -> None:
    from app_main_hub import run_main_hub

    run_main_hub()


def main() -> None:
    from src.common.settings import apply_vision_env_from_settings

    apply_vision_env_from_settings()
    launch_gui()


if __name__ == "__main__":
    _ensure_stdio_streams()
    _install_crash_logging()
    _install_faulthandler()
    # Dismiss splash as soon as the child is alive — hub import can take minutes on VMs.
    try:
        dismiss_nuitka_onefile_splash()
    except Exception:
        pass
    try:
        if os.name == "nt":
            signal.signal(signal.SIGINT, signal.default_int_handler)
        main()
    except KeyboardInterrupt:
        raise
    except SystemExit:
        raise
    except BaseException as exc:
        log_path = write_crash_log(exc)
        try:
            dismiss_nuitka_onefile_splash()
        except Exception:
            pass
        if log_path is not None:
            print(f"Crash logged to: {log_path}", file=sys.stderr)
        raise SystemExit(1) from exc
