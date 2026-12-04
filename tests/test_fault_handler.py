"""Smoke tests for ComputerAgent_fault.log / faulthandler install."""

from __future__ import annotations

import ctypes
import faulthandler
import os
from pathlib import Path

import pytest

import main as main_mod


def test_install_faulthandler_writes_session_start(tmp_path: Path, monkeypatch) -> None:
    fault_path = tmp_path / "ComputerAgent_fault.log"
    monkeypatch.setattr(main_mod, "_fault_log_path", lambda: fault_path)
    monkeypatch.setattr(main_mod, "_FAULT_HEARTBEAT_INTERVAL_S", 3600.0)
    # Avoid stacking VEHs across repeated test runs on Windows.
    monkeypatch.setattr(main_mod, "_install_nonfatal_com_veh", lambda: None)
    main_mod._fault_heartbeat_stop.set()
    main_mod._fault_log_path_active = None

    main_mod._install_faulthandler()

    assert main_mod._fault_log_path_active == fault_path
    assert fault_path.is_file()
    text = fault_path.read_text(encoding="utf-8", errors="replace")
    assert "kind=session_start" in text
    # Windows uses a custom VEH instead of faulthandler.enable().
    if os.name != "nt":
        assert faulthandler.is_enabled()

    main_mod._fault_heartbeat_stop.set()


def test_nonfatal_com_exception_codes_cover_cantcallout() -> None:
    assert 0x8001010D in main_mod._NONFATAL_COM_EXCEPTION_CODES
    assert 0x8001010A in main_mod._NONFATAL_COM_EXCEPTION_CODES
    assert 0x80010001 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    # NTSTATUS RPC forms seen as SEH during cross-process UIA (e.g. Excel).
    assert 0xC0020043 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    assert 0xC0020017 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    assert 0xC0020018 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    assert 0xC0020015 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    # Breakpoint SEH while UIA hits an app that is still launching.
    assert 0x80000003 in main_mod._NONFATAL_COM_EXCEPTION_CODES
    # Real fatals are dumped; COM codes must not share that set.
    assert 0xC00000FD in main_mod._FATAL_WINDOWS_EXCEPTION_CODES
    assert 0x8001010D not in main_mod._FATAL_WINDOWS_EXCEPTION_CODES


def test_advance_past_breakpoint_bumps_instruction_pointer() -> None:
    if os.name != "nt":
        return
    ptr_size = ctypes.sizeof(ctypes.c_void_p)
    ctx_size = (
        main_mod._CONTEXT_RIP_OFFSET + 8
        if ptr_size == 8
        else main_mod._CONTEXT_EIP_OFFSET + 4
    )
    buf = (ctypes.c_ubyte * ctx_size)()
    addr = ctypes.addressof(buf)
    if ptr_size == 8:
        rip = ctypes.c_uint64.from_address(addr + main_mod._CONTEXT_RIP_OFFSET)
        rip.value = 0x1000
        main_mod._advance_past_breakpoint(addr)
        assert rip.value == 0x1001
    else:
        eip = ctypes.c_uint32.from_address(addr + main_mod._CONTEXT_EIP_OFFSET)
        eip.value = 0x1000
        main_mod._advance_past_breakpoint(addr)
        assert eip.value == 0x1001



class _Rec(ctypes.Structure):
    _fields_ = [("code", ctypes.c_ulong), ("flags", ctypes.c_ulong)]


class _Ptrs(ctypes.Structure):
    _fields_ = [("rec", ctypes.c_void_p), ("ctx", ctypes.c_void_p)]


@pytest.mark.skipif(
    os.name != "nt" or ctypes.sizeof(ctypes.c_void_p) != 8, reason="x64 Windows only"
)
def test_native_veh_stub_only_skips_breakpoints() -> None:
    stub = main_mod._allocate_native_veh_stub()
    assert stub
    stub_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(stub)

    ctx = (ctypes.c_ubyte * (main_mod._CONTEXT_RIP_OFFSET + 8))()
    rip = ctypes.c_uint64.from_address(
        ctypes.addressof(ctx) + main_mod._CONTEXT_RIP_OFFSET
    )

    def call(code: int, flags: int = 0) -> int:
        rec = _Rec(code, flags)
        ptrs = _Ptrs(ctypes.addressof(rec), ctypes.addressof(ctx))
        return stub_fn(ctypes.addressof(ptrs))

    rip.value = 0x1000
    assert call(main_mod._EXCEPTION_BREAKPOINT) == -1
    assert rip.value == 0x1001
    assert call(main_mod._EXCEPTION_BREAKPOINT, main_mod._EXCEPTION_NONCONTINUABLE) == 0
    assert rip.value == 0x1001
    for code in main_mod._NONFATAL_COM_EXCEPTION_CODES - {main_mod._EXCEPTION_BREAKPOINT}:
        assert call(code) == 0
    # First-chance access violations / C++ exceptions are never claimed or dumped.
    for code in (main_mod._EXCEPTION_ACCESS_VIOLATION, 0xE06D7363):
        assert call(code) == 0
    assert rip.value == 0x1001
