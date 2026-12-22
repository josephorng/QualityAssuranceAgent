---
name: debug-in-vm
description: Guides runtime debugging when the QualityAssuranceAgent executable runs inside a Windows VM built via nuitka.bat. Use when debugging in a VM, instrumenting code for VM reproduction, or collecting debug logs from VM runs and recordings.
---

# Debug in VM

When reproducing or verifying bugs inside a Windows VM, the app runs as a compiled executable built by `nuitka.bat` on a different machine/user profile than this workspace. Follow these rules so instrumentation logs are never lost and build round-trips stay minimal.

## 1. Route Debug Logs Into Copied Artifacts

Hardcoded host paths (such as `<workspace>/.cursor/debug-<id>.log`) do not exist in the VM. Write every debug log line into the folders the user copies back:

- **Replay runs**: write to `get_run_state_manager().require_paths().root / "debug-<id>.log"` (inside `runs/<run_folder>/`).
- **Live recording**: `require_paths()` raises `RuntimeError` because no replay run is active. Pass the active recording directory (`self._run_dir`, i.e., `recordings/<recording_folder>/`) as an `extra_dir` argument so recording-time logs land inside the recording folder instead of only `runs_root`.
- **Host fallback**: mirror to the workspace `.cursor/debug-<id>.log` only when `.cursor/` already exists.
- **Deduplicate targets** (`dict.fromkeys(targets)`) so each log line is written once per file.

```python
def _dbg_log(location: str, message: str, data: dict, hypothesis_id: str, extra_dir=None) -> None:
    try:
        import json, time
        from pathlib import Path
        line = json.dumps({
            "sessionId": "<id>", "runId": "pre-fix", "hypothesisId": hypothesis_id,
            "location": location, "message": message, "data": data,
            "timestamp": int(time.time() * 1000),
        }, ensure_ascii=False, default=str) + "\n"
        targets = [Path(extra_dir) / "debug-<id>.log"] if extra_dir else []
        try:
            from src.common.run_state import get_run_state_manager
            mgr = get_run_state_manager()
            try:
                targets.append(mgr.require_paths().root / "debug-<id>.log")
            except RuntimeError:
                targets.append(mgr.runs_root / "debug-<id>.log")
        except Exception:
            pass
        local = Path(r"<workspace>\.cursor\debug-<id>.log")
        if local.parent.exists():
            targets.append(local)
        for p in dict.fromkeys(targets):
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                with open(p, "a", encoding="utf-8") as f:
                    f.write(line)
            except Exception:
                pass
    except Exception:
        pass
```

## 2. Minimize `nuitka.bat` Round-Trips

Each VM test cycle requires running `nuitka.bat` and copying the exe to the VM:

- Instrument all active hypotheses in a single build rather than one at a time.
- Run a quick local import check (`python -c "import ..."`) and targeted unit tests before asking the user to build, so syntax/import errors never waste a VM build.
- Never silently swallow exceptions in instrumented paths—log `repr(exc)` and HRESULTs on failure branches.

## 3. Be Explicit About Reproduction & Artifacts

In reproduction steps:
1. State clearly whether the user can **replay an existing recording** or must **make a new recording** (required when a fix changes recording-time capture or analysis JSON).
2. Name the exact folders to copy back to this workspace:
   - `runs/<new_run_folder>` for replay logs (`debug-<id>.log`, `run.log`, `steps/*.log`).
   - `recordings/<new_recording_folder>` for recording/analysis logs (`debug-<id>.log`, `signals/*.json`, `analysis/*.json`).
3. After confirming the fix from VM logs, remove all debug instrumentation and remind the user to run `nuitka.bat` once more for a clean build.
