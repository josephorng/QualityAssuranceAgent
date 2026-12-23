"""CustomTkinter hub: runs from an opened script file or step-by-step when no file is set.

The implementation lives in ``src/hub/``.
"""

from __future__ import annotations

from src.hub.main_hub import MainHub, run_main_hub
from src.hub.state import _MODE_TAB_QUEUE, _MODE_TAB_SINGLE, _MODE_TAB_SMART

__all__ = ["MainHub", "_MODE_TAB_QUEUE", "_MODE_TAB_SINGLE", "_MODE_TAB_SMART", "run_main_hub"]

if __name__ == "__main__":
    run_main_hub()
