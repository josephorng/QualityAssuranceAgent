"""Patch a module-level name across a package that was split into submodules."""

from __future__ import annotations

import importlib
import pkgutil
from types import ModuleType
from typing import Any

import pytest


def patch_package_global(
    monkeypatch: pytest.MonkeyPatch, target: str | ModuleType, *args: Any
) -> None:
    """Like ``monkeypatch.setattr``, but also reaches every submodule of a package.

    Call as ``patch_package_global(monkeypatch, "pkg.name", value)`` or
    ``patch_package_global(monkeypatch, pkg, "name", value)``. Each submodule
    looks names up in its own globals, so the value is set on the package and
    on every submodule that has the name.
    """
    if isinstance(target, str):
        (value,) = args
        module_path, name = target.rsplit(".", 1)
        package = importlib.import_module(module_path)
    else:
        package = target
        name, value = args
    modules = [package]
    for info in pkgutil.iter_modules(getattr(package, "__path__", [])):
        modules.append(importlib.import_module(f"{package.__name__}.{info.name}"))
    holders = [m for m in modules if hasattr(m, name)]
    if not holders:
        raise AttributeError(f"{package.__name__} has no attribute {name!r}")
    for module in holders:
        monkeypatch.setattr(module, name, value)
