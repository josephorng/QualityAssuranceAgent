"""Patch a module-level name across a package that was split into submodules."""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import ModuleType
from typing import Any
from unittest import mock

import pytest


def _holders(package: ModuleType, name: str) -> list[ModuleType]:
    modules = [package]
    for info in pkgutil.iter_modules(getattr(package, "__path__", [])):
        modules.append(importlib.import_module(f"{package.__name__}.{info.name}"))
    holders = [m for m in modules if hasattr(m, name)]
    if not holders:
        raise AttributeError(f"{package.__name__} has no attribute {name!r}")
    return holders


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
    for module in _holders(package, name):
        monkeypatch.setattr(module, name, value)


@contextmanager
def patch_package(target: str, *args: Any, **kwargs: Any) -> Iterator[Any]:
    """Like ``mock.patch("pkg.name", ...)``, installing the same mock in every submodule."""
    module_path, name = target.rsplit(".", 1)
    package = importlib.import_module(module_path)
    holders = _holders(package, name)
    with mock.patch(target, *args, **kwargs) as patched, ExitStack() as stack:
        for module in holders:
            if module is not package:
                stack.enter_context(mock.patch.object(module, name, patched))
        yield patched
