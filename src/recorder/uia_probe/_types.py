"""Walk budget and result dataclasses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeVar

from src.recorder.uia_probe._constants import (
    _DEFAULT_WALK_MAX_HITS,
    _DEFAULT_WALK_MAX_NODES,
    _DEFAULT_WALK_MAX_SECONDS,
    _DEFAULT_WALK_MAX_CHILDREN_PER_PARENT,
)


@dataclass(frozen=True)
class WalkBudgets:
    """Concurrent stop limits for the budgeted ControlView walk (first trip wins)."""

    max_hits: int = _DEFAULT_WALK_MAX_HITS
    max_nodes: int = _DEFAULT_WALK_MAX_NODES
    max_seconds: float = _DEFAULT_WALK_MAX_SECONDS
    max_children_per_parent: int = _DEFAULT_WALK_MAX_CHILDREN_PER_PARENT


# Weak-EFP point-child drill (Search CoreInput → tile). Fits inside EFP timeout.
_EFP_POINT_CHILD_LIST_CAP = 8


def _efp_point_child_budgets() -> WalkBudgets:
    return WalkBudgets(
        max_hits=24,
        max_nodes=200,
        max_seconds=1.5,
        max_children_per_parent=40,
    )


@dataclass(frozen=True)
class WalkResult:
    """Outcome counters for a budgeted walk (hits may be partial when truncated)."""

    hits: int
    nodes: int
    elapsed_s: float
    truncated: bool
    stop_reason: str


_TNode = TypeVar("_TNode")
