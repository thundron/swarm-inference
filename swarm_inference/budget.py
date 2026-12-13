"""Replay-budget arithmetic and session admission policies.

``choose_borrow_limit`` estimates a conservative batch size that keeps the
worst-case failover gap inside a budget. ``ReplayBudgetAdmission`` decides
whether a new session may be admitted under one of three policies:

* ``"budgeted"``: admit when the projected worst gap fits the budget.
* ``"static"``: hold ``reserved_slots`` back for protected sessions.
* ``"shared"``: admit up to ``max_slots`` with no replay accounting.

Estimates are local and conservative; they carry no network SLO guarantee.
"""

from __future__ import annotations

import math

__all__ = [
    "BORROW_SAFETY_FACTOR",
    "DEFAULT_MAX_BATCH",
    "POLICY_BUDGETED",
    "POLICY_STATIC",
    "POLICY_SHARED",
    "VALID_POLICIES",
    "choose_borrow_limit",
    "ReplayBudgetAdmission",
]

BORROW_SAFETY_FACTOR = 1.5
DEFAULT_MAX_BATCH = 32

POLICY_BUDGETED = "budgeted"
POLICY_STATIC = "static"
POLICY_SHARED = "shared"
VALID_POLICIES = frozenset({POLICY_BUDGETED, POLICY_STATIC, POLICY_SHARED})


def choose_borrow_limit(
    gap_budget: float,
    restore_bound: float,
    seconds_per_token: float,
    margin: float = 0.15,
    max_batch: int = DEFAULT_MAX_BATCH,
) -> int:
    """Return the largest borrow batch that fits the gap budget.

    The batch size ``n`` satisfies
    ``restore_bound + margin + 1.5 * seconds_per_token * n <= gap_budget``.

    Args:
        gap_budget: Maximum tolerated gap in seconds.
        restore_bound: Upper bound on restore time in seconds.
        seconds_per_token: Estimated decode cost per token in seconds.
        margin: Reserved safety margin in seconds.
        max_batch: Hard upper cap on the returned batch size.

    Returns:
        A batch size in ``[0, max_batch]``. Returns ``0`` for any non-finite
        input, negative restore bound or margin, or non-positive token cost.
    """
    values = (gap_budget, restore_bound, seconds_per_token, margin)
    if not all(math.isfinite(value) for value in values):
        return 0
    if restore_bound < 0 or seconds_per_token <= 0 or margin < 0:
        return 0
    headroom = gap_budget - restore_bound - margin
    fitted = math.floor(headroom / (BORROW_SAFETY_FACTOR * seconds_per_token))
    return max(0, min(max_batch, fitted))


def _require_finite(name: str, value: float) -> None:
    """Raise ValueError unless ``value`` is a finite real number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real number")
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


def _require_nonnegative(name: str, value: float) -> None:
    """Raise ValueError unless ``value`` is finite and non-negative."""
    _require_finite(name, value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative")


class ReplayBudgetAdmission:
    """Admission controller comparing budgeted, static and shared policies.

    Args:
        policy: One of ``VALID_POLICIES``.
        gap_budget_s: Maximum projected worst-case failover gap in seconds.
        safety_margin_s: Extra seconds added to the projected gap.
        backlog_multiplier: Multiplier applied to backlog plus restore time.
        max_slots: Total concurrent session slots.
        reserved_slots: Slots withheld from non-protected traffic under the
            ``"static"`` policy.

    Raises:
        ValueError: If any configuration value is invalid.
    """

    def __init__(
        self,
        *,
        policy: str = POLICY_BUDGETED,
        gap_budget_s: float = 2.0,
        safety_margin_s: float = 0.15,
        backlog_multiplier: float = 1.25,
        max_slots: int = 2,
        reserved_slots: int = 1,
    ) -> None:
        if policy not in VALID_POLICIES:
            raise ValueError(f"unknown policy: {policy!r}")
        _require_finite("gap_budget_s", gap_budget_s)
        if gap_budget_s <= 0:
            raise ValueError("gap_budget_s must be positive")
        _require_nonnegative("safety_margin_s", safety_margin_s)
        _require_finite("backlog_multiplier", backlog_multiplier)
        if backlog_multiplier <= 0:
            raise ValueError("backlog_multiplier must be positive")
        if isinstance(max_slots, bool) or not isinstance(max_slots, int) or max_slots < 1:
            raise ValueError("max_slots must be an integer >= 1")
        if (
            isinstance(reserved_slots, bool)
            or not isinstance(reserved_slots, int)
            or reserved_slots < 0
        ):
            raise ValueError("reserved_slots must be an integer >= 0")
        self.policy = policy
        self.gap_budget_s = float(gap_budget_s)
        self.safety_margin_s = float(safety_margin_s)
        self.backlog_multiplier = float(backlog_multiplier)
        self.max_slots = max_slots
        self.reserved_slots = reserved_slots

    def admit(
        self,
        *,
        active_sessions: int,
        replay_backlog_s: float,
        estimated_restore_s: float,
        estimated_decode_s: float,
        protected: bool = True,
    ) -> tuple[bool, str]:
        """Decide whether one more session may be admitted.

        Under ``"shared"`` and ``"static"``, unprotected requests are queued and
        never admitted directly. Under ``"budgeted"``, ``protected`` is not used
        for the decision.

        Returns:
            A ``(admitted, reason)`` tuple. Reasons are ``"admitted_shared"``,
            ``"admitted_static"``, ``"admitted_budgeted"``, ``"capacity_full"``,
            ``"static_reservation_full"``, ``"replay_budget_exceeded"`` or
            ``"queued_unprotected"``.

        Raises:
            ValueError: If a numeric input is non-finite or negative, or
                ``active_sessions`` is negative.
        """
        if isinstance(active_sessions, bool) or not isinstance(active_sessions, int):
            raise ValueError("active_sessions must be an integer")
        if active_sessions < 0:
            raise ValueError("active_sessions must be non-negative")
        _require_nonnegative("replay_backlog_s", replay_backlog_s)
        _require_nonnegative("estimated_restore_s", estimated_restore_s)
        _require_nonnegative("estimated_decode_s", estimated_decode_s)

        if self.policy == POLICY_SHARED:
            if not protected:
                return False, "queued_unprotected"
            if active_sessions < self.max_slots:
                return True, "admitted_shared"
            return False, "capacity_full"

        if self.policy == POLICY_STATIC:
            if not protected:
                return False, "queued_unprotected"
            limit = max(1, self.max_slots - self.reserved_slots)
            if active_sessions < limit:
                return True, "admitted_static"
            return False, "static_reservation_full"

        if active_sessions >= self.max_slots:
            return False, "capacity_full"
        projected = (
            (replay_backlog_s + estimated_restore_s) * self.backlog_multiplier
            + estimated_decode_s
            + self.safety_margin_s
        )
        if projected <= self.gap_budget_s:
            return True, "admitted_budgeted"
        return False, "replay_budget_exceeded"
