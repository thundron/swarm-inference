"""Rolling qualification of a follower replica.

A follower is qualified to take over only while it shows durable acknowledgment
progress. Connectivity alone never renews qualification.

* ``check_qualification`` decides whether observed catch-up is fast enough to
  meet a failover budget, using a deliberately pessimistic cost proxy.
* ``monitor_rolling_qualification`` replays a causal trace of arrivals and acks
  and reports state transitions over time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

__all__ = [
    "MIN_LAG_SAMPLES",
    "MIN_ACK_EVENTS",
    "SOURCE_TOKENS",
    "STATE_QUALIFIED",
    "STATE_RECOVERY_ONLY",
    "STATE_UNVERIFIED",
    "check_qualification",
    "monitor_rolling_qualification",
]

MIN_LAG_SAMPLES = 16
MIN_ACK_EVENTS = 3
SOURCE_TOKENS = 64
ACK_BASELINE_POSITION = 15
ESTIMATE_WINDOW = 16
ACK_COST_WINDOW = 3

STATE_QUALIFIED = "qualified"
STATE_RECOVERY_ONLY = "recovery_only"
STATE_UNVERIFIED = "unverified"

# Event kinds, ordered so that at equal timestamps acks are applied before the
# arrival and tick bookkeeping that follows them.
_EVENT_ACK = 0
_EVENT_ARRIVAL = 1
_EVENT_TICK = 2


def check_qualification(
    initial_lag: int,
    lags: list[int],
    intervals: list[float],
    ack_events: list[tuple[float, int]],
    budget: float,
) -> tuple[bool, float | None]:
    """Decide whether observed catch-up qualifies for a failover budget.

    The estimate is ``(high + 1) * worst_recent_ack_cost + 2 * worst_interval``,
    where ``high`` is the worst recent lag. The cost is the observed time per
    acknowledged position. It intentionally includes batching, client overhead
    and compute, so it is not a bound on detection or network time.

    Args:
        initial_lag: Lag observed when the follower started.
        lags: Per-arrival lag samples.
        intervals: Per-arrival inter-arrival times in seconds.
        ack_events: Monotonic ``(time_s, acknowledged_position)`` pairs.
        budget: Failover budget in seconds.

    Returns:
        ``(ok, estimate)``. ``estimate`` is ``None`` until enough samples exist.

    Raises:
        ValueError: If acknowledgment positions or times are not monotonic.
    """
    if len(lags) < MIN_LAG_SAMPLES or len(ack_events) < MIN_ACK_EVENTS or not intervals:
        return False, None

    previous_time = 0.0
    previous_position = ACK_BASELINE_POSITION
    costs: list[float] = []
    for event_time, position in ack_events:
        if position <= previous_position:
            raise ValueError("nonmonotonic ack")
        if event_time < previous_time:
            raise ValueError("nonmonotonic ack time")
        costs.append((event_time - previous_time) / (position - previous_position))
        previous_time, previous_position = event_time, position

    high = max(lags[-ESTIMATE_WINDOW:])
    worst_cost = max(costs[-ACK_COST_WINDOW:])
    worst_interval = max(intervals[-ESTIMATE_WINDOW:])
    estimate = (high + 1) * worst_cost + 2 * worst_interval
    ok = high <= initial_lag / 2 and estimate <= budget
    return ok, estimate


def monitor_rolling_qualification(
    row: dict[str, Any],
    *,
    budget: float = 2.0,
    tick: float = 0.05,
    mute: float | None = None,
) -> dict[str, Any]:
    """Replay a causal trace and track qualification state over time.

    Qualification is granted after two consecutive durable acks that pass the
    check. It is revoked when no ack has arrived for ``budget / 4`` seconds or
    when the check stops passing. Only ack events renew qualification.

    Args:
        row: Trace with keys ``initial_lag`` (int), ``intervals`` (list of
            float), ``ack_events`` (list of ``(time_s, position)``) and ``mode``.
            A ``mode`` of ``"idle"`` never leaves ``recovery_only``.
        budget: Failover budget in seconds; must be positive.
        tick: Sampling period for silence detection; must be positive.
        mute: When given, acks after this time are dropped to simulate silence.

    Returns:
        A dict with ``state`` (final state), ``qualified_fraction`` (share of
        time spent qualified) and ``transitions`` (list of ``{"t", "state",
        "lag"}`` dicts).

    Raises:
        ValueError: If ``budget`` or ``tick`` is not positive, or an ack does
            not advance the confirmed position.
    """
    if not budget > 0 or not tick > 0:
        raise ValueError("budget and tick must be positive")

    initial_lag = int(row["initial_lag"])
    intervals = [float(value) for value in row["intervals"]]
    mode = row["mode"]
    duration = sum(intervals)

    source = SOURCE_TOKENS
    confirmed = source - initial_lag
    last_time = 0.0
    arrivals: list[float] = []
    acks: list[tuple[float, int]] = []
    lags: list[int] = []
    spent = 0.0
    ready = False
    streak = 0
    transitions: list[dict[str, Any]] = []

    events: list[tuple[float, int, int | None]] = []
    cursor = 0.0
    for interval in intervals:
        cursor += interval
        events.append((cursor, _EVENT_ARRIVAL, None))
    for event_time, position in row["ack_events"]:
        if event_time <= duration and (mute is None or event_time <= mute):
            events.append((event_time, _EVENT_ACK, position))
    tick_count = int(duration / tick) + 1
    for index in range(tick_count):
        events.append((index * tick, _EVENT_TICK, None))
    events.append((duration, _EVENT_TICK, None))
    events.sort(key=lambda event: (event[0], event[1]))

    state = STATE_UNVERIFIED if mode != "idle" else STATE_RECOVERY_ONLY
    for now, kind, position in events:
        if ready:
            spent += now - last_time
        last_time = now

        if kind == _EVENT_ACK:
            if position is None or position <= confirmed:
                raise ValueError("ack must advance")
            confirmed = position
            acks.append((now, position))
        elif kind == _EVENT_ARRIVAL:
            source += 1
            arrivals.append(intervals[len(arrivals)])
            lags.append(source - confirmed)

        previous_state = state
        if mode == "idle":
            continue

        ok, estimate = check_qualification(initial_lag, lags, arrivals, acks, budget)
        # Pause the offer after a quarter budget without durable progress.
        stale = bool(acks) and now - acks[-1][0] >= budget / 4
        if stale or not ok:
            streak = 0
            ready = False
        elif kind == _EVENT_ACK:
            streak += 1
            ready = ready or streak >= 2

        if ready:
            state = STATE_QUALIFIED
        elif stale or estimate is not None:
            state = STATE_RECOVERY_ONLY
        else:
            state = STATE_UNVERIFIED
        if previous_state != state:
            transitions.append({"t": now, "state": state, "lag": source - confirmed})

    qualified_fraction = spent / duration if duration > 0 else 0.0
    return {
        "state": state,
        "qualified_fraction": qualified_fraction,
        "transitions": transitions,
    }
