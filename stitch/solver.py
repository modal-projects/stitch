"""Auto mode: sizes engines to match trainer demand, judging each move once its effect is in."""

import logging
import math
import threading
from collections import deque
from typing import NamedTuple

logger = logging.getLogger(__name__)

# Spare output headroom above trainer demand; default lag until the rollout reports its own group lifetime;
# averaging window and minimum valid measurement span for per-engine output.
HEADROOM = 0.1
LAG, WINDOW, MEASURED = 900, 900, 600
# The trainer is starving when it waited at least this share of its recent steps.
SHORT = 0.05
# A 1-minute load report counts as held from this many seconds of holding off (filters sub-second scheduling jitter).
HELD = 1.0
# Minimum share of promised output (or added engine fill) for an add to hold, and demand-change band for undone moves.
SIGNIFICANT = 0.25
# Only add engines when existing engines are at least this filled over the observation window.
ADD_FILL_MIN = 0.70
# When the trainer still waits under a rollout cap/staleness bound, require this held share before shrinking surplus GPUs.
HELD_SHRINK_SHARE = 0.50


class Step(NamedTuple):
    at: float
    seconds: float
    waited: float
    consumed: int


class Minute(NamedTuple):
    at: float
    produced: int
    held: float


class Load(NamedTuple):
    at: float
    filled: float


class Move(NamedTuple):
    kind: str
    before: int
    output: float
    served_at: float | None = None


class Decision(NamedTuple):
    engines: int
    reason: str
    capacity: int | None


class Solver:
    def __init__(self, minimum: int, maximum: int | None, count: int | None):
        """`count`: active engine count to steer from, or None for shadow mode (log only)."""
        self.minimum, self.maximum, self.count = minimum, maximum, count
        self.steps: deque[Step] = deque(maxlen=3)
        self.minutes: deque[Minute] = deque(maxlen=240)
        self.loads: deque[Load] = deque(maxlen=240)
        self.lag = LAG
        self.serving: int | None = None
        self.serving_since = -math.inf
        self.initial_boot = True
        self.first_produced: float | None = None
        # Groups per second one engine puts out, last measured while limited only by engines.
        self.per_engine: float | None = None
        self.move: Move | None = None
        self.undone: dict[tuple[str, int], float] = {}
        self.decision: Decision | None = None
        self.lock = threading.Lock()

    def observe_step(
        self, now: float, seconds: float, waited: float, consumed: int
    ) -> None:
        with self.lock:
            self.steps.append(Step(now, seconds, waited, consumed))

    def observe_load(
        self,
        now: float,
        produced: int,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> None:
        """`produced`: cumulative groups since rollout start; `held`: seconds held since last report; `lifetime`: p90 group span."""
        with self.lock:
            if self.minutes and produced < self.minutes[-1].produced:
                # The rollout restarted and counts from zero again.
                self.minutes.clear()
                self.first_produced = None
                self.per_engine = None
            if self.first_produced is None and produced > 0:
                self.first_produced = now
            self.minutes.append(Minute(now, produced, held))
            if lifetime:
                self.lag = lifetime

    def decide(self, now: float, serving: int, load: dict | None) -> Decision:
        """`load`: summed running, queued, and slots across serving engines."""
        with self.lock:
            if serving != self.serving:
                if self.serving is not None and self.serving > 0:
                    self.initial_boot = False
                self.serving, self.serving_since = serving, now
                if self.move is not None:
                    self.move = self.move._replace(served_at=None)
            if load and load["slots"] and serving:
                self.loads.append(
                    Load(
                        now, (load["running"] + load["queued"]) * serving / load["slots"]
                    )
                )
            self._measure(now)
            count = serving if self.count is None else self.count
            if self.count is not None and self.move is not None and serving == count:
                reason = self._follow_move(now, self.move)
                target = self.count
            else:
                target, reason = self._solve(now, serving, count)
            decision = Decision(target, reason, load["slots"] if load else None)
            previous, self.decision = self.decision, decision
            if previous is None or previous[:2] != decision[:2]:
                prefix = "shadow: " if self.count is None else ""
                logger.info("%sengines %d -> %d: %s", prefix, count, target, reason)
            return decision

    def _base_since(self) -> float:
        """Earliest timestamp whose output/steps belong to the current serving pool."""
        if self.initial_boot:
            return (
                max(self.serving_since, self.first_produced)
                if self.first_produced is not None
                else math.inf
            )
        return self.serving_since + self.lag

    def _measure(self, now: float) -> None:
        if not self.serving:
            return
        base_since = self._base_since()
        if not math.isfinite(base_since):
            return
        since = max(base_since, self._last_held() + self.lag)
        start = max(since, now - WINDOW)
        if (
            now - start >= MEASURED
            and (output := self._output(start, now)) is not None
            and output > 0
        ):
            self.per_engine = output / self.serving

    def _solve(self, now: float, serving: int, count: int) -> tuple[int, str]:
        demand = self._demand()
        if demand is None:
            return count, "no training step yet"
        step_since = (
            self.serving_since if self.initial_boot else self.serving_since + self.lag
        )
        waited = self._waited(step_since)
        if waited is None:
            return count, "no training step on the serving engines yet"

        held_window = max(self.lag, WINDOW)
        held = self._held(now - held_window)
        settled_for_shrink = (now - self.serving_since) >= self.lag + MEASURED

        # Unified held-based shrink: when the rollout is held by buffer/cap/staleness over a settled window,
        # surplus engines above filled * (1 + HEADROOM) cannot be used even if per_engine was never measured
        # (over-provisioned start) or the trainer still waits (flag/staleness cap).
        if held and settled_for_shrink and (filled := self._filled(now - WINDOW)) is not None:
            fill_needed = filled * (1 + HEADROOM)
            if waited < SHORT:
                output_needed = (
                    demand * (1 + HEADROOM) / self.per_engine
                    if self.per_engine
                    else math.inf
                )
                allow_held_shrink = min(output_needed, fill_needed) <= count - 1
            else:
                allow_held_shrink = (
                    self._held_share(now - held_window) >= HELD_SHRINK_SHARE
                    and fill_needed <= count - 1
                )
            if allow_held_shrink:
                target = max(self.minimum, math.ceil(fill_needed))
                if self.maximum is not None and target > self.maximum:
                    target = self.maximum
                reason = (
                    f"the trainer waited {waited:.0%} of its last steps and takes {demand:.3g} groups/s; "
                    f"the rollout held off admitting; the requests on the engines fill {filled:.2f}"
                )
                if target == self.minimum and fill_needed < self.minimum:
                    reason = f"{reason}; at the minimum"
                if serving != count:
                    reason = f"{reason}; {serving} of {count} engines serve"
                if target < count and target <= serving:
                    if self.count is None:
                        return target, reason
                    if (
                        undone := self.undone.get(("shrink", count))
                    ) is not None and _close(demand, undone):
                        return count, f"{reason}; the shrink from {count} was undone"
                    output = (
                        self._output(max(self._base_since(), now - WINDOW), now) or 0.0
                    )
                    self.count, self.move = target, Move("shrink", count, output)
                    return target, reason

        if self.per_engine is None:
            return count, "no output measured from the serving engines yet"

        needed = demand * (1 + HEADROOM) / self.per_engine
        reason = (
            f"the trainer waited {waited:.0%} of its last steps and takes {demand:.3g} groups/s, "
            f"an engine puts out {self.per_engine:.3g}/s: {needed:.2f} needed"
        )
        if waited >= SHORT and held:
            return (
                count,
                f"{reason}; the rollout held off admitting, so more engines would not be used",
            )
        if waited >= SHORT:
            if (
                serving == count
                and (filled := self._filled(now - held_window)) is not None
                and filled < ADD_FILL_MIN * serving
            ):
                return (
                    count,
                    f"{reason}; the requests on the engines fill only {filled:.2f} of {serving}",
                )
            kind, target = "add", math.ceil(needed)
        elif held:
            # Ahead of the trainer the rollout held off: shed surplus engines, keeping what requests fill.
            kind, target = "shrink", math.ceil(needed)
            reason = f"{reason}; the rollout held off admitting"
            if (
                needed <= count - 1
                and (filled := self._filled(now - WINDOW) or 0.0) * (1 + HEADROOM)
                > target
            ):
                target = math.ceil(filled * (1 + HEADROOM))
                reason = f"{reason}; the requests on the engines fill {filled:.2f}"
        else:
            return count, reason

        if target < self.minimum:
            target, reason = self.minimum, f"{reason}; at the minimum"
        if self.maximum is not None and target > self.maximum:
            target, reason = self.maximum, f"{reason}; at the maximum"
        if serving != count:
            reason = f"{reason}; {serving} of {count} engines serve"
        if kind == "add":
            ready = target > count and serving == count
        else:
            # Only a surplus of at least one engine goes: any less is the band between two counts.
            ready = needed <= count - 1 and target < count and target <= serving
        if not ready:
            return count, reason
        if self.count is None:
            return target, reason
        if (undone := self.undone.get((kind, count))) is not None and _close(
            demand, undone
        ):
            return count, f"{reason}; the {kind} from {count} was undone"
        output = self._output(max(self._base_since(), now - WINDOW), now) or 0.0
        self.count, self.move = target, Move(kind, count, output)
        return target, reason

    def _follow_move(self, now: float, move: Move) -> str:
        if move.served_at is None:
            self.move = move = move._replace(served_at=now)
        if move.kind == "undo":
            self.move = None
            return f"back at {self.count}"
        start = (move.served_at or now) + self.lag
        if now - start < MEASURED:
            return f"checking the {move.kind} from {move.before}"
        self.move = None
        output, demand = self._output(start, now) or 0.0, self._demand() or 0.0
        if move.kind == "add":
            if self._held(start):
                return "the add held: the rollout got ahead and held off admitting"
            promised = (self.count - move.before) * move.output / move.before
            filled = self._filled(start) or 0.0
            # Keep an add when either output rose meaningfully or requests filled the added slots
            # (prevents heavy-tail variance from falsely undoing small adds like 5 -> 6).
            used_new = filled >= move.before + SIGNIFICANT * (self.count - move.before)
            outcome = f"output rose {output - move.output:.3g}/s of {promised:.3g}/s promised"
            return (
                outcome
                if output - move.output >= SIGNIFICANT * promised or used_new
                else self._undo(move, outcome)
            )
        if self._held(start):
            return "the shrink held: the rollout still held off admitting"
        outcome = f"output {output:.3g}/s against the trainer's {demand:.3g}/s"
        return (
            f"the shrink held: {outcome}"
            if output >= demand
            else self._undo(move, outcome)
        )

    def _undo(self, move: Move, outcome: str) -> str:
        self.undone[(move.kind, move.before)] = self._demand() or 0.0
        self.count, self.move = move.before, Move("undo", self.count, 0.0)
        return f"undone: {outcome}"

    def _demand(self) -> float | None:
        """Groups the trainer takes per second it does not wait."""
        training = sum(step.seconds - step.waited for step in self.steps)
        return sum(step.consumed for step in self.steps) / training if training > 0 else None

    def _waited(self, since: float) -> float | None:
        """Share of recent steps begun since `since` that the trainer waited for groups."""
        steps = [step for step in self.steps if step.at - step.seconds >= since]
        seconds = sum(step.seconds for step in steps)
        return sum(step.waited for step in steps) / seconds if seconds else None

    def _held(self, since: float) -> bool:
        return any(minute.held >= HELD for minute in self.minutes if minute.at >= since)

    def _held_share(self, since: float) -> float:
        reports = [minute for minute in self.minutes if minute.at >= since]
        if len(reports) < 5:
            return 0.0
        return sum(1 for minute in reports if minute.held >= HELD) / len(reports)

    def _last_held(self) -> float:
        return max(
            (minute.at for minute in self.minutes if minute.held >= HELD),
            default=-math.inf,
        )

    def _filled(self, since: float) -> float | None:
        """Engines filled by running and queued requests, averaged from `since`."""
        filled = [load.filled for load in self.loads if load.at >= since]
        return sum(filled) / len(filled) if filled else None

    def _output(self, since: float, now: float) -> float | None:
        """Groups produced per second from `since`, at most WINDOW back."""
        reports = [
            minute for minute in self.minutes if minute.at >= max(since, now - WINDOW)
        ]
        if len(reports) < 2:
            return None
        first, last = reports[0], reports[-1]
        dt = last.at - first.at
        return (last.produced - first.produced) / dt if dt > 0 else None


def _close(value: float, seen: float) -> bool:
    return abs(value - seen) < SIGNIFICANT * seen
