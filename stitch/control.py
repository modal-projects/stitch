"""The run's control service: the newest version, which engines may take traffic, the barrier."""

import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Clocks:
    """Static per run, in seconds."""

    # How long an engine may lag, catch up or miss the control service before it is given up.
    patience: float = 120
    # An open engine not heard from this long is gone.
    lease: float = 30
    # Without trainer activity or active engine work this long, the pool may scale to zero.
    idle: float = 1800

    @property
    def wait(self) -> float:
        """How long a call waits for news: a third of the lease, so a lost call is resent within it."""
        return self.lease / 3

    @property
    def barrier(self) -> float:
        """The longest a publish waits: a fresh service collects engines for a lease, then each open
        engine serves the version, falls silent past the lease or behind past the patience."""
        return self.lease + max(self.lease, self.patience)


class Refused(Exception):
    """A trainer call the run cannot take: from another start, or a version not built on the head."""


class Failed(Exception):
    """A version every open engine failed to apply."""


@dataclass
class _Engine:
    version: int
    heard: float
    open: bool = False
    busy: bool = False
    behind_since: float | None = None
    stats: dict | None = None


class ControlService:
    def __init__(
        self,
        clocks: Clocks,
        state: dict | None = None,
        on_state: Callable[[dict], None] | None = None,
    ):
        """The run's start and head are restored from `state` if given, else unknown until /start."""
        self.clocks = clocks
        self._on_state = on_state
        self.head: int | None = None
        self.publication: dict | None = None
        self.start_version: int | None = None
        self.start_id: str | None = None
        if state:
            self.start_version = state.get("start_version")
            self.start_id = state.get("start_id")
            self.head = state.get("head")
            self.publication = state.get("publication")
        self.engines: dict[str, _Engine] = {}
        self.ending: dict[str, str] = {}
        self.failed: dict[str, int] = {}
        self.started = self.trainer_heard = time.monotonic()
        self.condition = threading.Condition()

    def open(self, engine_id: str, version: int, start_id: str | None) -> dict:
        """Returns whether the engine may take traffic at `version`, the current head, or {"exit": why}."""
        with self.condition:
            self.condition.wait_for(lambda: self.head is not None, self.clocks.wait)
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            engine = self._heard(engine_id, version)
            if self.head is None:
                return {
                    "open": False,
                    "head": version,
                    "start_id": self.start_id,
                    "publication": None,
                }
            engine.open = version == self.head
            self.condition.notify_all()
            return {
                "open": engine.open,
                "head": self.head,
                "start_id": self.start_id,
                "publication": self.publication,
            }

    def next(
        self,
        engine_id: str,
        version: int,
        seen: int,
        start_id: str | None,
        busy: bool = False,
    ) -> dict:
        """Waits until the head advances past `seen` or the wait expires, or returns {"exit": why}."""
        with self.condition:
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            # Only an engine taking traffic calls next: it is open even after a control restart.
            engine = self._heard(engine_id, version)
            engine.open = True
            engine.busy = busy
            self.condition.notify_all()
            self.condition.wait_for(
                lambda: (
                    engine_id in self.ending
                    or (self.head is not None and self.head != seen)
                ),
                self.clocks.wait,
            )
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            return {
                "head": seen if self.head is None else self.head,
                "start_id": self.start_id,
                "publication": self.publication,
            }

    def served(self, engine_id: str, version: int, stats: dict, start_id: str) -> dict:
        """Records that the engine now serves `version` with sync `stats`, or returns {"exit": why}."""
        with self.condition:
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            engine = self._heard(engine_id, version)
            engine.open, engine.stats = True, stats
            self.condition.notify_all()
            return {}

    def fail(self, engine_id: str, version: int) -> None:
        """Records that the engine failed to apply `version` and is exiting."""
        with self.condition:
            engine = self.engines.pop(engine_id, None)
            if engine is not None and engine.open:
                self.failed[engine_id] = version
            self.ending[engine_id] = f"failed to apply version {version}"
            self.condition.notify_all()

    def leave(self, engine_id: str) -> None:
        """Removes a shutting-down engine so no barrier waits for it."""
        with self.condition:
            self.engines.pop(engine_id, None)
            self.ending[engine_id] = "it left"
            self.condition.notify_all()

    def start(self, version: int, publication: dict | None = None) -> dict:
        """Starts or resumes the run at `version`, retiring any engine ahead of it."""
        with self.condition:
            self.trainer_heard = time.monotonic()
            self.start_version, self.start_id = version, secrets.token_hex(8)
            self.publication = publication
            self._set_head(version)
            self._persist()
            for engine_id, engine in self.engines.items():
                if engine.version > version:
                    self.ending[engine_id] = f"the run resumed at {version}"
                    engine.open = False
            self.condition.notify_all()
            return {"start_id": self.start_id, **self._status()}

    def publish(
        self,
        version: int,
        base_version: int,
        start_version: int,
        start_id: str,
        publication: dict | None = None,
    ) -> dict:
        """Waits until every open engine serves `version` after `base_version`; returns their stats."""
        with self.condition:
            self.trainer_heard = time.monotonic()
            self._check_trainer(start_version, start_id, base_version)
            if version > self.head:
                if base_version != self.head:
                    raise Refused(
                        f"version {version} (base {base_version}) does not follow the run's {self.head}"
                    )
                self.publication = publication
                self._set_head(version)
                self._persist()
        return self._barrier(version, start_id)

    def status(
        self,
        start_version: int | None = None,
        start_id: str | None = None,
        head: int | None = None,
        publication: dict | None = None,
    ) -> dict:
        with self.condition:
            self.trainer_heard = time.monotonic()
            if start_id is not None:
                self._check_trainer(start_version, start_id, head, publication)
            return self._status()

    def is_idle(self) -> bool:
        """True only when the trainer has been quiet past `clocks.idle` and no serving engine is busy."""
        with self.condition:
            if time.monotonic() - self.trainer_heard <= self.clocks.idle:
                return False
            return not any(engine.busy for engine in self._serving().values())

    def _check_trainer(
        self,
        start_version: int | None,
        start_id: str,
        head: int | None,
        publication: dict | None = None,
    ) -> None:
        changed = False
        if self.start_id is None:
            self.start_version, self.start_id = start_version, start_id
            changed = True
        elif (start_version, start_id) != (self.start_version, self.start_id):
            raise Refused("the call is from another start than the run's")
        if self.head is None and head is not None:
            self.publication = publication
            self._set_head(head)
            changed = True
        if changed:
            self._persist()

    def _persist(self) -> None:
        if self._on_state is not None:
            self._on_state(
                {
                    "start_version": self.start_version,
                    "start_id": self.start_id,
                    "head": self.head,
                    "publication": self.publication,
                }
            )

    def _barrier(self, version: int, start_id: str) -> dict:
        started = time.monotonic()
        with self.condition:
            self._wait_to_know_engines()
            expected = set(self._serving())
            expected |= {i for i, failed in self.failed.items() if failed == version}
            while True:
                if self.start_id != start_id:
                    raise Refused("the call is from another start than the run's")
                self._sweep()
                serving = self._serving()
                if all(engine.version >= version for engine in serving.values()):
                    break
                self.condition.wait(1.0)
            if (
                expected
                and not serving
                and all(self.failed.get(i) == version for i in expected)
            ):
                raise Failed(f"every open engine failed to apply version {version}")
            return {
                "version": version,
                "seconds": time.monotonic() - started,
                "engines": {
                    i: {"version": e.version, "stats": e.stats}
                    for i, e in serving.items()
                },
            }

    def _wait_to_know_engines(self) -> None:
        # Every open engine calls once a lease: only a service up that long knows all of them.
        while (left := self.started + self.clocks.lease - time.monotonic()) > 0:
            self.condition.wait(left)

    def _serving(self) -> dict[str, _Engine]:
        now = time.monotonic()
        return {
            i: e
            for i, e in self.engines.items()
            if e.open and now - e.heard <= self.clocks.lease
        }

    def _heard(self, engine_id: str, version: int) -> _Engine:
        now = time.monotonic()
        engine = self.engines.setdefault(engine_id, _Engine(version, now))
        # A call sent before a later one may arrive after it; an engine's version only grows.
        engine.version, engine.heard = max(engine.version, version), now
        if self.head is None or version >= self.head:
            engine.behind_since = None
        elif engine.behind_since is None:
            engine.behind_since = now
        return engine

    def _set_head(self, version: int) -> None:
        self.head, now = version, time.monotonic()
        for engine in self.engines.values():
            if engine.version < version and engine.behind_since is None:
                engine.behind_since = now
        self.condition.notify_all()

    def _exit_reason(
        self, engine_id: str, version: int, start_id: str | None
    ) -> str | None:
        if engine_id in self.ending:
            return self.ending.pop(engine_id)
        if (
            self.start_version is not None
            and version > self.start_version
            and start_id != self.start_id
        ):
            return f"at {version} from before the run's start at {self.start_version}"
        return None

    def _end(self, engine_id: str, reason: str) -> dict:
        self.engines.pop(engine_id, None)
        self.condition.notify_all()
        return {"exit": reason}

    def _sweep(self) -> None:
        now = time.monotonic()
        for engine_id, engine in list(self.engines.items()):
            silent = now - engine.heard
            if silent > (self.clocks.lease if engine.open else self.clocks.patience):
                del self.engines[engine_id]
            elif (
                engine.open
                and engine.behind_since is not None
                and now - engine.behind_since > self.clocks.patience
            ):
                self.ending[engine_id] = (
                    f"not at version {self.head} within {self.clocks.patience} s"
                )
                engine.open = False
                self.condition.notify_all()

    def _status(self) -> dict:
        self._sweep()
        return {
            "head": self.head,
            "serving": Counter(e.version for e in self._serving().values()),
            "catching_up": sum(not e.open for e in self.engines.values()),
        }
