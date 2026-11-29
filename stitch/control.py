"""The run's control service: the newest version, multi-LoRA adapters, which engines may take traffic, and barriers."""

import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

ADAPTER_MODES = ("snapshot", "in_place")
_MAX_ADAPTER_HINTS = 1024


def _adapter_path_matches(hint_path: str, err_path: str) -> bool:
    """Whether an engine-reported relative adapter error key matches a published hint path."""
    hint = hint_path.strip("/")
    err = err_path.strip("/")
    if not err:
        return False
    return hint == err or hint.endswith(f"/{err}")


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
    """A version every open engine failed to apply, or an adapter rejected by serving engines."""


@dataclass
class _Engine:
    version: int
    heard: float
    open: bool = False
    busy: bool = False
    behind_since: float | None = None
    stats: dict | None = None
    load: dict | None = None
    adapters_seq: int = 0
    adapters_id: str | None = None
    adapters_behind_since: float | None = None
    gpu: str | None = None


class ControlService:
    def __init__(
        self,
        clocks: Clocks,
        state: dict | None = None,
        on_state: Callable[[dict], None] | None = None,
    ):
        """The run's start, head, and adapter mode are restored from `state` if given, else unknown until /start."""
        self.clocks = clocks
        self._on_state = on_state
        self.head: int | None = None
        self.publication: dict | None = None
        self.start_version: int | None = None
        self.start_id: str | None = None
        self.adapters_mode: str | None = None
        if state:
            self.start_version = state.get("start_version")
            self.start_id = state.get("start_id")
            self.head = state.get("head")
            self.publication = state.get("publication")
            self.adapters_mode = state.get("adapters_mode")
        # Unique per Control instance so engines do a full Volume scan after a Control restart.
        self.adapters_id: str = secrets.token_hex(8)
        self.adapters_seq: int = 0
        self._adapter_hints: list[tuple[int, str]] = []
        self._adapter_errors: dict[int, dict[str, str]] = {}
        self.engines: dict[str, _Engine] = {}
        self.ending: dict[str, str] = {}
        self.failed: dict[str, int] = {}
        self.started = self.trainer_heard = time.monotonic()
        self.condition = threading.Condition()

    def open(
        self,
        engine_id: str,
        version: int,
        start_id: str | None,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        """Returns whether the engine may take traffic at `version` and adapters state, or {"exit": why}."""
        with self.condition:
            self.condition.wait_for(lambda: self.head is not None, self.clocks.wait)
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            engine = self._heard(
                engine_id,
                version,
                adapters_seq=adapters_seq,
                adapters_id=adapters_id,
                gpu=gpu,
            )
            if self.head is None:
                return {
                    "open": False,
                    "head": version,
                    "start_id": self.start_id,
                    "publication": None,
                    **self._adapters_reply(adapters_seq, adapters_id),
                }
            adapters_ready = self.adapters_mode is None or (
                adapters_id == self.adapters_id and adapters_seq == self.adapters_seq
            )
            engine.open = version == self.head and adapters_ready
            self.condition.notify_all()
            return {
                "open": engine.open,
                "head": self.head,
                "start_id": self.start_id,
                "publication": self.publication,
                **self._adapters_reply(adapters_seq, adapters_id),
            }

    def next(
        self,
        engine_id: str,
        version: int,
        seen: int,
        start_id: str | None,
        busy: bool = False,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        adapters_seen: int | None = None,
        adapters_seen_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        """Waits until head or adapters advance past what the engine has seen, or returns {"exit": why}."""
        seen_seq = adapters_seq if adapters_seen is None else adapters_seen
        seen_id = adapters_id if adapters_seen_id is None else adapters_seen_id
        with self.condition:
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            # Only an engine taking traffic calls next: it is open even after a control restart.
            engine = self._heard(
                engine_id,
                version,
                adapters_seq=adapters_seq,
                adapters_id=adapters_id,
                gpu=gpu,
            )
            engine.open = True
            engine.busy = busy
            self.condition.notify_all()
            self.condition.wait_for(
                lambda: (
                    engine_id in self.ending
                    or (self.head is not None and self.head != seen)
                    or self._adapters_behind(seen_seq, seen_id)
                ),
                self.clocks.wait,
            )
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            return {
                "head": seen if self.head is None else self.head,
                "start_id": self.start_id,
                "publication": self.publication,
                **self._adapters_reply(seen_seq, seen_id),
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

    def adapters_synced(
        self,
        engine_id: str,
        seq: int,
        adapters_id: str,
        start_id: str | None,
        errors: dict[str, str] | None = None,
    ) -> dict:
        """Records that the engine synced adapters up to `(adapters_id, seq)`; per-adapter errors never kill the engine."""
        with self.condition:
            engine = self.engines.get(engine_id)
            version = -1 if engine is None else engine.version
            if reason := self._exit_reason(engine_id, version, start_id):
                return self._end(engine_id, reason)
            prev_seq = (
                engine.adapters_seq
                if engine is not None and engine.adapters_id == adapters_id
                else 0
            )
            engine = self._heard(
                engine_id, version, adapters_seq=seq, adapters_id=adapters_id
            )
            if errors and adapters_id == self.adapters_id and seq > 0:
                window = [
                    (h_seq, h_path)
                    for h_seq, h_path in self._adapter_hints
                    if prev_seq < h_seq <= seq
                ]
                for err_path, msg in errors.items():
                    entry = f"{err_path}: {msg}"
                    for h_seq, h_path in window:
                        if _adapter_path_matches(h_path, err_path):
                            by_engine = self._adapter_errors.setdefault(h_seq, {})
                            existing = by_engine.get(engine_id)
                            by_engine[engine_id] = (
                                entry if existing is None else f"{existing}; {entry}"
                            )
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

    def report_load(self, engine_id: str, load: dict) -> None:
        with self.condition:
            if (engine := self.engines.get(engine_id)) is not None:
                engine.load = load

    def serving(self) -> int:
        with self.condition:
            return len(self._serving())

    def load(self) -> dict | None:
        """Summed running, queued, and slots across serving engines that have reported load."""
        with self.condition:
            loads = [
                engine.load
                for engine in self._serving().values()
                if engine.load is not None
            ]
            if not loads:
                return None
            return {
                key: sum(load[key] for load in loads)
                for key in ("running", "queued", "slots")
            }

    def leave(self, engine_id: str) -> None:
        """Removes a shutting-down engine so no barrier waits for it."""
        with self.condition:
            self.engines.pop(engine_id, None)
            self.ending[engine_id] = "it left"
            self.condition.notify_all()

    def start(self, version: int, publication: dict | None = None) -> dict:
        """Starts or resumes the run at `version`, retiring any engine ahead of it.

        For `kind="adapters"` pools, `/start` is idempotent on matching `(version, mode)`
        and refuses any attempt to switch `kind`, `mode`, or `version` once started.
        """
        incoming_kind = (
            publication.get("kind") if isinstance(publication, dict) else None
        )
        incoming_mode: str | None = None
        if incoming_kind == "adapters":
            incoming_mode = publication.get("mode", "snapshot")
            if incoming_mode not in ADAPTER_MODES:
                raise Refused(
                    f"adapter mode {incoming_mode!r} is not one of {ADAPTER_MODES}"
                )
        with self.condition:
            active_adapters = self.adapters_mode is not None or (
                isinstance(self.publication, dict)
                and self.publication.get("kind") == "adapters"
            )
            if self.start_id is not None and (
                active_adapters or incoming_kind == "adapters"
            ):
                if active_adapters and incoming_kind == "adapters":
                    active_mode = self.adapters_mode or (
                        self.publication.get("mode", "snapshot")
                        if isinstance(self.publication, dict)
                        else None
                    )
                    if incoming_mode != active_mode:
                        raise Refused(
                            f"pool is already started in adapters mode {active_mode!r} "
                            f"at version {self.start_version}; cannot switch to mode {incoming_mode!r}"
                        )
                    if version != self.start_version:
                        raise Refused(
                            f"pool is already started in adapters mode {active_mode!r} "
                            f"at version {self.start_version}; cannot restart at version {version}"
                        )
                    self.trainer_heard = time.monotonic()
                    return {"start_id": self.start_id, **self._status()}
                if active_adapters:
                    active_mode = self.adapters_mode or (
                        self.publication.get("mode", "snapshot")
                        if isinstance(self.publication, dict)
                        else None
                    )
                    raise Refused(
                        f"pool is already started in adapters mode {active_mode!r} "
                        f"at version {self.start_version}; cannot restart with kind {incoming_kind!r}"
                    )
                active_kind = (
                    self.publication.get("kind")
                    if isinstance(self.publication, dict)
                    else None
                )
                raise Refused(
                    f"pool is already started with kind {active_kind!r} "
                    f"at version {self.start_version}; cannot switch to adapters mode {incoming_mode!r}"
                )

            self.trainer_heard = time.monotonic()
            self.start_version, self.start_id = version, secrets.token_hex(8)
            self.publication = publication
            if incoming_mode is not None:
                self.adapters_mode = incoming_mode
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

    def publish_adapter(
        self,
        path: str,
        mode: str,
        withdrawn: bool,
        start_version: int,
        start_id: str,
    ) -> dict:
        """Waits until every open engine has applied the adapter change at `path` under trainer-owned `mode`."""
        if mode not in ADAPTER_MODES:
            raise Refused(f"adapter mode {mode!r} is not one of {ADAPTER_MODES}")
        with self.condition:
            self.trainer_heard = time.monotonic()
            self._check_trainer(start_version, start_id, start_version)
            if self.adapters_mode is None:
                self.adapters_mode = mode
                self._persist()
            elif self.adapters_mode != mode:
                raise Refused(
                    f"adapter mode {mode!r} does not match the run's {self.adapters_mode!r}"
                )
            self.adapters_seq += 1
            seq = self.adapters_seq
            self._adapter_hints.append((seq, path))
            if len(self._adapter_hints) > _MAX_ADAPTER_HINTS:
                self._adapter_hints = self._adapter_hints[-_MAX_ADAPTER_HINTS:]
                oldest = self._adapter_hints[0][0]
                for stale_seq in [s for s in self._adapter_errors if s < oldest]:
                    del self._adapter_errors[stale_seq]
            now = time.monotonic()
            for engine in self.engines.values():
                if (
                    engine.adapters_id != self.adapters_id or engine.adapters_seq < seq
                ) and engine.adapters_behind_since is None:
                    engine.adapters_behind_since = now
            self.condition.notify_all()
        return self._adapters_barrier(seq, path, withdrawn, start_id)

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
            if isinstance(publication, dict) and publication.get("kind") == "adapters":
                mode = publication.get("mode", "snapshot")
                if mode in ADAPTER_MODES:
                    self.adapters_mode = mode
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
                    "adapters_mode": self.adapters_mode,
                }
            )

    def _adapters_behind(self, adapters_seq: int, adapters_id: str | None) -> bool:
        if self.adapters_mode is None:
            return False
        return adapters_id != self.adapters_id or adapters_seq < self.adapters_seq

    def _adapters_reply(self, adapters_seq: int, adapters_id: str | None) -> dict:
        if self.adapters_mode is None:
            return {
                "adapters_seq": 0,
                "adapters_id": self.adapters_id,
                "adapters_mode": None,
                "adapter_hints": [],
            }
        hints: list[str] | None
        if adapters_id != self.adapters_id:
            hints = None
        elif adapters_seq >= self.adapters_seq:
            hints = []
        elif self._adapter_hints and adapters_seq + 1 < self._adapter_hints[0][0]:
            hints = None
        else:
            # Preserve order while deduplicating repeated hints for the same path.
            hints = list(
                dict.fromkeys(
                    path for seq, path in self._adapter_hints if seq > adapters_seq
                )
            )
        return {
            "adapters_seq": self.adapters_seq,
            "adapters_id": self.adapters_id,
            "adapters_mode": self.adapters_mode,
            "adapter_hints": hints,
        }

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

    def _adapters_barrier(
        self, seq: int, path: str, withdrawn: bool, start_id: str
    ) -> dict:
        started = time.monotonic()
        with self.condition:
            self._wait_to_know_engines()
            while True:
                if self.start_id != start_id:
                    raise Refused("the call is from another start than the run's")
                self._sweep()
                serving = self._serving()
                if all(
                    engine.adapters_id == self.adapters_id
                    and engine.adapters_seq >= seq
                    for engine in serving.values()
                ):
                    break
                self.condition.wait(0.2)
            errors = self._adapter_errors.pop(seq, None)
            if errors:
                detail = "; ".join(f"{eid}: {msg}" for eid, msg in errors.items())
                raise Failed(f"adapter {path} rejected: {detail}")
            return {
                "seq": seq,
                "path": path,
                "withdrawn": withdrawn,
                "seconds": time.monotonic() - started,
                "engines": len(serving),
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

    def _heard(
        self,
        engine_id: str,
        version: int,
        *,
        adapters_seq: int | None = None,
        adapters_id: str | None = None,
        gpu: str | None = None,
    ) -> _Engine:
        now = time.monotonic()
        engine = self.engines.setdefault(engine_id, _Engine(version, now))
        # A call sent before a later one may arrive after it; an engine's version only grows.
        engine.version, engine.heard = max(engine.version, version), now
        if gpu is not None:
            engine.gpu = gpu
        if self.head is None or version >= self.head:
            engine.behind_since = None
        elif engine.behind_since is None:
            engine.behind_since = now
        if adapters_id is not None and adapters_seq is not None:
            if engine.adapters_id != adapters_id:
                advanced = adapters_id == self.adapters_id
                engine.adapters_id, engine.adapters_seq = adapters_id, adapters_seq
            else:
                advanced = adapters_seq > engine.adapters_seq
                engine.adapters_seq = max(engine.adapters_seq, adapters_seq)
            if not self._adapters_behind(engine.adapters_seq, engine.adapters_id):
                engine.adapters_behind_since = None
            elif engine.adapters_behind_since is None or advanced:
                engine.adapters_behind_since = now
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
            elif (
                engine.open
                and engine.adapters_behind_since is not None
                and now - engine.adapters_behind_since > self.clocks.patience
            ):
                self.ending[engine_id] = (
                    f"not at adapter seq {self.adapters_seq} within {self.clocks.patience} s"
                )
                engine.open = False
                self.condition.notify_all()

    def _status(self) -> dict:
        self._sweep()
        serving = self._serving()
        engines = [
            {
                "id": engine_id,
                "state": "serving" if engine_id in serving else "catching_up",
                "gpu": engine.gpu,
                "busy": engine.busy,
                "version": engine.version,
                "adapters_seq": engine.adapters_seq,
            }
            for engine_id, engine in sorted(self.engines.items())
        ]
        return {
            "head": self.head,
            "serving": Counter(e.version for e in serving.values()),
            "catching_up": sum(not e.open for e in self.engines.values()),
            "gpus": dict(Counter(e.gpu for e in serving.values() if e.gpu is not None)),
            "adapters_seq": self.adapters_seq,
            "adapters_mode": self.adapters_mode,
            "mode": self.adapters_mode,
            "engines": engines,
        }
