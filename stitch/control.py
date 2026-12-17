"""The run's control service: the newest version, multi-LoRA adapters, which engines may take traffic, and barriers."""

import secrets
import threading
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

_MAX_ADAPTER_HINTS = 1024


def _check_optional_nonempty(name: str, value: str | None) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise Refused(f"{name} must be a non-empty string")
    return value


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
        """The run's start, head, and adapter state are restored from `state` if given, else unknown until /start."""
        self.clocks = clocks
        self._on_state = on_state
        self.head: int | None = None
        self.publication: dict | None = None
        self.start_version: int | None = None
        self.start_id: str | None = None
        self.adapters_active: bool = False
        self.inflight_adapters: dict[str, dict[str, str]] = {}
        self.snapshots: set[str] = set()
        if state:
            self.start_version = state.get("start_version")
            self.start_id = state.get("start_id")
            self.head = state.get("head")
            self.publication = state.get("publication")
            self.adapters_active = bool(state.get("adapters_active", False))
            raw_inflight = state.get("inflight_adapters")
            if isinstance(raw_inflight, dict):
                self.inflight_adapters = {
                    k: dict(v)
                    for k, v in raw_inflight.items()
                    if isinstance(v, dict)
                }
            raw_snapshots = state.get("snapshots")
            if isinstance(raw_snapshots, list):
                self.snapshots = {s for s in raw_snapshots if isinstance(s, str) and s}
        # Unique per Control instance so engines do a full sync after a Control restart.
        self.adapters_id: str = secrets.token_hex(8)
        self.adapters_seq: int = 0
        self._adapter_hints: list[tuple[int, dict]] = []
        self._adapter_errors: dict[int, dict[str, str]] = {}
        self._inflight_seq: dict[str, int] = {}
        self._snapshot_seq: dict[str, int] = {}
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
            adapters_ready = (not self.adapters_active) or (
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
                    (h_seq, hint)
                    for h_seq, hint in self._adapter_hints
                    if prev_seq < h_seq <= seq
                ]
                for err_key, msg in errors.items():
                    entry = f"{err_key}: {msg}"
                    for h_seq, hint in window:
                        matched = (
                            hint["lora_name"] == err_key
                            if hint["lora_name"] is not None
                            else (
                                hint["path"] is not None
                                and _adapter_path_matches(hint["path"], err_key)
                            )
                        )
                        if matched:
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

        For `kind="adapters"` pools, `/start` is idempotent on matching `(version, kind="adapters")`
        and refuses any attempt to switch `kind` or `version` once started.
        """
        incoming_kind = (
            publication.get("kind") if isinstance(publication, dict) else None
        )
        with self.condition:
            active_adapters = self.adapters_active or (
                isinstance(self.publication, dict)
                and self.publication.get("kind") == "adapters"
            )
            if self.start_id is not None and (
                active_adapters or incoming_kind == "adapters"
            ):
                if active_adapters and incoming_kind == "adapters":
                    if version != self.start_version:
                        raise Refused(
                            f"pool is already started for adapters "
                            f"at version {self.start_version}; cannot restart at version {version}"
                        )
                    self.trainer_heard = time.monotonic()
                    return {"start_id": self.start_id, **self._status()}
                if active_adapters:
                    raise Refused(
                        f"pool is already started for adapters "
                        f"at version {self.start_version}; cannot restart with kind {incoming_kind!r}"
                    )
                active_kind = (
                    self.publication.get("kind")
                    if isinstance(self.publication, dict)
                    else None
                )
                raise Refused(
                    f"pool is already started with kind {active_kind!r} "
                    f"at version {self.start_version}; cannot switch to adapters"
                )

            prev_pub = self.publication
            new_start_id = secrets.token_hex(8)
            new_adapters_active = self.adapters_active or incoming_kind == "adapters"
            self._persist(
                self._state_snapshot(
                    start_version=version,
                    start_id=new_start_id,
                    head=version,
                    publication=publication,
                    adapters_active=new_adapters_active,
                )
            )
            self.trainer_heard = time.monotonic()
            self.start_version, self.start_id = version, new_start_id
            self.publication = publication
            self.adapters_active = new_adapters_active
            self._set_head(version)
            for engine_id, engine in self.engines.items():
                if engine.version > version or (
                    engine.version >= 0
                    and prev_pub != publication
                    and (incoming_kind != "lora" or engine.version == version)
                ):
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
                self._persist(
                    self._state_snapshot(head=version, publication=publication)
                )
                self.publication = publication
                self._set_head(version)
        return self._barrier(version, start_id)

    def publish_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        weight_version: str | None = None,
        withdrawn: bool = False,
        start_version: int = -1,
        start_id: str = "",
    ) -> dict:
        """Waits until every open engine has applied an inflight or snapshot adapter change."""
        path = _check_optional_nonempty("path", path)
        lora_name = _check_optional_nonempty("lora_name", lora_name)
        weight_version = _check_optional_nonempty("weight_version", weight_version)
        if not isinstance(start_id, str) or not start_id:
            raise Refused("start_id is required")
        if not withdrawn:
            if path is None:
                raise Refused("path is required when withdrawn is False")
            if lora_name is not None and weight_version is None:
                raise Refused("weight_version is required when lora_name is set")
        else:
            if lora_name is None and path is None:
                raise Refused(
                    "at least one of lora_name or path is required when withdrawn is True"
                )

        hint = {
            "path": path,
            "lora_name": lora_name,
            "weight_version": weight_version,
            "withdrawn": withdrawn,
        }
        prev_inflight: dict[str, str] | None = None
        prev_snapshot_present = False
        with self.condition:
            self.trainer_heard = time.monotonic()
            self._check_trainer(start_version, start_id, start_version)
            if not self.adapters_active:
                if self.publication is not None and not (
                    isinstance(self.publication, dict)
                    and self.publication.get("kind") == "adapters"
                ):
                    raise Refused("pool is not started for adapters")
            next_inflight = {k: dict(v) for k, v in self.inflight_adapters.items()}
            next_snapshots = set(self.snapshots)
            if lora_name is not None:
                if withdrawn:
                    prev_inflight = next_inflight.pop(lora_name, None)
                else:
                    prev_inflight = next_inflight.get(lora_name)
                    next_inflight[lora_name] = {
                        "path": path,
                        "weight_version": weight_version,
                    }
            elif path is not None:
                prev_snapshot_present = path in next_snapshots
                if withdrawn:
                    next_snapshots.discard(path)
                else:
                    next_snapshots.add(path)
            self._persist(
                self._state_snapshot(
                    adapters_active=True,
                    inflight_adapters=next_inflight,
                    snapshots=sorted(next_snapshots),
                )
            )
            self.adapters_active = True
            self.inflight_adapters = next_inflight
            self.snapshots = next_snapshots
            seq = self._append_adapter_hint(hint)
            if lora_name is not None:
                self._inflight_seq[lora_name] = seq
            elif path is not None:
                self._snapshot_seq[path] = seq
            self._mark_adapters_behind(seq)
            self.condition.notify_all()
        return self._adapters_barrier(
            seq,
            hint,
            start_id,
            prev_inflight=prev_inflight,
            prev_snapshot_present=prev_snapshot_present,
        )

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
                self.adapters_active = True
            self._set_head(head)
            changed = True
        if changed:
            self._persist()

    def _state_snapshot(self, **overrides) -> dict:
        state = {
            "start_version": self.start_version,
            "start_id": self.start_id,
            "head": self.head,
            "publication": self.publication,
            "adapters_active": self.adapters_active,
            "inflight_adapters": {
                k: dict(v) for k, v in self.inflight_adapters.items()
            },
            "snapshots": sorted(self.snapshots),
        }
        state.update(overrides)
        return state

    def _persist(self, snapshot: dict | None = None) -> None:
        if self._on_state is not None:
            self._on_state(self._state_snapshot() if snapshot is None else snapshot)

    def _append_adapter_hint(self, hint: dict) -> int:
        self.adapters_seq += 1
        seq = self.adapters_seq
        self._adapter_hints.append((seq, hint))
        if len(self._adapter_hints) > _MAX_ADAPTER_HINTS:
            self._adapter_hints = self._adapter_hints[-_MAX_ADAPTER_HINTS:]
            oldest = self._adapter_hints[0][0]
            for stale_seq in [s for s in self._adapter_errors if s < oldest]:
                del self._adapter_errors[stale_seq]
        return seq

    def _mark_adapters_behind(self, seq: int) -> None:
        now = time.monotonic()
        for engine in self.engines.values():
            if (
                engine.adapters_id != self.adapters_id or engine.adapters_seq < seq
            ) and engine.adapters_behind_since is None:
                engine.adapters_behind_since = now

    def _adapters_behind(self, adapters_seq: int, adapters_id: str | None) -> bool:
        if not self.adapters_active:
            return False
        return adapters_id != self.adapters_id or adapters_seq < self.adapters_seq

    def _adapters_reply(self, adapters_seq: int, adapters_id: str | None) -> dict:
        if not self.adapters_active:
            return {
                "adapters_active": False,
                "adapters_seq": 0,
                "adapters_id": self.adapters_id,
                "adapter_hints": [],
            }
        hints: list[dict] | None
        if adapters_id != self.adapters_id:
            hints = None
        elif adapters_seq >= self.adapters_seq:
            hints = []
        elif self._adapter_hints and adapters_seq + 1 < self._adapter_hints[0][0]:
            hints = None
        else:
            # Preserve order while keeping only the latest hint per inflight adapter or snapshot path.
            deduped: dict[tuple[str, str], dict] = {}
            for seq, hint in self._adapter_hints:
                if seq <= adapters_seq:
                    continue
                key = (
                    ("inflight", hint["lora_name"])
                    if hint["lora_name"] is not None
                    else ("snapshot", hint["path"] or "")
                )
                deduped.pop(key, None)
                deduped[key] = dict(hint)
            hints = list(deduped.values())
        reply: dict = {
            "adapters_active": True,
            "adapters_seq": self.adapters_seq,
            "adapters_id": self.adapters_id,
            "adapter_hints": hints,
        }
        if hints is None:
            reply["inflight_adapters"] = {
                k: dict(v) for k, v in self.inflight_adapters.items()
            }
            reply["snapshots"] = sorted(self.snapshots)
        return reply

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
        self,
        seq: int,
        hint: dict,
        start_id: str,
        *,
        prev_inflight: dict[str, str] | None = None,
        prev_snapshot_present: bool = False,
    ) -> dict:
        started = time.monotonic()
        path = hint["path"]
        lora_name = hint["lora_name"]
        weight_version = hint["weight_version"]
        withdrawn = hint["withdrawn"]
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
                rollback_hint: dict | None = None
                if (
                    lora_name is not None
                    and not withdrawn
                    and self._inflight_seq.get(lora_name) == seq
                ):
                    if prev_inflight is None:
                        self.inflight_adapters.pop(lora_name, None)
                        rollback_hint = {
                            "path": None,
                            "lora_name": lora_name,
                            "weight_version": None,
                            "withdrawn": True,
                        }
                    else:
                        self.inflight_adapters[lora_name] = prev_inflight
                        rollback_hint = {
                            "path": prev_inflight["path"],
                            "lora_name": lora_name,
                            "weight_version": prev_inflight["weight_version"],
                            "withdrawn": False,
                        }
                    self._persist()
                    rb_seq = self._append_adapter_hint(rollback_hint)
                    self._inflight_seq[lora_name] = rb_seq
                    self._mark_adapters_behind(rb_seq)
                    self.condition.notify_all()
                elif (
                    lora_name is None
                    and path is not None
                    and not withdrawn
                    and self._snapshot_seq.get(path) == seq
                ):
                    if not prev_snapshot_present:
                        self.snapshots.discard(path)
                        rollback_hint = {
                            "path": path,
                            "lora_name": None,
                            "weight_version": None,
                            "withdrawn": True,
                        }
                    self._persist()
                    if rollback_hint is not None:
                        rb_seq = self._append_adapter_hint(rollback_hint)
                        self._snapshot_seq[path] = rb_seq
                        self._mark_adapters_behind(rb_seq)
                        self.condition.notify_all()
                label = lora_name or path
                detail = "; ".join(f"{eid}: {msg}" for eid, msg in errors.items())
                raise Failed(f"adapter {label} rejected: {detail}")
            return {
                "seq": seq,
                "path": path,
                "lora_name": lora_name,
                "weight_version": weight_version,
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
            and start_id != self.start_id
            and (
                version > self.start_version
                or (
                    version >= 0
                    and self.publication is not None
                    and (
                        self.publication.get("kind") != "lora"
                        or version == self.start_version
                    )
                )
            )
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
            "adapters_active": self.adapters_active,
            "adapters_seq": self.adapters_seq,
            "inflight_adapters": {
                k: dict(v) for k, v in self.inflight_adapters.items()
            },
            "engines": engines,
        }
