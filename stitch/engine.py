"""Stitch's engine container lifecycle: keeps one engine at the version the control service names."""

import contextlib
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import modal

from stitch.control import Clocks

logger = logging.getLogger(__name__)


class Engine(Protocol):
    """What Stitch needs from an inference engine. `version` is -1 before the run's first sync."""

    version: int

    def start(self) -> None: ...

    def warm_up(self) -> None: ...

    def watch(self) -> None:
        """From here on, the engine exiting or failing its health checks ends the container."""

    def sync(self, versions: Path, publication: dict, version: int) -> dict:
        """Brings the engine up to `publication` under `versions` and labels its weights `version`.

        Must close every opened publication file before returning so a Modal Volume can reload.
        """

    def busy(self) -> bool:
        """Whether the engine currently has running or queued inference requests."""

    def abort_all(self) -> None: ...

    def stop(self) -> None: ...


class ControlClient:
    """The control service as one engine calls it: retries transient errors up to `clocks.patience`."""

    def __init__(self, service: "modal.cls.Obj", engine_id: str, clocks: Clocks):
        self.service, self.engine_id, self.clocks = service, engine_id, clocks

    def open(self, version: int, start_id: str | None) -> dict:
        return self._call(self.service.open, version, start_id)

    def next(
        self,
        version: int,
        seen: int,
        start_id: str | None,
        busy: bool = False,
    ) -> dict:
        return self._call(self.service.next, version, seen, start_id, busy)

    def served(self, version: int, stats: dict, start_id: str) -> dict:
        return self._call(self.service.served, version, stats, start_id)

    def fail(self, version: int) -> None:
        self._call(self.service.fail, version)

    def leave(self) -> None:
        # Not waited on: a shutting-down container does not wait on the control service.
        self.service.leave.spawn(self.engine_id)

    def _call(self, method, *args):
        deadline = time.monotonic() + self.clocks.patience
        while True:
            try:
                # No cancel on timeout: cancelling a non-async input shuts the control container down.
                return method.spawn(self.engine_id, *args).get(
                    timeout=2 * self.clocks.wait
                )
            except modal.exception.ClientClosed:
                raise
            except (TimeoutError, modal.exception.Error):
                if time.monotonic() > deadline:
                    raise
                logger.warning(
                    "the control service did not answer, calling again", exc_info=True
                )
                time.sleep(2)


class EngineContainer:
    """One engine's container loop: opens at the head, then follows every subsequent version."""

    def __init__(
        self,
        engine: Engine,
        control: ControlClient,
        versions: Path,
        reload: Callable[[], None],
    ):
        self.engine, self.control, self.versions = engine, control, versions
        self.reload = reload
        self.head = engine.version
        self.publication: dict | None = None
        self.start_id: str | None = None
        self.applied: tuple[int, str | None] = (engine.version, None)
        self.view_head: int | None = None
        self.newer = threading.Condition()
        self.exiting = False

    def enter(self) -> None:
        """For @modal.enter: Modal routes traffic to the container only once this returns."""
        self.engine.start()
        self.engine.warm_up()
        self.open()
        self.engine.watch()
        for loop in (self.listen, self.follow):
            threading.Thread(
                target=self._run_or_exit, args=(loop,), daemon=True
            ).start()

    def exit(self) -> None:
        self.exiting = True
        with contextlib.suppress(Exception):
            self.control.leave()
        self.engine.stop()

    def open(self) -> None:
        """Catches up to the head until the control service opens this engine for traffic."""
        while True:
            reply = _raise_on_exit(self.control.open(*self.applied))
            self.start_id = reply["start_id"] or self.start_id
            self.head, self.publication = reply["head"], reply["publication"]
            if reply["open"]:
                return
            if self.head > self.engine.version:
                self._catch_up()

    def listen(self) -> None:
        """Keeps one heartbeat call open to the control service, also while applying; wakes `follow`."""
        while True:
            version, start_id = self.applied
            busy = False
            with contextlib.suppress(Exception):
                busy = self.engine.busy()
            reply = _raise_on_exit(
                self.control.next(version, self.head, start_id, busy=busy)
            )
            with self.newer:
                self.head, self.publication = reply["head"], reply["publication"]
                self.start_id = reply["start_id"] or self.start_id
                self.newer.notify_all()

    def follow(self) -> None:
        """Applies publications whenever `head` advances and reports the new version served."""
        while True:
            with self.newer:
                self.newer.wait_for(lambda: self.head > self.engine.version)
            version, stats = self._catch_up()
            _raise_on_exit(self.control.served(version, stats, self.applied[1]))

    def _run_or_exit(self, loop: Callable[[], None]) -> None:
        try:
            loop()
        except BaseException:
            if self.exiting:
                return
            logger.exception("this engine cannot follow the run")
            with contextlib.suppress(Exception):
                self.engine.abort_all()
            from autoinference_utils.endpoint import terminate_container

            terminate_container()

    def _catch_up(self) -> tuple[int, dict]:
        start_id, head, publication = self.start_id, self.head, self.publication
        if publication is None:
            raise RuntimeError(f"the run's version {head} names no publication")
        # Reload only when a new start or newer version needs a fresh Volume view.
        reload_s = 0.0
        if (
            start_id != self.applied[1]
            or self.view_head is None
            or head > self.view_head
        ):
            t0 = time.monotonic()
            self.reload()
            reload_s = time.monotonic() - t0
            self.view_head = head
        try:
            stats = self.engine.sync(self.versions, publication, head)
        except Exception as error:
            if not self.exiting:
                with contextlib.suppress(Exception):
                    self.control.fail(head)
            raise RuntimeError(f"version {head}: {error}") from error
        stats = {**stats, "volume_reload_s": reload_s}
        self.applied = (head, start_id)
        logger.info("version %d: %s", head, stats)
        return head, stats


def _raise_on_exit(reply: dict) -> dict:
    if "exit" in reply:
        raise RuntimeError(f"the control service ended this engine: {reply['exit']}")
    return reply
