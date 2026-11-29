from pathlib import Path

import pytest

from stitch.engine import EngineContainer


class _FakeEngine:
    def __init__(self, *, fail_on: int | None = None, is_busy: bool = False):
        self.version = -1
        self.started = False
        self.warmed = False
        self.watched = False
        self.stopped = False
        self.aborted = False
        self.is_busy = is_busy
        self.fail_on = fail_on
        self.sync_calls: list[tuple[Path, dict, int]] = []

    def start(self) -> None:
        self.started = True

    def warm_up(self) -> None:
        self.warmed = True

    def watch(self) -> None:
        self.watched = True

    def sync(self, versions: Path, publication: dict, version: int) -> dict:
        self.sync_calls.append((versions, publication, version))
        if self.fail_on == version:
            raise RuntimeError("boom")
        self.version = version
        return {"publications": 1, "apply_s": 0.01}

    def busy(self) -> bool:
        return self.is_busy

    def abort_all(self) -> None:
        self.aborted = True

    def stop(self) -> None:
        self.stopped = True


class _FakeControl:
    def __init__(self, open_replies: list[dict], next_replies: list[dict] | None = None):
        self.open_replies = list(open_replies)
        self.next_replies = list(next_replies or [])
        self.served_calls: list[tuple[int, dict, str]] = []
        self.failed_versions: list[int] = []
        self.next_busy_flags: list[bool] = []
        self.left = False

    def open(self, version: int, start_id: str | None) -> dict:
        return self.open_replies.pop(0)

    def next(
        self, version: int, seen: int, start_id: str | None, busy: bool = False
    ) -> dict:
        self.next_busy_flags.append(busy)
        return self.next_replies.pop(0)

    def served(self, version: int, stats: dict, start_id: str) -> dict:
        self.served_calls.append((version, stats, start_id))
        return {}

    def fail(self, version: int) -> None:
        self.failed_versions.append(version)

    def leave(self) -> None:
        self.left = True


def test_open_reloads_volume_and_delegates_opaque_publication(tmp_path):
    pub = {"opaque_key": "value"}
    engine = _FakeEngine()
    control = _FakeControl(
        [
            {"open": False, "head": 2, "start_id": "s1", "publication": pub},
            {"open": True, "head": 2, "start_id": "s1", "publication": pub},
        ]
    )
    reloads = []
    container = EngineContainer(engine, control, tmp_path, lambda: reloads.append(1))
    container.open()

    assert len(reloads) == 1
    assert engine.sync_calls == [(tmp_path, pub, 2)]
    assert container.applied == (2, "s1")


def test_failed_sync_reports_fail_to_control(tmp_path):
    engine = _FakeEngine(fail_on=1)
    control = _FakeControl(
        [{"open": False, "head": 1, "start_id": "s1", "publication": {"k": 1}}]
    )
    container = EngineContainer(engine, control, tmp_path, lambda: None)
    with pytest.raises(RuntimeError, match="version 1: boom"):
        container.open()
    assert control.failed_versions == [1]


def test_exit_signal_from_control_raises(tmp_path):
    engine = _FakeEngine()
    control = _FakeControl([{"exit": "resumed"}])
    container = EngineContainer(engine, control, tmp_path, lambda: None)
    with pytest.raises(RuntimeError, match="resumed"):
        container.open()


def test_listen_propagates_busy_and_wakes_follow(tmp_path):
    engine = _FakeEngine(is_busy=True)
    engine.version = 0
    pub1 = {"manifest": "m1"}
    control = _FakeControl(
        [],
        next_replies=[
            {"head": 1, "start_id": "s1", "publication": pub1},
            {"exit": "done"},
        ],
    )
    container = EngineContainer(engine, control, tmp_path, lambda: None)
    container.applied = (0, "s1")
    container.head = 0

    with pytest.raises(RuntimeError, match="done"):
        container.listen()
    assert control.next_busy_flags == [True, True]
    assert container.head == 1 and container.publication == pub1
