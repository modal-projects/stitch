import json
import os
import urllib.error
from pathlib import Path

import pytest

from stitch.engine import AdapterStage, EngineContainer
from stitch.sglang import SGLangError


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
        self.lora_updates: list[tuple[str, str, str]] = []
        self.lora_unloads: list[str] = []
        self.reject_lora: dict[str, Exception] = {}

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

    def update_lora(self, lora_name: str, lora_path: str, weight_version: str) -> dict:
        if lora_name in self.reject_lora:
            raise self.reject_lora[lora_name]
        self.lora_updates.append((lora_name, lora_path, weight_version))
        return {"success": True}

    def unload_lora(self, lora_name: str) -> dict:
        self.lora_unloads.append(lora_name)
        return {"success": True}

    def busy(self) -> bool:
        return self.is_busy

    def abort_all(self) -> None:
        self.aborted = True

    def stop(self) -> None:
        self.stopped = True


class _FakeControl:
    def __init__(
        self, open_replies: list[dict], next_replies: list[dict] | None = None
    ):
        self.open_replies = list(open_replies)
        self.next_replies = list(next_replies or [])
        self.served_calls: list[tuple[int, dict, str]] = []
        self.adapter_synced_calls: list[tuple[int, str, str | None, dict | None]] = []
        self.failed_versions: list[int] = []
        self.next_busy_flags: list[bool] = []
        self.next_seen: list[tuple[int, int | None, str | None]] = []
        self.open_gpus: list[str | None] = []
        self.next_gpus: list[str | None] = []
        self.left = False

    def open(
        self,
        version: int,
        start_id: str | None,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        self.open_gpus.append(gpu)
        return self.open_replies.pop(0)

    def next(
        self,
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
        self.next_busy_flags.append(busy)
        self.next_seen.append((adapters_seq, adapters_seen, adapters_seen_id))
        self.next_gpus.append(gpu)
        return self.next_replies.pop(0)

    def served(self, version: int, stats: dict, start_id: str) -> dict:
        self.served_calls.append((version, stats, start_id))
        return {}

    def adapters_synced(
        self,
        seq: int,
        adapters_id: str,
        start_id: str | None,
        errors: dict[str, str] | None = None,
    ) -> dict:
        self.adapter_synced_calls.append((seq, adapters_id, start_id, errors))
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


def _write_in_place_adapter(
    vol_root: Path, model: str, commit: str, version: int
) -> Path:
    sw = vol_root / model / "sampler_weights"
    d = sw / f".latest.{commit}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text('{"r": 8}')
    (d / "version.json").write_text(json.dumps({"version": version}))
    tmp = sw / f".staging-{commit}"
    tmp.symlink_to(d.name)
    os.replace(tmp, sw / "latest")
    return sw / "latest"


def test_adapter_stage_in_place_sync_replace_delete_and_fault_isolation(tmp_path):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    reloads = []
    stage = AdapterStage(local_root, vol_root, lambda: reloads.append(1))
    engine = _FakeEngine()

    _write_in_place_adapter(vol_root, "m1", "c1", 1)
    _write_in_place_adapter(vol_root, "bad", "c1", 1)
    engine.reject_lora["bad/sampler_weights/latest"] = SGLangError(
        "rank too large", status=400
    )

    # Full scan applies healthy m1 and isolates HTTP 4xx rejection on bad without raising.
    errors = stage.sync(None, "in_place", engine)
    assert errors == {"bad/sampler_weights/latest": "rank too large"}
    assert len(reloads) == 1
    assert engine.lora_updates == [
        (
            "m1/sampler_weights/latest",
            str(local_root / "m1/sampler_weights/.latest.c1"),
            "1",
        )
    ]
    assert (local_root / "m1/sampler_weights/.latest.c1").is_dir()

    # Deleting an adapter that was never registered (bad) does not call unload_lora.
    (vol_root / "bad/sampler_weights/latest").unlink()
    assert (
        stage.sync([str(local_root / "bad/sampler_weights/latest")], "in_place", engine)
        == {}
    )
    assert engine.lora_unloads == []

    # Update m1 to v2 stages new dir and removes replaced local dir c1.
    _write_in_place_adapter(vol_root, "m1", "c2", 2)
    errors = stage.sync(
        [str(local_root / "m1/sampler_weights/latest")], "in_place", engine
    )
    assert errors == {}
    assert (local_root / "m1/sampler_weights/.latest.c2").is_dir()
    assert not (local_root / "m1/sampler_weights/.latest.c1").exists()

    # Deleting m1 on Volume unloads it and cleans up local dir c2.
    (vol_root / "m1/sampler_weights/latest").unlink()
    errors = stage.sync(
        [str(local_root / "m1/sampler_weights/latest")], "in_place", engine
    )
    assert errors == {}
    assert engine.lora_unloads == ["m1/sampler_weights/latest"]
    assert not (local_root / "m1/sampler_weights/.latest.c2").exists()

    # Unreachable SGLang (URLError) or HTTP 5xx still propagates so dead/broken containers exit.
    _write_in_place_adapter(vol_root, "m2", "c1", 1)
    engine.reject_lora["m2/sampler_weights/latest"] = urllib.error.URLError("refused")
    with pytest.raises(urllib.error.URLError):
        stage.sync([str(local_root / "m2/sampler_weights/latest")], "in_place", engine)
    engine.reject_lora["m2/sampler_weights/latest"] = SGLangError(
        "CUDA error", status=500
    )
    with pytest.raises(SGLangError, match="CUDA error"):
        stage.sync([str(local_root / "m2/sampler_weights/latest")], "in_place", engine)


def test_follow_commits_adapters_seq_only_after_adapters_synced_returns(tmp_path):
    engine = _FakeEngine()
    observed_in_rpc: list[tuple[int, str | None]] = []

    class _CheckingControl(_FakeControl):
        def adapters_synced(
            self,
            seq: int,
            adapters_id: str,
            start_id: str | None,
            errors: dict[str, str] | None = None,
        ) -> dict:
            observed_in_rpc.append((container.adapters_seq, container.adapters_id))
            super().adapters_synced(seq, adapters_id, start_id, errors=errors)
            # Stop follow() cleanly after verifying the commit happens after adapters_synced returns.
            if seq == 2:
                return {"exit": "done"}
            return {}

    control = _CheckingControl([])
    container = EngineContainer(engine, control, tmp_path, lambda: None)
    container.applied = (-1, "s1")
    container.head = -1
    container.adapters_mode = "in_place"
    container.adapters_id = "aid1"
    container.adapters_seq = 0
    container.target_adapters_id = "aid1"
    container.target_adapters_seq = 1
    container._pending_hints = ["/adapters/m1/sampler_weights/latest"]

    # Run two iterations of follow(): seq=1 commits after adapters_synced, then seq=2 exits.
    orig = control.adapters_synced

    def _on_synced(seq, aid, sid, errors=None):
        reply = orig(seq, aid, sid, errors=errors)
        if seq == 1:
            with container.newer:
                container.target_adapters_seq = 2
                container._pending_hints = ["/adapters/m2/sampler_weights/latest"]
                container.newer.notify_all()
        return reply

    control.adapters_synced = _on_synced

    with pytest.raises(RuntimeError, match="done"):
        container.follow()

    # While seq=1 RPC was in flight, container still exposed seq=0; while seq=2 RPC was in flight, seq=1.
    assert observed_in_rpc == [(0, "aid1"), (1, "aid1")]


def test_engine_container_forwards_gpu_on_open_and_listen(tmp_path):
    engine = _FakeEngine()
    control = _FakeControl(
        open_replies=[
            {"open": True, "head": -1, "start_id": "s1", "publication": None}
        ],
        next_replies=[{"exit": "done"}],
    )
    container = EngineContainer(
        engine,
        control,
        tmp_path,
        lambda: None,
        gpu="NVIDIA B300 SXM6 AC",
    )
    container.open()
    assert control.open_gpus == ["NVIDIA B300 SXM6 AC"]
    with pytest.raises(RuntimeError, match="done"):
        container.listen()
    assert control.next_gpus == ["NVIDIA B300 SXM6 AC"]
