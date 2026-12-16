import os
import stat
import threading
import urllib.error
from pathlib import Path

import pytest

from stitch.control import Clocks, ControlService
from stitch.engine import AdapterStage, EngineContainer, _copy_tree_parallel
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


def _write_physical_adapter(vol_root: Path, model: str, dir_name: str) -> Path:
    sw = vol_root / model / "sampler_weights"
    d = sw / dir_name
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text('{"r": 8}')
    return d


def _write_symlink_adapter(
    vol_root: Path, model: str, link_name: str, commit: str
) -> tuple[Path, Path]:
    sw = vol_root / model / "sampler_weights"
    target = _write_physical_adapter(vol_root, model, f".{link_name}.{commit}")
    tmp = sw / f".staging-{commit}"
    tmp.symlink_to(target.name)
    link = sw / link_name
    os.replace(tmp, link)
    return link, target


def test_adapter_stage_inflight_and_snapshot_sync_withdraw_and_fault_isolation(
    tmp_path,
):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    reloads = []
    stage = AdapterStage(local_root, vol_root, lambda: reloads.append(1))
    engine = _FakeEngine()

    _write_physical_adapter(vol_root, "m1", ".v1.c1")
    _write_physical_adapter(vol_root, "bad", ".v1.c1")
    _write_symlink_adapter(vol_root, "snap_m", "step_1", "cid123")
    _write_symlink_adapter(vol_root, "old_run", "stale_snap", "cid000")
    engine.reject_lora["bad@@inflight"] = SGLangError("rank too large", status=400)

    # Full sync stages healthy inflight m1 into local_root (so lazy /generate never races with
    # volume.reload()), isolates 4xx on bad (and cleans up bad's staged dir), stages ONLY
    # explicitly tracked snapshots, and ignores unreferenced historical snapshots on Volume!
    errors = stage.sync(
        None,
        {
            "m1@@inflight": {
                "path": str(local_root / "m1/sampler_weights/.v1.c1"),
                "weight_version": "1",
            },
            "bad@@inflight": {
                "path": str(local_root / "bad/sampler_weights/.v1.c1"),
                "weight_version": "1",
            },
        },
        engine,
        snapshots=[str(local_root / "snap_m/sampler_weights/step_1")],
    )
    assert errors == {"bad@@inflight": "rank too large"}
    assert len(reloads) == 1
    assert engine.lora_updates == [
        (
            "m1@@inflight",
            str(local_root / "m1/sampler_weights/.v1.c1"),
            "1",
        )
    ]
    assert (local_root / "m1/sampler_weights/.v1.c1").is_dir()
    assert not (local_root / "bad/sampler_weights/.v1.c1").exists()
    # Tracked snapshot symlink resolved to exact physical path (.step_1.cid123), NOT symlink name!
    assert (local_root / "snap_m/sampler_weights/.step_1.cid123").is_dir()
    assert not (local_root / "snap_m/sampler_weights/step_1").exists()
    # Unreferenced historical snapshot on Volume is NOT eagerly copied on startup!
    assert not (local_root / "old_run").exists()

    # Withdrawing an inflight adapter that was never registered (bad) does not call unload_lora.
    assert (
        stage.sync(
            [
                {
                    "path": None,
                    "lora_name": "bad@@inflight",
                    "weight_version": None,
                    "withdrawn": True,
                }
            ],
            None,
            engine,
        )
        == {}
    )
    assert engine.lora_unloads == []

    # Incremental update of m1 to v2 stages v2 locally, passes local path, and prunes old v1.
    _write_physical_adapter(vol_root, "m1", ".v2.c2")
    errors = stage.sync(
        [
            {
                "path": str(local_root / "m1/sampler_weights/.v2.c2"),
                "lora_name": "m1@@inflight",
                "weight_version": "2",
                "withdrawn": False,
            }
        ],
        None,
        engine,
    )
    assert errors == {}
    assert engine.lora_updates[-1] == (
        "m1@@inflight",
        str(local_root / "m1/sampler_weights/.v2.c2"),
        "2",
    )
    assert (local_root / "m1/sampler_weights/.v2.c2").is_dir()
    assert not (local_root / "m1/sampler_weights/.v1.c1").exists()

    # Incremental snapshot stage via symlink stages at physical path with zero SGLang RPC.
    updates_before = len(engine.lora_updates)
    _write_symlink_adapter(vol_root, "snap_m", "step_2", "cid456")
    assert (
        stage.sync(
            [
                {
                    "path": str(local_root / "snap_m/sampler_weights/step_2"),
                    "lora_name": None,
                    "weight_version": None,
                    "withdrawn": False,
                }
            ],
            None,
            engine,
        )
        == {}
    )
    assert len(engine.lora_updates) == updates_before
    assert (local_root / "snap_m/sampler_weights/.step_2.cid456").is_dir()
    assert not (local_root / "snap_m/sampler_weights/step_2").exists()

    # Withdrawing snapshot after Volume symlink deletion still cleans up staged physical dir!
    (vol_root / "snap_m/sampler_weights/step_2").unlink()
    assert (
        stage.sync(
            [
                {
                    "path": str(local_root / "snap_m/sampler_weights/step_2"),
                    "lora_name": None,
                    "weight_version": None,
                    "withdrawn": True,
                }
            ],
            None,
            engine,
        )
        == {}
    )
    assert not (local_root / "snap_m/sampler_weights/.step_2.cid456").exists()

    # Withdrawing m1 unloads it from SGLang and cleans up local dir .v2.c2.
    errors = stage.sync(
        [
            {
                "path": None,
                "lora_name": "m1@@inflight",
                "weight_version": None,
                "withdrawn": True,
            }
        ],
        None,
        engine,
    )
    assert errors == {}
    assert engine.lora_unloads == ["m1@@inflight"]
    assert not (local_root / "m1/sampler_weights/.v2.c2").exists()

    # Full sync with empty inflight_adapters unloads any previously tracked inflight adapter.
    _write_physical_adapter(vol_root, "m_stale", ".v1.c1")
    assert (
        stage.sync(
            [
                {
                    "path": str(local_root / "m_stale/sampler_weights/.v1.c1"),
                    "lora_name": "m_stale@@inflight",
                    "weight_version": "1",
                    "withdrawn": False,
                }
            ],
            None,
            engine,
        )
        == {}
    )
    assert stage.sync(None, {}, engine) == {}
    assert "m_stale@@inflight" in engine.lora_unloads
    assert not (local_root / "m_stale/sampler_weights/.v1.c1").exists()

    # Unreachable SGLang (URLError) or HTTP 5xx still propagates so dead/broken containers exit.
    _write_physical_adapter(vol_root, "m2", ".v1.c1")
    m2_hint = {
        "path": str(local_root / "m2/sampler_weights/.v1.c1"),
        "lora_name": "m2@@inflight",
        "weight_version": "1",
        "withdrawn": False,
    }
    engine.reject_lora["m2@@inflight"] = urllib.error.URLError("refused")
    with pytest.raises(urllib.error.URLError):
        stage.sync([m2_hint], None, engine)
    engine.reject_lora["m2@@inflight"] = SGLangError("CUDA error", status=500)
    with pytest.raises(SGLangError, match="CUDA error"):
        stage.sync([m2_hint], None, engine)


def test_adapter_stage_deduplicates_incremental_hints_to_latest(tmp_path):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    stage = AdapterStage(local_root, vol_root, lambda: None)
    engine = _FakeEngine()

    _write_physical_adapter(vol_root, "m1", ".v1.c1")
    _write_physical_adapter(vol_root, "m1", ".v2.c2")
    errors = stage.sync(
        [
            {
                "path": "m1/sampler_weights/.v1.c1",
                "lora_name": "m1@@inflight",
                "weight_version": "1",
                "withdrawn": False,
            },
            {
                "path": "m1/sampler_weights/.v2.c2",
                "lora_name": "m1@@inflight",
                "weight_version": "2",
                "withdrawn": False,
            },
        ],
        None,
        engine,
    )
    assert errors == {}
    assert engine.lora_updates == [
        ("m1@@inflight", str(local_root / "m1/sampler_weights/.v2.c2"), "2")
    ]
    assert not (local_root / "m1/sampler_weights/.v1.c1").exists()
    assert (local_root / "m1/sampler_weights/.v2.c2").is_dir()


def test_engine_container_merges_incremental_hints_into_pending_full_sync(tmp_path):
    engine = _FakeEngine()
    control = _FakeControl([])
    container = EngineContainer(engine, control, tmp_path, lambda: None)

    container._record_reply(
        {
            "head": -1,
            "start_id": "s1",
            "publication": {"kind": "adapters"},
            "adapters_active": True,
            "adapters_id": "aid2",
            "adapters_seq": 0,
            "adapter_hints": None,
            "inflight_adapters": {
                "t0@@inflight": {
                    "path": "t0/sampler_weights/.v1",
                    "weight_version": "1",
                }
            },
            "snapshots": ["s0/sampler_weights/.snap0"],
        }
    )
    # Before follow() drains the full sync, incremental hints arrive for seq=1.
    container._record_reply(
        {
            "head": -1,
            "start_id": "s1",
            "publication": {"kind": "adapters"},
            "adapters_active": True,
            "adapters_id": "aid2",
            "adapters_seq": 1,
            "adapter_hints": [
                {
                    "path": "t1/sampler_weights/.v1",
                    "lora_name": "t1@@inflight",
                    "weight_version": "1",
                    "withdrawn": False,
                },
                {
                    "path": None,
                    "lora_name": "t0@@inflight",
                    "weight_version": None,
                    "withdrawn": True,
                },
                {
                    "path": "s1/sampler_weights/.snap1",
                    "lora_name": None,
                    "weight_version": None,
                    "withdrawn": False,
                },
                {
                    "path": "s0/sampler_weights/.snap0",
                    "lora_name": None,
                    "weight_version": None,
                    "withdrawn": True,
                },
            ],
        }
    )
    assert container._pending_hints is None
    assert container._pending_inflight == {
        "t1@@inflight": {"path": "t1/sampler_weights/.v1", "weight_version": "1"}
    }
    assert container._pending_snapshots == {"s1/sampler_weights/.snap1"}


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
    container.adapters_active = True
    container.adapters_id = "aid1"
    container.adapters_seq = 0
    container.target_adapters_id = "aid1"
    container.target_adapters_seq = 1
    container._pending_hints = [
        {
            "path": "/adapters/m1/sampler_weights/.v1.c1",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        }
    ]

    # Run two iterations of follow(): seq=1 commits after adapters_synced, then seq=2 exits.
    orig = control.adapters_synced

    def _on_synced(seq, aid, sid, errors=None):
        reply = orig(seq, aid, sid, errors=errors)
        if seq == 1:
            with container.newer:
                container.target_adapters_seq = 2
                container._pending_hints = [
                    {
                        "path": "/adapters/m2/sampler_weights/.v1.c1",
                        "lora_name": "m2@@inflight",
                        "weight_version": "1",
                        "withdrawn": False,
                    }
                ]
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


def test_copy_tree_parallel_files_subdirs_modes_and_fd_cleanup(monkeypatch, tmp_path):
    src = tmp_path / "src"
    (src / "nested" / "deep").mkdir(parents=True)
    (src / "empty_dir").mkdir()

    # Empty file, small file, multi-chunk large file (non-multiple of chunk size), and file symlink.
    (src / "empty.bin").write_bytes(b"")
    small_payload = b'{"r": 16, "lora_alpha": 32}'
    (src / "adapter_config.json").write_bytes(small_payload)
    os.chmod(src / "adapter_config.json", 0o640)

    large_payload = os.urandom(3 * 64 * 1024 + 137)
    large_path = src / "nested" / "deep" / "adapter_model.safetensors"
    large_path.write_bytes(large_payload)
    os.chmod(large_path, 0o750)

    target_outside = tmp_path / "linked_target.txt"
    target_outside.write_bytes(b"dereferenced-content")
    (src / "linked.txt").symlink_to(target_outside)

    # Track every FD opened during _copy_tree_parallel and verify all are closed.
    opened_fds: set[int] = set()
    fd_lock = threading.Lock()
    real_open = os.open
    real_close = os.close

    def tracked_open(*args, **kwargs):
        fd = real_open(*args, **kwargs)
        with fd_lock:
            opened_fds.add(fd)
        return fd

    def tracked_close(fd):
        with fd_lock:
            opened_fds.discard(fd)
        return real_close(fd)

    monkeypatch.setattr(os, "open", tracked_open)
    monkeypatch.setattr(os, "close", tracked_close)

    dst = tmp_path / "dst"
    _copy_tree_parallel(src, dst, chunk_bytes=64 * 1024, max_workers=4)

    assert opened_fds == set()
    assert (dst / "empty_dir").is_dir()
    assert (dst / "empty.bin").read_bytes() == b""
    assert (dst / "adapter_config.json").read_bytes() == small_payload
    assert stat.S_IMODE((dst / "adapter_config.json").stat().st_mode) == 0o640
    assert (
        dst / "nested" / "deep" / "adapter_model.safetensors"
    ).read_bytes() == large_payload
    assert (
        stat.S_IMODE(
            (dst / "nested" / "deep" / "adapter_model.safetensors").stat().st_mode
        )
        == 0o750
    )
    assert not (dst / "linked.txt").is_symlink()
    assert (dst / "linked.txt").read_bytes() == b"dereferenced-content"

    # Error mid-copy still closes every opened FD cleanly.
    def failing_pread(fd, n, off):
        raise OSError("injected read error")

    monkeypatch.setattr(os, "pread", failing_pread)
    with pytest.raises(OSError, match="injected read error"):
        _copy_tree_parallel(
            src, tmp_path / "dst_fail", chunk_bytes=64 * 1024, max_workers=4
        )
    assert opened_fds == set()


def test_adapter_stage_sync_runs_concurrently_and_preserves_error_semantics(tmp_path):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    stage = AdapterStage(local_root, vol_root, lambda: None)

    for name in ("m1", "m2", "bad422"):
        _write_physical_adapter(vol_root, name, ".v1.c1")

    # Barrier(2) proves m1 and m2 execute update_lora concurrently (serial execution would timeout).
    barrier = threading.Barrier(2, timeout=5.0)

    class _ConcurrentEngine(_FakeEngine):
        def update_lora(
            self, lora_name: str, lora_path: str, weight_version: str
        ) -> dict:
            if lora_name in ("m1@@inflight", "m2@@inflight"):
                barrier.wait()
            return super().update_lora(lora_name, lora_path, weight_version)

    engine = _ConcurrentEngine()
    engine.reject_lora["bad422@@inflight"] = SGLangError(
        "invalid lora rank", status=422
    )

    errors = stage.sync(
        None,
        {
            "m1@@inflight": {
                "path": "m1/sampler_weights/.v1.c1",
                "weight_version": "1",
            },
            "m2@@inflight": {
                "path": "m2/sampler_weights/.v1.c1",
                "weight_version": "1",
            },
            "bad422@@inflight": {
                "path": "bad422/sampler_weights/.v1.c1",
                "weight_version": "1",
            },
        },
        engine,
    )
    assert errors == {"bad422@@inflight": "invalid lora rank"}
    assert sorted(name for name, _, _ in engine.lora_updates) == [
        "m1@@inflight",
        "m2@@inflight",
    ]
    assert sorted(stage._loaded_inflight) == [
        "m1@@inflight",
        "m2@@inflight",
    ]

    # Fatal HTTP 500 during multi-adapter sync propagates out of the worker pool.
    _write_physical_adapter(vol_root, "m3", ".v1.c1")
    _write_physical_adapter(vol_root, "m4", ".v1.c1")
    fatal_hints = [
        {
            "path": "m3/sampler_weights/.v1.c1",
            "lora_name": "m3@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        },
        {
            "path": "m4/sampler_weights/.v1.c1",
            "lora_name": "m4@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        },
    ]
    fatal_engine = _FakeEngine()
    fatal_engine.reject_lora["m4@@inflight"] = SGLangError("engine crash", status=500)
    with pytest.raises(SGLangError, match="engine crash"):
        stage.sync(fatal_hints, None, fatal_engine)

    # Fatal URLError during multi-adapter sync also propagates.
    fatal_engine.reject_lora["m4@@inflight"] = urllib.error.URLError("connection reset")
    with pytest.raises(urllib.error.URLError, match="connection reset"):
        stage.sync(fatal_hints, None, fatal_engine)


def _write_fake_bpxz_shard(path: Path, base_rel: str) -> None:
    import json
    import struct

    meta = json.dumps({"base_rel": base_rel}).encode("utf-8")
    path.write_bytes(b"BPXZ0002" + struct.pack("<I", len(meta)) + meta + b"\x00" * 16)


def test_adapter_stage_inflight_bpxz_stages_chain_and_prunes_on_keyframe(
    tmp_path,
):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    _write_physical_adapter(vol_root, "m1", ".v1.c1")
    v2 = _write_physical_adapter(vol_root, "m1", ".v2.c2")
    _write_fake_bpxz_shard(
        v2 / "adapter_model-00000.safetensors.bpxz",
        "../.v1.c1/adapter_model-00000.safetensors",
    )
    v3 = _write_physical_adapter(vol_root, "m1", ".v3.c3")
    _write_fake_bpxz_shard(
        v3 / "adapter_model-00000.safetensors.bpxz",
        "../.v2.c2/adapter_model-00000.safetensors.bpxz",
    )

    stage = AdapterStage(local_root, vol_root, reload=lambda: None)
    engine = _FakeEngine()
    # Cold sync directly to v3 stages the full 2-hop chain v3 -> v2 -> v1 locally!
    errors = stage.sync(
        [
            {
                "path": "m1/sampler_weights/.v3.c3",
                "lora_name": "m1@@inflight",
                "weight_version": "3",
                "withdrawn": False,
            }
        ],
        None,
        engine,
    )
    assert errors == {}
    assert engine.lora_updates == [
        ("m1@@inflight", str(local_root / "m1/sampler_weights/.v3.c3"), "3"),
    ]
    assert (local_root / "m1/sampler_weights/.v1.c1").is_dir()
    assert (local_root / "m1/sampler_weights/.v2.c2").is_dir()
    assert (local_root / "m1/sampler_weights/.v3.c3").is_dir()

    # Next keyframe v4 (no .bpxz files) prunes the entire old chain v1, v2, v3!
    _write_physical_adapter(vol_root, "m1", ".v4.c4")
    errors = stage.sync(
        [
            {
                "path": "m1/sampler_weights/.v4.c4",
                "lora_name": "m1@@inflight",
                "weight_version": "4",
                "withdrawn": False,
            }
        ],
        None,
        engine,
    )
    assert errors == {}
    assert (local_root / "m1/sampler_weights/.v4.c4").is_dir()
    assert not (local_root / "m1/sampler_weights/.v1.c1").exists()
    assert not (local_root / "m1/sampler_weights/.v2.c2").exists()
    assert not (local_root / "m1/sampler_weights/.v3.c3").exists()


def test_open_does_not_commit_adapters_cursor_on_staging_error_and_retries(
    monkeypatch, tmp_path
):
    monkeypatch.setattr("stitch.engine.time.sleep", lambda _: None)
    service = ControlService(Clocks(patience=2.0, lease=2.0))
    service.start(-1, {"kind": "adapters"})
    service.inflight_adapters["m1@@inflight"] = {
        "path": "m1/sampler_weights/.v1.c1",
        "weight_version": "1",
    }
    service.adapters_seq = 1

    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    vol_root.mkdir()
    reloads = 0

    def reload_vol():
        nonlocal reloads
        reloads += 1
        # Simulate missing Volume file on first open attempt, appearing on the second reload.
        if reloads >= 2:
            _write_physical_adapter(vol_root, "m1", ".v1.c1")

    class _ServiceControl:
        def open(self, version, start_id, adapters_seq=0, adapters_id=None, gpu=None):
            return service.open(
                "late-joiner",
                version,
                start_id,
                adapters_seq=adapters_seq,
                adapters_id=adapters_id,
                gpu=gpu,
            )

    engine = _FakeEngine()
    stage = AdapterStage(local_root, vol_root, reload=reload_vol)
    container = EngineContainer(
        engine, _ServiceControl(), tmp_path / "versions", lambda: None, adapter_stage=stage
    )

    container.open()
    assert reloads >= 2
    assert container.adapters_id == service.adapters_id
    assert container.adapters_seq == 1
    assert engine.lora_updates == [
        ("m1@@inflight", str(local_root / "m1/sampler_weights/.v1.c1"), "1")
    ]
