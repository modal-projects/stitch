import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import stitch.trainer as trainer
from stitch.engine import AdapterStage
from stitch.trainer import (
    commit_adapters,
    commit_versions,
    stage_adapter_dir,
    upload_versions,
)


def test_commit_versions_commits_only_on_local_rank_zero(monkeypatch):
    vol = MagicMock()
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "gpu-delta-tests")

    monkeypatch.setenv("LOCAL_RANK", "1")
    commit_versions(None, "/versions/v1", [])
    vol.commit.assert_not_called()

    monkeypatch.setenv("LOCAL_RANK", "0")
    commit_versions(None, "/versions/v1", [])
    vol.commit.assert_called_once()


def test_upload_versions_uploads_directory_on_local_rank_zero(monkeypatch, tmp_path):
    version_dir = tmp_path / "miles_lora_v1"
    version_dir.mkdir()
    (version_dir / "adapter_config.json").write_text("{}")
    (version_dir / "adapter_model-00000.safetensors").write_bytes(b"1234")

    uploaded = []
    batch = MagicMock()
    batch.__enter__.return_value = batch
    batch.put_file.side_effect = lambda src, dst: uploaded.append((src, dst))
    vol = MagicMock()
    vol.batch_upload.return_value = batch
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "stitch-adapters-tests")
    monkeypatch.setenv("STITCH_VERSIONS_PREFIX", "runs/r1/adapters")

    monkeypatch.setenv("LOCAL_RANK", "1")
    upload_versions(None, str(version_dir), [])
    assert uploaded == []

    monkeypatch.setenv("LOCAL_RANK", "0")
    upload_versions(None, str(version_dir), [])
    vol.batch_upload.assert_called_once_with(force=True)
    assert uploaded == [
        (
            str(version_dir / "adapter_config.json"),
            "runs/r1/adapters/miles_lora_v1/adapter_config.json",
        ),
        (
            str(version_dir / "adapter_model-00000.safetensors"),
            "runs/r1/adapters/miles_lora_v1/adapter_model-00000.safetensors",
        ),
    ]


def test_upload_versions_prunes_older_remote_dirs_beyond_keep_window(
    monkeypatch, tmp_path
):
    batch = MagicMock()
    batch.__enter__.return_value = batch
    vol = MagicMock()
    vol.batch_upload.return_value = batch
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "stitch-adapters-tests")
    monkeypatch.setenv("STITCH_VERSIONS_PREFIX", "runs/r1/adapters")
    monkeypatch.setenv("STITCH_VERSIONS_KEEP", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    trainer._uploaded_versions.clear()

    for step in range(4):
        d = tmp_path / f"v{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}")
        upload_versions(None, str(d), [])

    trainer._prune_queue.join()
    assert [call.args for call in vol.remove_file.call_args_list] == [
        ("runs/r1/adapters/v0",),
        ("runs/r1/adapters/v1",),
    ]
    assert all(
        call.kwargs == {"recursive": True} for call in vol.remove_file.call_args_list
    )


def test_upload_versions_prunes_asynchronously_off_caller_thread(monkeypatch, tmp_path):
    caller_tid = threading.get_ident()
    first_started = threading.Event()
    gate = threading.Event()
    pruned: list[tuple[str, int]] = []
    active = 0
    max_active = 0
    lock = threading.Lock()

    def slow_remove(path: str, *, recursive: bool = False) -> None:
        nonlocal active, max_active
        assert recursive is True
        with lock:
            active += 1
            max_active = max(max_active, active)
        try:
            if path.endswith("/v0"):
                first_started.set()
                assert gate.wait(timeout=5.0)
                raise RuntimeError("transient volume error")
            pruned.append((path, threading.get_ident()))
        finally:
            with lock:
                active -= 1

    batch = MagicMock()
    batch.__enter__.return_value = batch
    vol = MagicMock()
    vol.batch_upload.return_value = batch
    vol.remove_file.side_effect = slow_remove
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "stitch-adapters-tests")
    monkeypatch.setenv("STITCH_VERSIONS_PREFIX", "runs/r1/adapters")
    monkeypatch.setenv("STITCH_VERSIONS_KEEP", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    trainer._uploaded_versions.clear()

    # All 4 uploads return immediately without blocking on the gated remove_file.
    for step in range(4):
        d = tmp_path / f"v{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}")
        upload_versions(None, str(d), [])

    assert first_started.wait(timeout=5.0)
    # v1 has not run yet because the worker is single-threaded and blocked on v0.
    assert pruned == []
    gate.set()
    trainer._prune_queue.join()

    # Even after v0 raised, the serialized worker continued and pruned v1 on a background thread.
    assert len(pruned) == 1
    assert pruned[0][0] == "runs/r1/adapters/v1"
    assert pruned[0][1] != caller_tid
    assert max_active == 1


def test_upload_versions_preserves_nested_stream_path_and_skips_pruning_fft(
    monkeypatch, tmp_path
):
    uploaded: list[tuple[str, str]] = []
    batch = MagicMock()
    batch.__enter__.return_value = batch
    batch.put_file.side_effect = lambda src, dst: uploaded.append((src, dst))
    vol = MagicMock()
    vol.batch_upload.return_value = batch
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "stitch-versions-v2")
    monkeypatch.setenv("STITCH_VERSIONS_PREFIX", "endpoint/run1/versions")
    monkeypatch.setenv("STITCH_VERSIONS_KEEP", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    trainer._uploaded_versions.clear()

    disk_dir = tmp_path / "versions"
    args = {"update_weight_disk_dir": str(disk_dir)}
    for step in range(4):
        vdir = disk_dir / "s0" / f"weight_v{step:06d}"
        vdir.mkdir(parents=True)
        (vdir / "manifest.json").write_text("{}")
        upload_versions(args, str(vdir), [])

    trainer._prune_queue.join()
    assert uploaded[0][1] == "endpoint/run1/versions/s0/weight_v000000/manifest.json"
    assert uploaded[-1][1] == "endpoint/run1/versions/s0/weight_v000003/manifest.json"
    # FFT gpu-delta chains must NEVER be pruned by upload_versions.
    assert vol.remove_file.call_count == 0


def _write_bpxz_header(path: Path, base_rel: str | None) -> None:
    import json
    import struct

    meta = json.dumps({"base_rel": base_rel, "header_len": 0, "data_bytes": 0}).encode("utf-8")
    path.write_bytes(b"BPXZ0002" + struct.pack("<I", len(meta)) + meta)


def test_upload_versions_preserves_bpxz_keyframe_until_rollover(monkeypatch, tmp_path):
    batch = MagicMock()
    batch.__enter__.return_value = batch
    vol = MagicMock()
    vol.batch_upload.return_value = batch
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_VERSIONS_VOLUME", "stitch-adapters-v2")
    monkeypatch.setenv("STITCH_VERSIONS_PREFIX", "runs/r1/adapters")
    monkeypatch.setenv("STITCH_VERSIONS_KEEP", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    trainer._uploaded_versions.clear()

    # v1=compressed BPXZ keyframe (base_rel=None), v2..v4=BPXZ deltas -> must keep all 4 even with keep=2!
    for step, base_rel in (
        (1, None),
        (2, "../v1/adapter_model-00000.safetensors.bpxz"),
        (3, "../v2/adapter_model-00000.safetensors.bpxz"),
        (4, "../v3/adapter_model-00000.safetensors.bpxz"),
    ):
        d = tmp_path / f"v{step}"
        d.mkdir()
        (d / "adapter_config.json").write_text("{}")
        _write_bpxz_header(d / "adapter_model-00000.safetensors.bpxz", base_rel)
        upload_versions({"update_weight_disk_dir": str(tmp_path)}, str(d), [])
    trainer._prune_queue.join()
    assert vol.remove_file.call_count == 0

    # v5=compressed BPXZ keyframe rollover (base_rel=None) -> prunes v1..v3, leaving v4 & v5.
    d5 = tmp_path / "v5"
    d5.mkdir()
    (d5 / "adapter_config.json").write_text("{}")
    _write_bpxz_header(d5 / "adapter_model-00000.safetensors.bpxz", None)
    upload_versions({"update_weight_disk_dir": str(tmp_path)}, str(d5), [])
    trainer._prune_queue.join()
    assert [call.args for call in vol.remove_file.call_args_list] == [
        ("runs/r1/adapters/v1",),
        ("runs/r1/adapters/v2",),
        ("runs/r1/adapters/v3",),
    ]


def test_commit_adapters_coalesces_and_covers_link_switches(monkeypatch, tmp_path):
    import os
    import time

    vol = MagicMock()
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_ADAPTERS_VOLUME", "stitch-adapters")
    monkeypatch.setattr(trainer, "_last_adapters_commit_started", {})

    sw = tmp_path / "m1" / "sampler_weights"
    d1 = sw / ".latest.c1"
    d1.mkdir(parents=True)
    (d1 / "version.json").write_text('{"version": 1}')
    link = sw / "latest"
    link.symlink_to(d1.name)
    # Wait past one coarse kernel tick so d1's mtime strictly precedes commit start.
    time.sleep(0.02)

    monkeypatch.setenv("LOCAL_RANK", "1")
    commit_adapters(None, str(link), [])
    assert vol.commit.call_count == 0

    monkeypatch.setenv("LOCAL_RANK", "0")
    commit_adapters(None, str(link), [])
    assert vol.commit.call_count == 1

    # Immediate repeat with no newer mtime coalesces and skips duplicate commit.
    commit_adapters(None, str(link), [])
    assert vol.commit.call_count == 1

    # Flipping the symlink bumps parent dir mtime and triggers a fresh commit.
    time.sleep(0.02)
    d2 = sw / ".latest.c2"
    d2.mkdir()
    (d2 / "version.json").write_text('{"version": 2}')
    tmp_link = sw / ".staging"
    tmp_link.symlink_to(d2.name)
    os.replace(tmp_link, link)
    commit_adapters(None, str(link), [])
    assert vol.commit.call_count == 2


def _make_peft_source(base: Path, name: str, rank: int = 8) -> Path:
    src = base / name
    src.mkdir(parents=True, exist_ok=True)
    (src / "adapter_config.json").write_text(json.dumps({"r": rank}))
    (src / "adapter_model.safetensors").write_bytes(f"weights-{name}".encode())
    return src


def test_stage_adapter_dir_immutable_prunes_and_syncs_with_adapter_stage(
    monkeypatch, tmp_path
):
    vol_root = tmp_path / "vol"
    local_root = tmp_path / "local"
    src_root = tmp_path / "src"

    vol = MagicMock()
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setattr(trainer, "_last_adapters_commit_started", {})

    rel1 = stage_adapter_dir(
        vol_root,
        "tenant_a",
        1,
        _make_peft_source(src_root, "v1"),
        keep=2,
        commit_volume="stitch-adapters-v2",
    )
    assert rel1.startswith("tenant_a/sampler_weights/.v000001-")
    assert vol.commit.call_count == 1
    staged1 = vol_root / rel1
    assert staged1.is_dir()
    assert not (vol_root / "tenant_a/sampler_weights/latest").exists()
    assert not (staged1 / "version.json").exists()

    # Verify AdapterStage.sync() consumes the staged layout for both inflight and snapshot.
    updates: list[tuple[str, str, str]] = []

    class _Engine:
        def update_lora(self, name, path, weight_version):
            updates.append((name, path, weight_version))
            return {"success": True}

        def unload_lora(self, name):
            return {"success": True}

    stage = AdapterStage(local_root, vol_root, lambda: None)
    assert (
        stage.sync(
            None,
            {"tenant_a@@inflight": {"path": rel1, "weight_version": "1"}},
            _Engine(),
        )
        == {}
    )
    assert updates == [
        (
            "tenant_a@@inflight",
            str(local_root / rel1),
            "1",
        )
    ]

    # Staging v2 and v3 with keep=2 retains only the 2 newest .v* directories.
    time.sleep(0.02)
    stage_adapter_dir(
        vol_root,
        "tenant_a",
        2,
        _make_peft_source(src_root, "v2"),
        keep=2,
        commit_volume="stitch-adapters-v2",
    )
    time.sleep(0.02)
    rel3 = stage_adapter_dir(
        vol_root,
        "tenant_a",
        3,
        _make_peft_source(src_root, "v3"),
        keep=2,
        commit_volume="stitch-adapters-v2",
    )
    sw = vol_root / "tenant_a" / "sampler_weights"
    v_dirs = sorted(
        d.name for d in sw.iterdir() if d.is_dir() and d.name.startswith(".v")
    )
    assert len(v_dirs) == 2
    assert v_dirs[0].startswith(".v000002-")
    assert v_dirs[1].startswith(".v000003-")
    assert vol.commit.call_count == 3

    # Incremental inflight sync picks up v3 cleanly.
    assert (
        stage.sync(
            [
                {
                    "path": rel3,
                    "lora_name": "tenant_a@@inflight",
                    "weight_version": "3",
                    "withdrawn": False,
                }
            ],
            None,
            _Engine(),
        )
        == {}
    )
    assert updates[-1] == ("tenant_a@@inflight", str(local_root / rel3), "3")

    # Snapshot staging with the exact same stage_adapter_dir output requires zero SGLang RPC.
    rel_snap = stage_adapter_dir(
        vol_root,
        "tenant_b",
        7,
        _make_peft_source(src_root, "s7"),
    )
    assert rel_snap.startswith("tenant_b/sampler_weights/.v000007-")
    snap_engine = MagicMock()
    assert (
        stage.sync(
            [
                {
                    "path": rel_snap,
                    "lora_name": None,
                    "weight_version": None,
                    "withdrawn": False,
                }
            ],
            None,
            snap_engine,
        )
        == {}
    )
    snap_engine.update_lora.assert_not_called()
    assert (
        local_root / rel_snap / "adapter_model.safetensors"
    ).read_bytes() == b"weights-s7"


def test_stage_adapter_dir_validates_inputs(tmp_path):
    src = _make_peft_source(tmp_path / "src", "v1")

    for bad_id in ("", ".", "..", "../escape", "a/b", "a\\b", ".hidden", "a\x00b"):
        with pytest.raises(ValueError, match="invalid adapter_id"):
            stage_adapter_dir(tmp_path / "vol", bad_id, 1, src)

    with pytest.raises(ValueError, match="version"):
        stage_adapter_dir(tmp_path / "vol", "m1", -1, src)
    with pytest.raises(ValueError, match="version"):
        stage_adapter_dir(tmp_path / "vol", "m1", True, src)
    with pytest.raises(ValueError, match="keep"):
        stage_adapter_dir(tmp_path / "vol", "m1", 1, src, keep=0)
    with pytest.raises(FileNotFoundError, match="source_dir"):
        stage_adapter_dir(tmp_path / "vol", "m1", 1, tmp_path / "missing")
