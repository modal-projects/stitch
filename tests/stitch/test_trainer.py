from unittest.mock import MagicMock

import stitch.trainer as trainer
from stitch.trainer import commit_adapters, commit_versions, upload_versions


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

    assert [call.args for call in vol.remove_file.call_args_list] == [
        ("runs/r1/adapters/v0",),
        ("runs/r1/adapters/v1",),
    ]
    assert all(
        call.kwargs == {"recursive": True} for call in vol.remove_file.call_args_list
    )


def test_commit_adapters_coalesces_and_covers_link_switches(monkeypatch, tmp_path):
    import os
    import time

    vol = MagicMock()
    monkeypatch.setattr("stitch.trainer.modal.Volume.from_name", lambda name: vol)
    monkeypatch.setenv("STITCH_ADAPTERS_VOLUME", "stitch-adapters")
    monkeypatch.setattr(trainer, "_last_adapters_commit_started", 0.0)

    sw = tmp_path / "m1" / "sampler_weights"
    d1 = sw / ".latest.c1"
    d1.mkdir(parents=True)
    (d1 / "version.json").write_text('{"version": 1}')
    link = sw / "latest"
    link.symlink_to(d1.name)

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
