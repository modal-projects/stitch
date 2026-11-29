from unittest.mock import MagicMock

from stitch import trainer
from stitch.trainer import commit_versions, upload_versions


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
