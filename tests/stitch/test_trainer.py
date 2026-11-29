from unittest.mock import MagicMock

from stitch.trainer import commit_versions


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
