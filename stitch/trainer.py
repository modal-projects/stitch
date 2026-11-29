"""Trainer-side Modal hooks used with Stitch."""

import os

import modal


def commit_versions(args, version_dir: str, rollout_engines) -> None:
    """Miles' post-write hook on every rank: LOCAL_RANK 0 commits the versions Volume per node."""
    if os.environ.get("LOCAL_RANK", "0") == "0":
        modal.Volume.from_name(os.environ["STITCH_VERSIONS_VOLUME"]).commit()
