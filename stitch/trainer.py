"""Trainer-side Modal hooks used with Stitch."""

import logging
import os
from collections import deque
from pathlib import Path

import modal

logger = logging.getLogger(__name__)

_uploaded_versions: deque[str] = deque()
_DEFAULT_VERSIONS_KEEP = 8


def commit_versions(args, version_dir: str, rollout_engines) -> None:
    """Miles' post-write hook on every rank: LOCAL_RANK 0 commits the versions Volume per node."""
    if os.environ.get("LOCAL_RANK", "0") == "0":
        modal.Volume.from_name(os.environ["STITCH_VERSIONS_VOLUME"]).commit()


def upload_versions(args, version_dir: str, rollout_engines) -> None:
    """Uploads a locally staged version directory to STITCH_VERSIONS_VOLUME (Volume v2) via batch_upload."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    local = Path(version_dir)
    prefix = os.environ.get("STITCH_VERSIONS_PREFIX", "").strip("/")
    remote_dir = f"{prefix}/{local.name}" if prefix else local.name
    volume = modal.Volume.from_name(os.environ["STITCH_VERSIONS_VOLUME"])
    with volume.batch_upload(force=True) as batch:
        for entry in sorted(local.rglob("*")):
            if entry.is_file():
                rel = entry.relative_to(local).as_posix()
                batch.put_file(str(entry), f"{remote_dir}/{rel}")
    # Each uploaded adapter version is self-contained; prune older uploads beyond the keep window
    # so long-running LoRA jobs do not accumulate unbounded directories on the Volume.
    keep = int(os.environ.get("STITCH_VERSIONS_KEEP", str(_DEFAULT_VERSIONS_KEEP)))
    if keep > 0:
        if not _uploaded_versions or _uploaded_versions[-1] != remote_dir:
            _uploaded_versions.append(remote_dir)
        while len(_uploaded_versions) > keep:
            stale = _uploaded_versions.popleft()
            try:
                volume.remove_file(stale, recursive=True)
            except Exception as err:
                logger.warning("failed to prune stale version %s: %s", stale, err)
