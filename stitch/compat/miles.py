"""Miles post-write callback shims (`(args, version_dir, rollout_engines)`).

New trainers should use ``stitch.GpuDeltaSync``, ``stitch.LoraSync``,
``stitch.MultiLoraSync``, or ``stitch.trainer.{commit_volume,upload_dir,stage_adapter_dir}``.
"""

from __future__ import annotations

import os
from pathlib import Path

from stitch.trainer import (
    _DEFAULT_VERSIONS_KEEP,
    _commit_adapters_volume,
    commit_volume,
    upload_dir,
)


def _remote_version_dir(args: object, local: Path, prefix: str) -> str:
    disk_dir = (
        args.get("update_weight_disk_dir")
        if isinstance(args, dict)
        else getattr(args, "update_weight_disk_dir", None)
    )
    rel_dir = local.name
    if disk_dir:
        try:
            rel = local.resolve().relative_to(Path(disk_dir).resolve()).as_posix()
            rel_dir = "" if rel == "." else rel
        except ValueError:
            pass
    if prefix and rel_dir:
        return f"{prefix}/{rel_dir}"
    return prefix or rel_dir


def commit_versions(args, version_dir: str, rollout_engines) -> None:
    """Miles' post-write hook on every rank: LOCAL_RANK 0 commits STITCH_VERSIONS_VOLUME."""
    commit_volume(os.environ["STITCH_VERSIONS_VOLUME"], local_rank_only=True)


def upload_versions(args, version_dir: str, rollout_engines) -> None:
    """Miles' post-write hook uploading a locally staged version dir via Volume batch_upload."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    local = Path(version_dir)
    prefix = os.environ.get("STITCH_VERSIONS_PREFIX", "").strip("/")
    remote_dir = _remote_version_dir(args, local, prefix)
    keep = int(os.environ.get("STITCH_VERSIONS_KEEP", str(_DEFAULT_VERSIONS_KEEP)))
    upload_dir(
        local,
        remote_dir,
        os.environ["STITCH_VERSIONS_VOLUME"],
        prune_lora_keep=keep,
    )


def commit_adapters(args, path: str, rollout_engines) -> None:
    """Miles' coalesced Volume v2 commit for multi-LoRA adapter exports/deletions."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    _commit_adapters_volume(os.environ["STITCH_ADAPTERS_VOLUME"], Path(path))
