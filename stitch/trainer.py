"""Trainer-side Modal hooks used with Stitch."""

import json
import logging
import os
import queue
import secrets
import shutil
import threading
import time
from collections import deque
from pathlib import Path

import modal

from stitch.control import ADAPTER_MODES
from stitch.engine import _copy_tree_parallel

logger = logging.getLogger(__name__)

_adapters_lock = threading.Lock()
_last_adapters_commit_started = 0.0
_uploaded_versions: deque[str] = deque()
_DEFAULT_VERSIONS_KEEP = 8
_prune_queue: queue.Queue[tuple[object, str]] = queue.Queue()
_prune_worker_lock = threading.Lock()
_prune_worker: threading.Thread | None = None


def _prune_loop() -> None:
    while True:
        volume, stale = _prune_queue.get()
        try:
            volume.remove_file(stale, recursive=True)
        except Exception as err:
            logger.warning("failed to prune stale version %s: %s", stale, err)
        finally:
            _prune_queue.task_done()


def _enqueue_prune(volume: object, stale: str) -> None:
    global _prune_worker
    _prune_queue.put((volume, stale))
    with _prune_worker_lock:
        if _prune_worker is None or not _prune_worker.is_alive():
            _prune_worker = threading.Thread(
                target=_prune_loop, name="stitch-version-pruner", daemon=True
            )
            _prune_worker.start()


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
            _enqueue_prune(volume, stale)


def _latest_mtime(path: Path) -> float:
    """Newest mtime across `path`, its children, and its parent dir (which covers symlink switches and unlinks)."""
    newest = 0.0
    for candidate in (path.parent, path):
        try:
            newest = max(newest, candidate.lstat().st_mtime)
        except OSError:
            pass
    if path.is_dir():
        for root, _, files in os.walk(path):
            root_path = Path(root)
            try:
                newest = max(newest, root_path.lstat().st_mtime)
            except OSError:
                pass
            for filename in files:
                try:
                    newest = max(newest, (root_path / filename).lstat().st_mtime)
                except OSError:
                    pass
    return newest


def _commit_adapters_volume(volume_name: str, target: Path) -> None:
    """Coalesced Volume v2 commit covering `target` and its parent directory."""
    global _last_adapters_commit_started
    # Volume v2 FUSE commit covers every write on this container before commit() started; skip if an earlier
    # finished commit already covers the files and parent-dir link switch or deletion.
    with _adapters_lock:
        mtime = _latest_mtime(target)
        if mtime > 0.0 and mtime < _last_adapters_commit_started:
            return
        started = time.time()
        modal.Volume.from_name(volume_name).commit()
        _last_adapters_commit_started = started


def commit_adapters(args, path: str, rollout_engines) -> None:
    """Coalesced Volume v2 commit for multi-LoRA adapter exports and deletions on STITCH_ADAPTERS_VOLUME."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    _commit_adapters_volume(os.environ["STITCH_ADAPTERS_VOLUME"], Path(path))


def _validate_adapter_id(adapter_id: str) -> None:
    if (
        not isinstance(adapter_id, str)
        or not adapter_id
        or adapter_id in (".", "..")
        or adapter_id.startswith(".")
        or "/" in adapter_id
        or "\\" in adapter_id
        or "\x00" in adapter_id
    ):
        raise ValueError(f"invalid adapter_id: {adapter_id!r}")


def stage_adapter_dir(
    adapters_root: str | Path,
    adapter_id: str,
    version: int,
    source_dir: str | Path,
    *,
    mode: str = "in_place",
    keep: int = 2,
    commit_volume: str | None = None,
) -> str:
    """Atomically stages PEFT adapter files into Stitch's Volume v2 layout and returns the relative path.

    - `in_place`: writes `.v{version:06d}-{tag}` with `version.json`, atomically repoints
      `latest` -> `.v{version:06d}-{tag}`, prunes older `.v*` directories beyond `keep`,
      and returns `"{adapter_id}/sampler_weights/latest"`.
    - `snapshot`: writes immutable `{version}` with `version.json` and returns
      `"{adapter_id}/sampler_weights/{version}"`.
    """
    if mode not in ADAPTER_MODES:
        raise ValueError(f"adapter mode {mode!r} is not one of {ADAPTER_MODES}")
    _validate_adapter_id(adapter_id)
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError(f"version must be a non-negative int, got {version!r}")
    if keep < 1:
        raise ValueError(f"keep must be >= 1, got {keep!r}")

    src = Path(source_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"adapter source_dir does not exist: {src}")

    root = Path(adapters_root)
    sw = root / adapter_id / "sampler_weights"
    sw.mkdir(parents=True, exist_ok=True)

    tag = secrets.token_hex(4)
    staging = sw / f".staging-{os.getpid()}-{tag}"
    try:
        _copy_tree_parallel(src, staging)
        (staging / "version.json").write_text(
            json.dumps({"version": version, "adapter": adapter_id})
        )
        if mode == "in_place":
            target = sw / f".v{version:06d}-{tag}"
            os.replace(staging, target)
            tmp_link = sw / f".link-{os.getpid()}-{tag}"
            tmp_link.symlink_to(target.name)
            link = sw / "latest"
            try:
                os.replace(tmp_link, link)
            except BaseException:
                tmp_link.unlink(missing_ok=True)
                raise
            older = [
                entry
                for entry in sw.iterdir()
                if entry.is_dir() and entry.name.startswith(".v") and entry != target
            ]
            older.sort(key=lambda d: (d.stat().st_mtime_ns, d.name), reverse=True)
            for stale in older[keep - 1 :]:
                shutil.rmtree(stale, ignore_errors=True)
            rel = f"{adapter_id}/sampler_weights/latest"
            commit_target = link
        else:
            target = sw / str(version)
            if target.exists():
                backup = sw / f".old-{version}-{tag}"
                os.replace(target, backup)
                try:
                    os.replace(staging, target)
                except BaseException:
                    os.replace(backup, target)
                    raise
                shutil.rmtree(backup, ignore_errors=True)
            else:
                os.replace(staging, target)
            rel = f"{adapter_id}/sampler_weights/{version}"
            commit_target = target
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    if commit_volume is not None:
        _commit_adapters_volume(commit_volume, commit_target)
    return rel
