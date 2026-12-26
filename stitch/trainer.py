"""Trainer-side storage, staging, and Modal Volume v2 publishing primitives."""

from __future__ import annotations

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

from stitch.engine import _copy_tree_parallel
from stitch.lora import is_keyframe_lora_dir

logger = logging.getLogger(__name__)

_adapters_lock = threading.Lock()
_last_adapters_commit_started: dict[str, float] = {}


def _coarse_time() -> float:
    # Kernel inode st_mtime uses CLOCK_REALTIME_COARSE; comparing against the same clock guarantees
    # a write in the same coarse tick as commit() start (which may land after commit began) is never skipped.
    if hasattr(time, "CLOCK_REALTIME_COARSE"):
        return time.clock_gettime(time.CLOCK_REALTIME_COARSE)
    return time.time()


_uploaded_versions: deque[tuple[str, bool]] = deque()
_DEFAULT_VERSIONS_KEEP = 16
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


def is_mounted_volume_path(path: str | Path) -> bool:
    """Best-effort detection of whether ``path`` sits on a mounted Modal Volume FUSE filesystem."""
    target = Path(path).resolve()
    try:
        mounts = Path("/proc/mounts").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    best_mount = ""
    best_fstype = ""
    target_str = str(target)
    for line in mounts.splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point, fstype = parts[1], parts[2]
        if target_str == mount_point or target_str.startswith(
            mount_point.rstrip("/") + "/"
        ):
            if len(mount_point) > len(best_mount):
                best_mount = mount_point
                best_fstype = fstype
    return "fuse" in best_fstype.lower()


def commit_volume(volume_name: str, *, local_rank_only: bool = True) -> None:
    """Commits a mounted Modal Volume v2 so peer containers can see writes from this host."""
    if local_rank_only and os.environ.get("LOCAL_RANK", "0") != "0":
        return
    modal.Volume.from_name(volume_name).commit()


def upload_dir(
    local_dir: str | Path,
    remote_dir: str,
    volume_name: str,
    *,
    local_rank_only: bool = False,
    prune_lora_keep: int = 0,
) -> None:
    """Uploads ``local_dir`` to ``remote_dir`` inside a Modal Volume v2 via ``batch_upload``.

    Works identically from inside Modal containers and from external off-Modal clusters.
    """
    if local_rank_only and os.environ.get("LOCAL_RANK", "0") != "0":
        return
    local = Path(local_dir)
    remote = remote_dir.strip("/")
    volume = modal.Volume.from_name(volume_name)
    with volume.batch_upload(force=True) as batch:
        for entry in sorted(local.rglob("*")):
            if entry.is_file():
                rel = entry.relative_to(local).as_posix()
                dst = f"{remote}/{rel}" if remote else rel
                batch.put_file(str(entry), dst)
    # Only prune disk-lora adapter directories (never gpu-delta FFT chains), and never prune
    # at or after the latest keyframe while newer BPXZ deltas still depend on it.
    is_lora_dir = (local / "adapter_config.json").is_file()
    if is_lora_dir and prune_lora_keep > 0:
        is_keyframe = is_keyframe_lora_dir(local)
        if not _uploaded_versions or _uploaded_versions[-1][0] != remote:
            _uploaded_versions.append((remote, is_keyframe))
        latest_kf_idx = max(
            (i for i, (_, kf) in enumerate(_uploaded_versions) if kf),
            default=0,
        )
        prune_limit = min(
            max(0, len(_uploaded_versions) - prune_lora_keep), latest_kf_idx
        )
        for _ in range(prune_limit):
            stale, _ = _uploaded_versions.popleft()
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
    with _adapters_lock:
        mtime = _latest_mtime(target)
        last_started = _last_adapters_commit_started.get(volume_name, 0.0)
        if mtime > 0.0 and mtime < last_started:
            return
        started = _coarse_time()
        modal.Volume.from_name(volume_name).commit()
        _last_adapters_commit_started[volume_name] = started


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
    keep: int = 2,
    commit_volume: str | None = None,
) -> str:
    """Atomically stages PEFT adapter files into an immutable Volume v2 directory and returns the relative path.

    Writes `{adapter_id}/sampler_weights/.v{version:06d}-{tag}`, prunes older `.v*`
    directories beyond `keep`, commits `commit_volume` if given, and returns
    `"{adapter_id}/sampler_weights/.v{version:06d}-{tag}"`.
    """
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
    target = sw / f".v{version:06d}-{tag}"
    try:
        _copy_tree_parallel(src, staging)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    older = [
        entry
        for entry in sw.iterdir()
        if entry.is_dir() and entry.name.startswith(".v") and entry != target
    ]
    older.sort(key=lambda d: (d.stat().st_mtime_ns, d.name), reverse=True)
    for stale in older[keep - 1 :]:
        shutil.rmtree(stale, ignore_errors=True)

    if commit_volume is not None:
        _commit_adapters_volume(commit_volume, target)
    return f"{adapter_id}/sampler_weights/{target.name}"


# Backwards-compatible Miles 3-arg callback re-exports (canonical home: stitch.compat.miles).
from stitch.compat.miles import (  # noqa: E402, F401
    _remote_version_dir,
    commit_adapters,
    commit_versions,
    upload_versions,
)

_is_keyframe_lora_dir = is_keyframe_lora_dir
