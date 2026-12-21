"""Trainer-side Modal hooks used with Stitch."""

import json
import logging
import os
import queue
import secrets
import shutil
import struct
import threading
import time
from collections import deque
from pathlib import Path

import modal

from stitch.engine import _BPXZ_MAGICS, _copy_tree_parallel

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


def commit_versions(args, version_dir: str, rollout_engines) -> None:
    """Miles' post-write hook on every rank: LOCAL_RANK 0 commits the versions Volume per node."""
    if os.environ.get("LOCAL_RANK", "0") == "0":
        modal.Volume.from_name(os.environ["STITCH_VERSIONS_VOLUME"]).commit()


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


def _is_keyframe_lora_dir(directory: Path) -> bool:
    """True iff every `.bpxz` shard in `directory` is a standalone keyframe (`base_rel is None`)."""
    for path in directory.iterdir():
        if not path.name.endswith(".bpxz") or not path.is_file():
            continue
        try:
            with open(path, "rb") as f:
                head = f.read(12)
                if len(head) < 12 or head[:8] not in _BPXZ_MAGICS:
                    return False
                (meta_len,) = struct.unpack("<I", head[8:12])
                if meta_len == 0 or meta_len > (1 << 20):
                    return False
                meta = json.loads(f.read(meta_len).decode("utf-8"))
        except (OSError, ValueError):
            return False
        if meta.get("base_rel") is not None:
            return False
    return True


def upload_versions(args, version_dir: str, rollout_engines) -> None:
    """Uploads a locally staged version directory to STITCH_VERSIONS_VOLUME (Volume v2) via batch_upload."""
    if os.environ.get("LOCAL_RANK", "0") != "0":
        return
    local = Path(version_dir)
    prefix = os.environ.get("STITCH_VERSIONS_PREFIX", "").strip("/")
    remote_dir = _remote_version_dir(args, local, prefix)
    volume = modal.Volume.from_name(os.environ["STITCH_VERSIONS_VOLUME"])
    with volume.batch_upload(force=True) as batch:
        for entry in sorted(local.rglob("*")):
            if entry.is_file():
                rel = entry.relative_to(local).as_posix()
                dst = f"{remote_dir}/{rel}" if remote_dir else rel
                batch.put_file(str(entry), dst)
    # Only prune disk-lora adapter directories (never gpu-delta FFT chains), and never prune
    # at or after the latest plain keyframe while newer BPXZ deltas still depend on it.
    is_lora_dir = (local / "adapter_config.json").is_file()
    keep = int(os.environ.get("STITCH_VERSIONS_KEEP", str(_DEFAULT_VERSIONS_KEEP)))
    if is_lora_dir and keep > 0:
        is_keyframe = _is_keyframe_lora_dir(local)
        if not _uploaded_versions or _uploaded_versions[-1][0] != remote_dir:
            _uploaded_versions.append((remote_dir, is_keyframe))
        latest_kf_idx = max(
            (i for i, (_, kf) in enumerate(_uploaded_versions) if kf),
            default=0,
        )
        prune_limit = min(max(0, len(_uploaded_versions) - keep), latest_kf_idx)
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
    # Volume v2 FUSE commit covers every write on this container before commit() started; skip if an earlier
    # finished commit already covers the files and parent-dir link switch or deletion (accounting for coarse mtime).
    with _adapters_lock:
        mtime = _latest_mtime(target)
        last_started = _last_adapters_commit_started.get(volume_name, 0.0)
        if mtime > 0.0 and mtime < last_started:
            return
        started = _coarse_time()
        modal.Volume.from_name(volume_name).commit()
        _last_adapters_commit_started[volume_name] = started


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
