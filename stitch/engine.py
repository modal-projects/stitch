"""Stitch's engine container lifecycle: keeps one engine at the version and adapters the control service names."""

import contextlib
import logging
import os
import shutil
import stat
import threading
import time
import urllib.error
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Protocol

import modal

from stitch.control import Clocks
from stitch.sglang import SGLangError

logger = logging.getLogger(__name__)


def _copy_chunk(src_fd: int, dst_fd: int, offset: int, length: int) -> None:
    remaining = length
    pos = offset
    while remaining > 0:
        data = os.pread(src_fd, remaining, pos)
        if not data:
            raise OSError(
                f"unexpected EOF at offset {pos} (expected {remaining} more bytes)"
            )
        view = memoryview(data)
        written = 0
        while written < len(view):
            n = os.pwrite(dst_fd, view[written:], pos + written)
            if n <= 0:
                raise OSError(f"short pwrite at offset {pos + written}")
            written += n
        pos += len(data)
        remaining -= len(data)


def _copy_small_file(src_file: Path, dst_file: Path, size: int, mode: int) -> None:
    src_fd = os.open(src_file, os.O_RDONLY)
    dst_fd = -1
    try:
        dst_fd = os.open(dst_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200)
        if size > 0:
            _copy_chunk(src_fd, dst_fd, 0, size)
        os.fchmod(dst_fd, mode)
    finally:
        if dst_fd >= 0:
            os.close(dst_fd)
        os.close(src_fd)


def _copy_tree_parallel(
    src: Path,
    dst: Path,
    *,
    chunk_bytes: int = 4 << 20,
    max_workers: int = 16,
) -> None:
    """Copies directory `src` into `dst` using parallel `os.pread`/`os.pwrite` chunks.

    Closes every source and destination FD before returning so Modal Volume v2 `reload()`
    never sees lingering open descriptors.
    """
    src = Path(src)
    dst = Path(dst)
    if not src.is_dir():
        raise FileNotFoundError(f"source directory does not exist: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    small_files: list[tuple[Path, Path, int, int]] = []
    large_files: list[tuple[Path, Path, int, int]] = []
    for dirpath, _dirnames, filenames in os.walk(src, followlinks=False):
        rel_dir = os.path.relpath(dirpath, src)
        dst_dir = dst if rel_dir == "." else dst / rel_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        for filename in filenames:
            src_file = Path(dirpath) / filename
            dst_file = dst_dir / filename
            st = src_file.stat()
            entry = (src_file, dst_file, st.st_size, stat.S_IMODE(st.st_mode))
            if st.st_size <= chunk_bytes:
                small_files.append(entry)
            else:
                large_files.append(entry)

    open_fds: list[int] = []
    tasks: list[tuple[Callable[..., None], tuple]] = [
        (_copy_small_file, entry) for entry in small_files
    ]
    try:
        for src_file, dst_file, size, mode in large_files:
            src_fd = os.open(src_file, os.O_RDONLY)
            open_fds.append(src_fd)
            dst_fd = os.open(
                dst_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200
            )
            open_fds.append(dst_fd)
            os.ftruncate(dst_fd, size)
            os.fchmod(dst_fd, mode)
            for off in range(0, size, chunk_bytes):
                tasks.append(
                    (_copy_chunk, (src_fd, dst_fd, off, min(chunk_bytes, size - off)))
                )

        if not tasks:
            return
        if len(tasks) == 1:
            fn, args = tasks[0]
            fn(*args)
            return

        with ThreadPoolExecutor(max_workers=min(max_workers, len(tasks))) as pool:
            futures = [pool.submit(fn, *args) for fn, args in tasks]
            try:
                for fut in futures:
                    fut.result()
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
    finally:
        for fd in open_fds:
            with contextlib.suppress(OSError):
                os.close(fd)


class Engine(Protocol):
    """What Stitch needs from an inference engine. `version` is -1 before the run's first sync."""

    version: int

    def start(self) -> None: ...

    def warm_up(self) -> None: ...

    def watch(self) -> None:
        """From here on, the engine exiting or failing its health checks ends the container."""

    def sync(self, versions: Path, publication: dict, version: int) -> dict:
        """Brings the engine up to `publication` under `versions` and labels its weights `version`.

        Must close every opened publication file before returning so a Modal Volume can reload.
        """

    def update_lora(
        self, lora_name: str, lora_path: str, weight_version: str
    ) -> dict: ...

    def unload_lora(self, lora_name: str) -> dict: ...

    def load(self) -> dict:
        """Requests running and queued across ranks, and slots."""

    def busy(self) -> bool:
        """Whether the engine currently has running or queued inference requests."""

    def abort_all(self) -> None: ...

    def stop(self) -> None: ...


class AdapterStage:
    """Stages multi-LoRA adapters from a private Volume mount onto local disk so SGLang holds no Volume FDs."""

    def __init__(
        self,
        local_root: Path,
        volume_root: Path,
        reload: Callable[[], None],
    ):
        self.local_root = Path(local_root)
        self.volume_root = Path(volume_root)
        self.reload = reload
        # Inflight: lora_name -> currently staged local physical directory path.
        self._staged_dirs: dict[str, Path] = {}
        # Snapshot: normalized rel path -> currently staged local physical directory path.
        self._snapshot_dirs: dict[str, Path] = {}
        self._lock = threading.Lock()

    def _rel_path(self, raw: str) -> str:
        p = Path(raw)
        if p.is_absolute():
            if p.is_relative_to(self.local_root):
                rel = p.relative_to(self.local_root).as_posix()
            elif p.is_relative_to(self.volume_root):
                rel = p.relative_to(self.volume_root).as_posix()
            else:
                rel = p.as_posix().lstrip("/")
        else:
            rel = p.as_posix().lstrip("/")
        if not rel or rel in (".", "..") or ".." in Path(rel).parts:
            raise ValueError(f"invalid adapter path: {raw!r}")
        return rel

    def _resolve_physical_dir(self, src: Path) -> tuple[Path, Path]:
        if not src.exists() and not src.is_symlink():
            raise FileNotFoundError(f"adapter directory missing on Volume: {src}")
        if src.is_symlink():
            target = Path(os.readlink(src))
            if target.is_absolute():
                if target.is_relative_to(self.local_root):
                    src_dir = self.volume_root / target.relative_to(self.local_root)
                else:
                    src_dir = target
            else:
                src_dir = src.parent / target
        else:
            src_dir = src
        vol_resolved = self.volume_root.resolve()
        src_resolved = src_dir.resolve()
        if not src_resolved.is_relative_to(vol_resolved):
            raise ValueError(
                f"adapter path escapes volume root: {src} -> {src_resolved}"
            )
        if not src_resolved.is_dir():
            raise FileNotFoundError(
                f"adapter directory missing on Volume: {src_resolved}"
            )
        rel_physical = src_resolved.relative_to(vol_resolved)
        return src_resolved, self.local_root / rel_physical

    def _sync_one(self, err_key: str, hint: dict, engine: Engine) -> str | None:
        try:
            if hint.get("lora_name") is not None:
                self._sync_inflight(hint, engine)
            else:
                self._sync_snapshot(hint)
        except urllib.error.URLError:
            # SGLang itself is unreachable/dead: let the container exit and be replaced.
            raise
        except SGLangError as error:
            if error.status is None or error.status >= 500:
                # 5xx or internal SGLang failure blames the engine so it exits and is replaced.
                raise
            logger.warning("adapter %s rejected by SGLang: %s", err_key, error)
            return str(error)
        except (OSError, ValueError, KeyError) as error:
            # Local adapter errors (missing files, broken symlink, bad path) stay isolated.
            logger.warning("adapter %s failed to stage: %s", err_key, error)
            return str(error)
        return None

    def sync(
        self,
        hints: list[dict] | None,
        inflight_adapters: dict[str, dict[str, str]] | None,
        engine: Engine,
    ) -> dict[str, str]:
        """Reloads the adapters Volume and applies changed (or all) adapters; returns per-adapter errors."""
        self.reload()
        self.local_root.mkdir(parents=True, exist_ok=True)
        work = self._work(hints, inflight_adapters)
        errors: dict[str, str] = {}
        if len(work) <= 1:
            for err_key, hint in work:
                err = self._sync_one(err_key, hint, engine)
                if err is not None:
                    errors[err_key] = err
            return errors

        with ThreadPoolExecutor(max_workers=min(len(work), 4)) as pool:
            futures = [
                (err_key, pool.submit(self._sync_one, err_key, hint, engine))
                for err_key, hint in work
            ]
            try:
                for err_key, fut in futures:
                    err = fut.result()
                    if err is not None:
                        errors[err_key] = err
            except BaseException:
                for _, fut in futures:
                    fut.cancel()
                raise
        return errors

    def _work(
        self,
        hints: list[dict] | None,
        inflight_adapters: dict[str, dict[str, str]] | None,
    ) -> list[tuple[str, dict]]:
        if hints is not None:
            # Deduplicate to the last hint per logical key so parallel workers never race on the same adapter.
            deduped: dict[tuple[str, str], tuple[str, dict]] = {}
            for hint in hints:
                lora_name = hint.get("lora_name")
                if lora_name is not None:
                    key = ("inflight", lora_name)
                    err_key = lora_name
                else:
                    raw_path = hint.get("path") or ""
                    try:
                        err_key = self._rel_path(raw_path)
                    except ValueError:
                        err_key = raw_path
                    key = ("snapshot", err_key)
                deduped.pop(key, None)
                deduped[key] = (err_key, hint)
            return list(deduped.values())

        # Full sync on initial open, late join, or Control restart.
        active_inflight = inflight_adapters or {}
        items: list[tuple[str, dict]] = []
        inflight_physical: set[Path] = set()
        for lora_name, info in sorted(active_inflight.items()):
            items.append(
                (
                    lora_name,
                    {
                        "lora_name": lora_name,
                        "path": info["path"],
                        "weight_version": info["weight_version"],
                        "withdrawn": False,
                    },
                )
            )
            with contextlib.suppress(OSError, ValueError):
                rel = self._rel_path(info["path"])
                _, local_dir = self._resolve_physical_dir(self.volume_root / rel)
                inflight_physical.add(local_dir)

        with self._lock:
            staged_keys = list(self._staged_dirs)
            snapshot_keys = list(self._snapshot_dirs)

        for existing in sorted(staged_keys):
            if existing not in active_inflight:
                items.append(
                    (
                        existing,
                        {
                            "lora_name": existing,
                            "path": None,
                            "weight_version": None,
                            "withdrawn": True,
                        },
                    )
                )

        scanned_snapshots: set[str] = set()
        if self.volume_root.exists():
            for entry in sorted(self.volume_root.glob("*/sampler_weights/*")):
                if entry.name.startswith("."):
                    continue
                if not (entry.is_dir() or entry.is_symlink()):
                    continue
                already_inflight = False
                with contextlib.suppress(OSError, ValueError):
                    _, local_dir = self._resolve_physical_dir(entry)
                    already_inflight = local_dir in inflight_physical
                if already_inflight:
                    continue
                rel = entry.relative_to(self.volume_root).as_posix()
                scanned_snapshots.add(rel)
                items.append(
                    (
                        rel,
                        {
                            "lora_name": None,
                            "path": rel,
                            "weight_version": None,
                            "withdrawn": False,
                        },
                    )
                )

        for existing_snap in sorted(snapshot_keys):
            if existing_snap in scanned_snapshots:
                continue
            src = self.volume_root / existing_snap
            if not src.exists() and not src.is_symlink():
                items.append(
                    (
                        existing_snap,
                        {
                            "lora_name": None,
                            "path": existing_snap,
                            "weight_version": None,
                            "withdrawn": True,
                        },
                    )
                )
        return items

    def _sync_inflight(self, hint: dict, engine: Engine) -> None:
        lora_name = hint["lora_name"]
        if hint.get("withdrawn"):
            with self._lock:
                old_dir = self._staged_dirs.pop(lora_name, None)
                still_used = old_dir is not None and (
                    old_dir in self._staged_dirs.values()
                    or old_dir in self._snapshot_dirs.values()
                )
            if old_dir is not None:
                engine.unload_lora(lora_name)
                if not still_used and old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
            return

        rel = self._rel_path(hint["path"])
        weight_version = str(hint["weight_version"])
        src_dir, local_dir = self._resolve_physical_dir(self.volume_root / rel)
        self._copy_dir_once(src_dir, local_dir)
        engine.update_lora(lora_name, str(local_dir), weight_version)
        with self._lock:
            old_dir = self._staged_dirs.get(lora_name)
            self._staged_dirs[lora_name] = local_dir
            prune_old = (
                old_dir is not None
                and old_dir != local_dir
                and old_dir not in self._staged_dirs.values()
                and old_dir not in self._snapshot_dirs.values()
            )
        if prune_old and old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)

    def _sync_snapshot(self, hint: dict) -> None:
        rel = self._rel_path(hint["path"])
        src = self.volume_root / rel
        if hint.get("withdrawn"):
            candidates: list[Path] = [self.local_root / rel]
            if src.exists() or src.is_symlink():
                with contextlib.suppress(OSError, ValueError):
                    _, phys_dir = self._resolve_physical_dir(src)
                    if phys_dir not in candidates:
                        candidates.append(phys_dir)
            with self._lock:
                prev_dir = self._snapshot_dirs.pop(rel, None)
                if prev_dir is not None and prev_dir not in candidates:
                    candidates.append(prev_dir)
                for alias in [
                    k for k, v in self._snapshot_dirs.items() if v in candidates
                ]:
                    del self._snapshot_dirs[alias]
                in_use = set(self._staged_dirs.values())
            for dst in candidates:
                if dst in in_use:
                    continue
                if dst.is_symlink() or dst.is_file():
                    dst.unlink(missing_ok=True)
                elif dst.is_dir():
                    shutil.rmtree(dst, ignore_errors=True)
            return

        src_dir, local_dir = self._resolve_physical_dir(src)
        self._copy_dir_once(src_dir, local_dir)
        with self._lock:
            self._snapshot_dirs[rel] = local_dir

    @staticmethod
    def _copy_dir_once(src: Path, dst: Path) -> None:
        if dst.is_dir():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(
            f".staging-{dst.name}-{os.getpid()}-{threading.get_ident()}"
        )
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        try:
            _copy_tree_parallel(src, tmp)
        except BaseException:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        try:
            os.replace(tmp, dst)
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)
            if not dst.is_dir():
                raise


class ControlClient:
    """The control service as one engine calls it: retries transient errors up to `clocks.patience`."""

    def __init__(self, service: "modal.cls.Obj", engine_id: str, clocks: Clocks):
        self.service, self.engine_id, self.clocks = service, engine_id, clocks

    def open(
        self,
        version: int,
        start_id: str | None,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        return self._call(
            self.service.open, version, start_id, adapters_seq, adapters_id, gpu
        )

    def next(
        self,
        version: int,
        seen: int,
        start_id: str | None,
        busy: bool = False,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        adapters_seen: int | None = None,
        adapters_seen_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        return self._call(
            self.service.next,
            version,
            seen,
            start_id,
            busy,
            adapters_seq,
            adapters_id,
            adapters_seen,
            adapters_seen_id,
            gpu,
        )

    def served(self, version: int, stats: dict, start_id: str) -> dict:
        return self._call(self.service.served, version, stats, start_id)

    def adapters_synced(
        self,
        seq: int,
        adapters_id: str,
        start_id: str | None,
        errors: dict[str, str] | None = None,
    ) -> dict:
        return self._call(
            self.service.adapters_synced, seq, adapters_id, start_id, errors
        )

    def fail(self, version: int) -> None:
        self._call(self.service.fail, version)

    def report_load(self, load: dict) -> None:
        # Not awaited: the next report follows in 15 s.
        self.service.report_load.spawn(self.engine_id, load)

    def leave(self) -> None:
        # Not waited on: a shutting-down container does not wait on the control service.
        self.service.leave.spawn(self.engine_id)

    def _call(self, method, *args):
        deadline = time.monotonic() + self.clocks.patience
        while True:
            try:
                # No cancel on timeout: cancelling a non-async input shuts the control container down.
                return method.spawn(self.engine_id, *args).get(
                    timeout=2 * self.clocks.wait
                )
            except modal.exception.ClientClosed:
                raise
            except (TimeoutError, modal.exception.Error):
                if time.monotonic() > deadline:
                    raise
                logger.warning(
                    "the control service did not answer, calling again", exc_info=True
                )
                time.sleep(2)


class EngineContainer:
    """One engine's container loop: opens at the head and adapters, then follows every subsequent update."""

    def __init__(
        self,
        engine: Engine,
        control: ControlClient,
        versions: Path,
        reload: Callable[[], None],
        adapter_stage: AdapterStage | None = None,
        gpu: str | None = None,
    ):
        self.engine, self.control, self.versions = engine, control, versions
        self.reload = reload
        self.adapter_stage = adapter_stage
        self.gpu = gpu
        self.head = engine.version
        self.publication: dict | None = None
        self.start_id: str | None = None
        self.applied: tuple[int, str | None] = (engine.version, None)
        self.view_head: int | None = None
        self.adapters_seq: int = 0
        self.adapters_id: str | None = None
        self.target_adapters_seq: int = 0
        self.target_adapters_id: str | None = None
        self.adapters_active: bool = False
        self._pending_hints: list[dict] | None = []
        self._pending_inflight: dict[str, dict[str, str]] | None = None
        self.newer = threading.Condition()
        self.exiting = False

    def enter(self) -> None:
        """For @modal.enter: Modal routes traffic to the container only once this returns."""
        self.engine.start()
        self.engine.warm_up()
        self.open()
        self.engine.watch()
        for loop in (self.listen, self.follow):
            threading.Thread(
                target=self._run_or_exit, args=(loop,), daemon=True
            ).start()
        threading.Thread(target=self.report, daemon=True).start()

    def report(self) -> None:
        """Reports SGLang's current running/queued/slots load to Control every 15 s."""
        while not self.exiting:
            try:
                self.control.report_load(self.engine.load())
            except Exception:
                logger.warning("could not report this engine's load", exc_info=True)
            time.sleep(15)

    def exit(self) -> None:
        self.exiting = True
        with contextlib.suppress(Exception):
            self.control.leave()
        self.engine.stop()

    def open(self) -> None:
        """Catches up to the head and adapters until the control service opens this engine for traffic."""
        while True:
            reply = _raise_on_exit(
                self.control.open(
                    *self.applied,
                    adapters_seq=self.adapters_seq,
                    adapters_id=self.adapters_id,
                    gpu=self.gpu,
                )
            )
            self._record_reply(reply)
            if reply["open"]:
                return
            if self.head > self.engine.version:
                self._catch_up()
            if self._needs_adapter_sync():
                self._sync_adapters()

    def listen(self) -> None:
        """Keeps one heartbeat call open to the control service, also while applying; wakes `follow`."""
        while True:
            version, start_id = self.applied
            busy = False
            with contextlib.suppress(Exception):
                busy = self.engine.busy()
            with self.newer:
                adapters_seq, adapters_id = self.adapters_seq, self.adapters_id
                seen_seq, seen_id = self.target_adapters_seq, self.target_adapters_id
            reply = _raise_on_exit(
                self.control.next(
                    version,
                    self.head,
                    start_id,
                    busy=busy,
                    adapters_seq=adapters_seq,
                    adapters_id=adapters_id,
                    adapters_seen=seen_seq,
                    adapters_seen_id=seen_id,
                    gpu=self.gpu,
                )
            )
            with self.newer:
                self._record_reply(reply)
                self.newer.notify_all()

    def follow(self) -> None:
        """Applies publications and adapter updates whenever Control advances."""
        while True:
            with self.newer:
                self.newer.wait_for(
                    lambda: (
                        self.head > self.engine.version or self._needs_adapter_sync()
                    )
                )
            if self.head > self.engine.version:
                version, stats = self._catch_up()
                _raise_on_exit(self.control.served(version, stats, self.applied[1]))
            with self.newer:
                needs_adapters = self._needs_adapter_sync()
            if needs_adapters:
                seq, aid, errors = self._sync_adapters(commit=False)
                _raise_on_exit(
                    self.control.adapters_synced(
                        seq, aid, self.applied[1], errors=errors or None
                    )
                )
                with self.newer:
                    self.adapters_id = aid
                    self.adapters_seq = seq

    def _record_reply(self, reply: dict) -> None:
        self.start_id = reply.get("start_id") or self.start_id
        self.head, self.publication = reply["head"], reply["publication"]
        if reply.get("adapters_active"):
            self.adapters_active = True
            new_id = reply["adapters_id"]
            new_seq = reply["adapters_seq"]
            hints = reply.get("adapter_hints")
            if new_id != self.target_adapters_id or hints is None:
                self._pending_hints = None
                raw_inflight = reply.get("inflight_adapters")
                self._pending_inflight = (
                    {k: dict(v) for k, v in raw_inflight.items()}
                    if isinstance(raw_inflight, dict)
                    else {}
                )
                self.target_adapters_id = new_id
                self.target_adapters_seq = new_seq
            elif new_seq > self.target_adapters_seq:
                if self._pending_hints is not None:
                    self._pending_hints.extend(hints)
                elif self._pending_inflight is not None:
                    for h in hints:
                        if (name := h.get("lora_name")) is not None:
                            if h.get("withdrawn"):
                                self._pending_inflight.pop(name, None)
                            else:
                                self._pending_inflight[name] = {
                                    "path": h["path"],
                                    "weight_version": h["weight_version"],
                                }
                self.target_adapters_seq = new_seq

    def _needs_adapter_sync(self) -> bool:
        if not self.adapters_active or self.target_adapters_id is None:
            return False
        return (
            self.adapters_id != self.target_adapters_id
            or self.adapters_seq < self.target_adapters_seq
        )

    def _sync_adapters(self, *, commit: bool = True) -> tuple[int, str, dict[str, str]]:
        with self.newer:
            target_seq = self.target_adapters_seq
            target_id = self.target_adapters_id
            hints = None if self._pending_hints is None else list(self._pending_hints)
            inflight = (
                None
                if self._pending_inflight is None
                else {k: dict(v) for k, v in self._pending_inflight.items()}
            )
            self._pending_hints = []
            self._pending_inflight = None
        assert target_id is not None
        errors: dict[str, str] = {}
        if self.adapter_stage is not None:
            errors = self.adapter_stage.sync(hints, inflight, self.engine)
        if commit:
            with self.newer:
                self.adapters_id = target_id
                self.adapters_seq = target_seq
        return target_seq, target_id, errors

    def _run_or_exit(self, loop: Callable[[], None]) -> None:
        try:
            loop()
        except BaseException:
            if self.exiting:
                return
            logger.exception("this engine cannot follow the run")
            with contextlib.suppress(Exception):
                self.engine.abort_all()
            from autoinference_utils.endpoint import terminate_container

            terminate_container()

    def _catch_up(self) -> tuple[int, dict]:
        start_id, head, publication = self.start_id, self.head, self.publication
        if publication is None:
            raise RuntimeError(f"the run's version {head} names no publication")
        # Reload only when a new start or newer version needs a fresh Volume view.
        reload_s = 0.0
        if (
            start_id != self.applied[1]
            or self.view_head is None
            or head > self.view_head
        ):
            t0 = time.monotonic()
            self.reload()
            reload_s = time.monotonic() - t0
            self.view_head = head
        try:
            stats = self.engine.sync(self.versions, publication, head)
        except Exception as error:
            if not self.exiting:
                with contextlib.suppress(Exception):
                    self.control.fail(head)
            raise RuntimeError(f"version {head}: {error}") from error
        stats = {**stats, "volume_reload_s": reload_s}
        self.applied = (head, start_id)
        logger.info("version %d: %s", head, stats)
        return head, stats


def _raise_on_exit(reply: dict) -> dict:
    if "exit" in reply:
        raise RuntimeError(f"the control service ended this engine: {reply['exit']}")
    return reply
