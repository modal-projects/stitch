"""Stitch's engine container lifecycle: keeps one engine at the version and adapters the control service names."""

import contextlib
import json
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
        # In place: lora_name -> currently staged local immutable directory path.
        self._staged_dirs: dict[str, Path] = {}
        self._lock = threading.Lock()

    def _sync_one(self, rel: str, mode: str, engine: Engine) -> str | None:
        try:
            if mode == "in_place":
                self._sync_in_place(rel, engine)
            else:
                self._sync_snapshot(rel)
        except urllib.error.URLError:
            # SGLang itself is unreachable/dead: let the container exit and be replaced.
            raise
        except SGLangError as error:
            if error.status is None or error.status >= 500:
                # 5xx or internal SGLang failure blames the engine so it exits and is replaced.
                raise
            logger.warning("adapter %s rejected by SGLang: %s", rel, error)
            return str(error)
        except (OSError, ValueError, KeyError) as error:
            # Local adapter errors (missing files, broken symlink, corrupt version.json) stay isolated.
            logger.warning("adapter %s failed to stage: %s", rel, error)
            return str(error)
        return None

    def sync(
        self, hints: list[str] | None, mode: str, engine: Engine
    ) -> dict[str, str]:
        """Reloads the adapters Volume and applies changed (or all) adapters; returns per-adapter errors."""
        self.reload()
        self.local_root.mkdir(parents=True, exist_ok=True)
        targets = self._targets(hints, mode)
        errors: dict[str, str] = {}
        if len(targets) <= 1:
            for rel in targets:
                err = self._sync_one(rel, mode, engine)
                if err is not None:
                    errors[rel] = err
            return errors

        with ThreadPoolExecutor(max_workers=min(len(targets), 4)) as pool:
            futures = [
                (rel, pool.submit(self._sync_one, rel, mode, engine)) for rel in targets
            ]
            try:
                for rel, fut in futures:
                    err = fut.result()
                    if err is not None:
                        errors[rel] = err
            except BaseException:
                for _, fut in futures:
                    fut.cancel()
                raise
        return errors

    def _targets(self, hints: list[str] | None, mode: str) -> list[str]:
        if hints is not None:
            rels = []
            for hint in hints:
                p = Path(hint)
                rel = (
                    p.relative_to(self.local_root).as_posix()
                    if p.is_absolute() and p.is_relative_to(self.local_root)
                    else p.as_posix().lstrip("/")
                )
                if rel not in rels:
                    rels.append(rel)
            return rels
        # Full scan on initial open, late join, or Control restart.
        found: list[str] = []
        if not self.volume_root.exists():
            return found
        if mode == "in_place":
            for link in sorted(self.volume_root.glob("*/sampler_weights/latest")):
                if link.is_symlink() or link.is_dir():
                    found.append(link.relative_to(self.volume_root).as_posix())
            # Also clean up any adapter staged locally that was deleted while Control restarted.
            with self._lock:
                staged_keys = list(self._staged_dirs)
            for existing in staged_keys:
                if existing not in found:
                    found.append(existing)
        else:
            for entry in sorted(self.volume_root.glob("*/sampler_weights/*")):
                if entry.name.startswith("."):
                    continue
                if entry.is_dir() or entry.is_symlink():
                    found.append(entry.relative_to(self.volume_root).as_posix())
        return found

    def _sync_in_place(self, rel: str, engine: Engine) -> None:
        src_link = self.volume_root / rel
        if not src_link.exists() and not src_link.is_symlink():
            with self._lock:
                old_dir = self._staged_dirs.pop(rel, None)
            if old_dir is not None:
                engine.unload_lora(rel)
                if old_dir.exists():
                    shutil.rmtree(old_dir, ignore_errors=True)
            return

        if src_link.is_symlink():
            target_name = os.readlink(src_link)
            src_dir = src_link.parent / target_name
        else:
            src_dir = src_link
        if not src_dir.is_dir():
            raise FileNotFoundError(f"adapter directory missing on Volume: {src_dir}")

        local_dir = self.local_root / src_dir.relative_to(self.volume_root)
        self._copy_dir_once(src_dir, local_dir)
        version_file = local_dir / "version.json"
        if not version_file.is_file():
            raise FileNotFoundError(f"missing {version_file.name} in {local_dir}")
        weight_version = str(json.loads(version_file.read_text())["version"])

        engine.update_lora(rel, str(local_dir), weight_version)
        with self._lock:
            old_dir = self._staged_dirs.get(rel)
            self._staged_dirs[rel] = local_dir
        if old_dir is not None and old_dir != local_dir and old_dir.exists():
            shutil.rmtree(old_dir, ignore_errors=True)

    def _sync_snapshot(self, rel: str) -> None:
        src = self.volume_root / rel
        dst = self.local_root / rel
        if not src.exists() and not src.is_symlink():
            if dst.is_symlink() or dst.is_file():
                dst.unlink(missing_ok=True)
            elif dst.is_dir():
                shutil.rmtree(dst, ignore_errors=True)
            return
        real_src = src.parent / os.readlink(src) if src.is_symlink() else src
        self._copy_dir_once(real_src, dst)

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
        self.adapters_mode: str | None = None
        self._pending_hints: list[str] | None = []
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
        mode = reply.get("adapters_mode")
        if mode is not None:
            self.adapters_mode = mode
            new_id = reply["adapters_id"]
            new_seq = reply["adapters_seq"]
            hints = reply.get("adapter_hints")
            if new_id != self.target_adapters_id or hints is None:
                self._pending_hints = None
                self.target_adapters_id = new_id
                self.target_adapters_seq = new_seq
            elif new_seq > self.target_adapters_seq:
                if self._pending_hints is not None:
                    for h in hints:
                        if h not in self._pending_hints:
                            self._pending_hints.append(h)
                self.target_adapters_seq = new_seq

    def _needs_adapter_sync(self) -> bool:
        if self.adapters_mode is None or self.target_adapters_id is None:
            return False
        return (
            self.adapters_id != self.target_adapters_id
            or self.adapters_seq < self.target_adapters_seq
        )

    def _sync_adapters(self, *, commit: bool = True) -> tuple[int, str, dict[str, str]]:
        with self.newer:
            target_seq = self.target_adapters_seq
            target_id = self.target_adapters_id
            mode = self.adapters_mode
            hints = None if self._pending_hints is None else list(self._pending_hints)
            self._pending_hints = []
        assert target_id is not None and mode is not None
        errors: dict[str, str] = {}
        if self.adapter_stage is not None:
            errors = self.adapter_stage.sync(hints, mode, self.engine)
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
