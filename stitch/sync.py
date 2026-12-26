"""Trainer-agnostic high-level sync classes: ``GpuDeltaSync``, ``LoraSync``, ``MultiLoraSync``.

Any PyTorch trainer (Loom, Miles, veRL, TorchTitan, or custom) integrates with
Stitch by streaming its owned canonical HF tensors bucket-by-bucket into one of
these three classes:

- ``GpuDeltaSync``: Full-weight FFT updates via ``miles_gpu_delta.trainer.publisher.GpuDeltaPublisher``
- ``LoraSync``: Single-LoRA adapter updates via ``stitch.lora`` (``BPXZ0002`` or safetensors)
- ``MultiLoraSync``: Multi-tenant / multi-slot LoRA updates via ``POST /adapters``

All three work on single-GPU (non-distributed) and multi-node distributed
trainers, and automatically select mounted Modal Volume v2 ``commit()`` vs.
off-Modal ``batch_upload()``.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from stitch.client import StitchClient
from stitch.lora import (
    BpxzShardEncoder,
    PinnedStagingBuffer,
    is_keyframe_lora_dir,
    write_safetensors_file,
)
from stitch.trainer import (
    _commit_adapters_volume,
    _validate_adapter_id,
    commit_volume,
    is_mounted_volume_path,
    upload_dir,
)

if TYPE_CHECKING:
    import torch

UploadMode = Literal["auto", "commit", "batch_upload", "none"]
LoraCodec = Literal["auto", "bpxz", "safetensors"]


def _resolve_lora_codec(
    codec: LoraCodec, capabilities: Mapping[str, Any]
) -> Literal["bpxz", "safetensors"]:
    if codec in ("bpxz", "safetensors"):
        return codec
    lora_codecs = capabilities.get("lora_codecs")
    if lora_codecs is None:
        return "bpxz"
    return "bpxz" if "bpxz0002" in lora_codecs else "safetensors"


# ---------------------------------------------------------------------------
# Lightweight torch.distributed helpers (single-rank safe; zero Miles deps)
# ---------------------------------------------------------------------------


def _dist_active(process_group: Any) -> bool:
    if process_group is not None:
        return True
    try:
        import torch.distributed as dist

        return dist.is_initialized()
    except ImportError:
        return False


def _dist_rank(process_group: Any) -> int:
    if not _dist_active(process_group):
        return 0
    import torch.distributed as dist

    return dist.get_rank(process_group)


def _dist_world_size(process_group: Any) -> int:
    if not _dist_active(process_group):
        return 1
    import torch.distributed as dist

    return dist.get_world_size(process_group)


def _dist_barrier(process_group: Any) -> None:
    if not _dist_active(process_group):
        return
    import torch.distributed as dist

    dist.barrier(group=process_group)


def _dist_broadcast_obj(value: Any, process_group: Any) -> Any:
    if not _dist_active(process_group):
        return value
    import torch.distributed as dist

    box = [value]
    dist.broadcast_object_list(box, src=0, group=process_group)
    return box[0]


def _dist_on_root(action: Callable[[], Any], process_group: Any) -> Any:
    if not _dist_active(process_group):
        return action()
    import torch.distributed as dist

    result: list[dict[str, Any] | None] = [None]
    if dist.get_rank(process_group) == 0:
        try:
            result[0] = {"value": action()}
        except Exception as exc:
            result[0] = {"error": f"{type(exc).__name__}: {exc}"}
    dist.broadcast_object_list(result, src=0, group=process_group)
    payload = result[0]
    assert payload is not None
    if "error" in payload:
        raise RuntimeError(payload["error"])
    return payload["value"]


def _resolve_upload_mode(
    upload_mode: UploadMode, local_root: Path, volume_name: str | None
) -> Literal["commit", "batch_upload", "none"]:
    if volume_name is None or upload_mode == "none":
        return "none"
    if upload_mode in ("commit", "batch_upload"):
        return upload_mode
    return "commit" if is_mounted_volume_path(local_root) else "batch_upload"


def _sync_dir_to_volume(
    local_dir: Path,
    local_root: Path,
    *,
    volume_name: str | None,
    prefix: str,
    upload_mode: UploadMode,
    process_group: Any,
    commit: Callable[[], None] | None = None,
    coalesce_adapters: bool = False,
    prune_lora_keep: int = 0,
) -> None:
    """Make ``local_dir`` visible to Stitch engines across all trainer nodes."""
    is_local_root = os.environ.get("LOCAL_RANK", "0") == "0"
    if commit is not None:
        if is_local_root:
            commit()
        _dist_barrier(process_group)
        return
    mode = _resolve_upload_mode(upload_mode, local_root, volume_name)
    if mode == "none" or volume_name is None:
        _dist_barrier(process_group)
        return
    if mode == "commit":
        if is_local_root:
            if coalesce_adapters:
                _commit_adapters_volume(volume_name, local_dir)
            else:
                commit_volume(volume_name, local_rank_only=False)
    elif mode == "batch_upload":
        if is_local_root:
            rel = local_dir.resolve().relative_to(local_root.resolve()).as_posix()
            clean_prefix = prefix.strip("/")
            remote = f"{clean_prefix}/{rel}" if clean_prefix else rel
            upload_dir(
                local_dir,
                remote,
                volume_name,
                local_rank_only=False,
                prune_lora_keep=prune_lora_keep,
            )
    # Every node must finish its commit/upload before rank 0 notifies Stitch Control.
    _dist_barrier(process_group)


class _BaseSync:
    """Shared Control API client, start state, and autoscaler feedback methods."""

    def __init__(
        self,
        control_url: str,
        *,
        process_group: Any = None,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
        start_id: str | None = None,
        start_version: int | None = None,
        head_version: int | None = None,
        inference_url: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        self.client = StitchClient(
            control_url,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
        )
        self._process_group = process_group
        self.inference_url: str | None = inference_url
        self.capabilities: dict[str, Any] = dict(capabilities) if capabilities else {}
        self._start_version: int | None = start_version
        self._start_id: str | None = start_id
        self._head_version: int | None = (
            head_version if head_version is not None else start_version
        )

    @property
    def start_id(self) -> str | None:
        return self._start_id

    @property
    def head_version(self) -> int | None:
        return self._head_version

    def attach(
        self,
        start_id: str,
        *,
        start_version: int = -1,
        head_version: int | None = None,
        inference_url: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        """Attach to an already-started Stitch pool without issuing ``POST /start``."""
        self._start_id = start_id
        self._start_version = start_version
        self._head_version = (
            start_version if head_version is None else head_version
        )
        if inference_url is not None:
            self.inference_url = inference_url
        if capabilities is not None:
            self.capabilities = dict(capabilities)

    def refresh_capabilities(self) -> dict[str, Any]:
        """Fetch and broadcast ``GET /info`` capabilities and inference URL."""
        info = _dist_on_root(self.client.info, self._process_group)
        if info.get("inference_url"):
            self.inference_url = info["inference_url"]
        self.capabilities = dict(info.get("capabilities") or {})
        return self.capabilities

    def report_steps(self, seconds: float, waited: float, consumed: int) -> dict:
        """Reports one trainer step to Stitch's autoscaler (rank 0 only)."""
        if _dist_rank(self._process_group) != 0:
            return {}
        return self.client.report_steps(seconds, waited, consumed)

    def report_load(
        self,
        produced: int | None = None,
        *,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> dict:
        """Reports rollout load to Stitch's autoscaler and returns capacity (rank 0 only)."""
        if _dist_rank(self._process_group) != 0:
            return {}
        return self.client.report_load(produced, held=held, lifetime=lifetime)


# ---------------------------------------------------------------------------
# 1. GpuDeltaSync (FFT)
# ---------------------------------------------------------------------------


class GpuDeltaSyncSession:
    """Active FFT publish handle yielded by ``GpuDeltaSync.publish()``."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.announcement: dict[str, Any] | None = None
        self.barrier: dict[str, Any] | None = None
        self.metrics: dict[str, float] | None = None

    def submit_bucket(self, bucket: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Push one bucket of canonical ``(hf_name, gpu_tensor)`` pairs owned by this rank."""
        self._inner.submit_bucket(bucket)

    def submit(self, name: str, tensor: torch.Tensor) -> None:
        """Push a single canonical ``(hf_name, gpu_tensor)`` pair owned by this rank."""
        self._inner.submit(name, tensor)


class GpuDeltaSync(_BaseSync):
    """High-level trainer-agnostic FFT sync backed by ``miles-gpu-delta``.

    Each rank streams only the canonical HF tensors it owns via
    ``with sync.publish(version) as pub: pub.submit_bucket(...)``. Behind the
    scenes, ``GpuDeltaSync`` runs the full GPU-delta pipeline (SWAR Triton
    XOR/count, GAP-Zstd, 3-stage 256 MiB streaming, NUMA SHA-256), commits or
    uploads to Modal Volume v2 across all trainer nodes, waits for Stitch's
    ``/versions`` barrier, and commits the rolling baseline only on success.
    """

    def __init__(
        self,
        control_url: str,
        hf_checkpoint: str | Path,
        versions_dir: str | Path,
        *,
        versions_volume: str | None = None,
        versions_prefix: str = "",
        upload_mode: UploadMode = "auto",
        commit: Callable[[], None] | None = None,
        process_group: Any = None,
        buffer_size: int = 512 << 20,
        codec: str | None = None,
        initial_sync_codec: str | None = None,
        frame_bytes: int | None = None,
        keep_hf_base: bool | None = None,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
        start_id: str | None = None,
        start_version: int | None = None,
        head_version: int | None = None,
        inference_url: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            control_url,
            process_group=process_group,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
            start_id=start_id,
            start_version=start_version,
            head_version=head_version,
            inference_url=inference_url,
            capabilities=capabilities,
        )
        from miles_gpu_delta.trainer.publisher import GpuDeltaPublisher

        self._versions_dir = Path(versions_dir)
        self._versions_volume = versions_volume
        self._versions_prefix = versions_prefix.strip("/")
        self._upload_mode: UploadMode = upload_mode
        self._commit = commit
        self._publisher = GpuDeltaPublisher(
            hf_checkpoint=hf_checkpoint,
            output_dir=self._versions_dir,
            process_group=process_group,
            buffer_size=buffer_size,
            codec=codec,
            initial_sync_codec=initial_sync_codec,
            frame_bytes=frame_bytes,
            keep_hf_base=keep_hf_base,
            on_publish=self._sync_version_dir,
        )

    @property
    def publisher(self) -> Any:
        return self._publisher

    @property
    def plan(self) -> dict[str, dict]:
        return self._publisher.plan

    def _sync_version_dir(self, version_dir: Path) -> None:
        _sync_dir_to_volume(
            version_dir,
            self._versions_dir,
            volume_name=self._versions_volume,
            prefix=self._versions_prefix,
            upload_mode=self._upload_mode,
            process_group=self._process_group,
            commit=self._commit,
        )

    def start(
        self,
        iter_owned_buckets: Callable[[], Iterable[Iterable[tuple[str, torch.Tensor]]]]
        | None = None,
        *,
        version: int = -1,
        publication: dict[str, Any] | None = None,
    ) -> str:
        """Initialize the canonical plan, optionally capture the baseline, and call ``POST /start``.

        Use ``version=-1`` (default) for a fresh run starting on the base
        checkpoint (engines open immediately without syncing). Pass a non-negative
        ``version`` with its ``publication`` dict when resuming from a previously
        published version.
        """
        if version >= 0 and publication is None:
            raise ValueError(
                "version >= 0 requires publication (use version=-1 to start on the base checkpoint)"
            )
        self._publisher.initialize()
        if iter_owned_buckets is not None:
            self._publisher.capture_baseline(iter_owned_buckets)

        def _start_on_root() -> dict[str, Any]:
            info = self.client.info()
            caps = info.get("capabilities") or {}
            if caps and not caps.get("gpu_delta", True):
                raise RuntimeError(
                    f"Stitch control endpoint does not advertise gpu_delta support: {caps}"
                )
            reply = self.client.start(
                version,
                kind="gpu_delta",
                **({"publication": publication} if publication is not None else {}),
            )
            return {
                "inference_url": reply.get("inference_url") or info["inference_url"],
                "start_id": reply["start_id"],
                "capabilities": caps,
            }

        started = _dist_on_root(_start_on_root, self._process_group)
        self.inference_url = started["inference_url"]
        self.capabilities = started["capabilities"]
        self._start_version = version
        self._start_id = started["start_id"]
        self._head_version = version
        return self.inference_url

    @contextmanager
    def publish(self, version: int) -> Iterator[GpuDeltaSyncSession]:
        """Stream owned canonical HF buckets for ``version``, wait for Stitch barrier, and commit baseline."""
        if (
            self._start_id is None
            or self._start_version is None
            or self._head_version is None
        ):
            raise RuntimeError("Call start() before publish()")
        with self._publisher.publish(version) as inner:
            session = GpuDeltaSyncSession(inner)
            yield session
        # Inner context exited cleanly: shards are sealed and committed/uploaded to Volume v2.
        # Announcement paths are always relative to RunConfig.versions (versions_prefix is only for batch_upload).
        ann = dict(inner.announcement)
        base_version = self._head_version
        start_version = self._start_version
        start_id = self._start_id
        barrier = _dist_on_root(
            lambda: self.client.publish_version(
                version,
                start=start_version,
                start_id=start_id,
                publication=ann,
                base_version=base_version,
            ),
            self._process_group,
        )
        # Advance the rolling baseline only after Stitch confirms activation.
        self._publisher.commit()
        self._head_version = version
        session.announcement = ann
        session.barrier = barrier
        session.metrics = {**(inner.metrics or {})}

    def publish_module(self, version: int, module: Any) -> GpuDeltaSyncSession:
        """Convenience 1-liner for single-GPU HuggingFace ``nn.Module`` trainers."""
        if not self._publisher._baseline_captured:
            self._publisher.capture_baseline(lambda: [list(module.named_parameters())])
        with self.publish(version) as session:
            session.submit_bucket(module.named_parameters())
        return session

    def close(self) -> None:
        self._publisher.close()


# ---------------------------------------------------------------------------
# 2. LoraSync (Single-LoRA)
# ---------------------------------------------------------------------------


class LoraSyncSession:
    """Active single-LoRA publish handle yielded by ``LoraSync.publish()``."""

    def __init__(self, stager: PinnedStagingBuffer) -> None:
        self._stager = stager
        self._tensors: dict[str, torch.Tensor] = {}
        self.publication: dict[str, Any] | None = None
        self.barrier: dict[str, Any] | None = None
        self.metrics: dict[str, float] | None = None

    def submit_bucket(self, bucket: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Stage a bucket of PEFT ``(name, tensor)`` pairs owned by this rank."""
        for name, tensor in bucket:
            if name in self._tensors:
                raise ValueError(f"Duplicate LoRA tensor {name!r} in publish()")
            self._tensors[name] = self._stager.stage(tensor)

    def submit(self, name: str, tensor: torch.Tensor) -> None:
        """Stage a single PEFT ``(name, tensor)`` pair owned by this rank."""
        self.submit_bucket(((name, tensor),))


def _prune_old_lora_dirs(
    parent: Path,
    keep: int,
    *,
    prefix: str = "v",
    exclude: Path | None = None,
) -> None:
    """Keyframe-safe pruning of older LoRA version directories under ``parent``."""
    if keep < 1 or not parent.is_dir():
        return
    entries = sorted(
        (
            d
            for d in parent.iterdir()
            if d.is_dir() and d.name.startswith(prefix) and d != exclude
        ),
        key=lambda d: (d.stat().st_mtime_ns, d.name),
    )
    if exclude is not None:
        entries.append(exclude)
    if len(entries) <= keep:
        return
    latest_kf_idx = max(
        (i for i, d in enumerate(entries) if is_keyframe_lora_dir(d)),
        default=0,
    )
    prune_limit = min(max(0, len(entries) - keep), latest_kf_idx)
    for stale in entries[:prune_limit]:
        shutil.rmtree(stale, ignore_errors=True)


class LoraSync(_BaseSync):
    """High-level trainer-agnostic single-LoRA sync (``kind='lora'``).

    Supports rank-sharded exports (each rank writes only its owned tensors),
    reusable ``PinnedStagingBuffer`` D2H staging, zero-copy ``writev``, and
    ``BPXZ0002`` compressed keyframes + byte-plane deltas.
    """

    def __init__(
        self,
        control_url: str,
        versions_dir: str | Path,
        *,
        lora_name: str = "stitch_lora",
        versions_volume: str | None = None,
        versions_prefix: str = "",
        upload_mode: UploadMode = "auto",
        commit: Callable[[], None] | None = None,
        codec: LoraCodec = "auto",
        keyframe_interval: int = 32,
        bpxz_min_bytes: int = 16 << 20,
        keep: int = 16,
        process_group: Any = None,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
        start_id: str | None = None,
        start_version: int | None = None,
        head_version: int | None = None,
        inference_url: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            control_url,
            process_group=process_group,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
            start_id=start_id,
            start_version=start_version,
            head_version=head_version,
            inference_url=inference_url,
            capabilities=capabilities,
        )
        if codec not in ("auto", "bpxz", "safetensors"):
            raise ValueError(
                f"Unsupported LoRA codec {codec!r}; expected 'auto', 'bpxz', or 'safetensors'"
            )
        self._lora_name = lora_name
        self._versions_dir = Path(versions_dir)
        self._versions_volume = versions_volume
        self._versions_prefix = versions_prefix.strip("/")
        self._upload_mode: UploadMode = upload_mode
        self._commit = commit
        self._codec: LoraCodec = codec
        self._keep = keep
        self._stager = PinnedStagingBuffer()
        self._encoder = BpxzShardEncoder(
            enabled=(codec != "safetensors"),
            min_bytes=bpxz_min_bytes,
            keyframe_interval=keyframe_interval,
        )

    @property
    def lora_name(self) -> str:
        return self._lora_name

    def start(
        self, *, version: int = -1, publication: dict[str, Any] | None = None
    ) -> str:
        """Start or resume the Stitch pool in single-LoRA mode.

        Use ``version=-1`` (default) for a fresh run (engines open immediately on
        the base checkpoint before step-1 LoRA publish). Pass ``version >= 0``
        with its ``publication`` dict when resuming from a saved LoRA version.
        """
        if version >= 0 and publication is None:
            raise ValueError(
                "version >= 0 requires publication (use version=-1 to start on the base checkpoint)"
            )

        def _start_on_root() -> dict[str, Any]:
            info = self.client.info()
            reply = self.client.start(
                version,
                kind="gpu_delta" if publication is None else "lora",
                **({"publication": publication} if publication is not None else {}),
            )
            return {
                "inference_url": reply.get("inference_url") or info["inference_url"],
                "start_id": reply["start_id"],
                "capabilities": info.get("capabilities") or {},
            }

        started = _dist_on_root(_start_on_root, self._process_group)
        self.inference_url = started["inference_url"]
        self.capabilities = started["capabilities"]
        self._start_version = version
        self._start_id = started["start_id"]
        self._head_version = version
        return self.inference_url

    @contextmanager
    def publish(
        self,
        version: int,
        *,
        adapter_config: Mapping[str, Any],
        force_keyframe: bool = False,
    ) -> Iterator[LoraSyncSession]:
        """Stage owned PEFT tensors for ``version``, write shard + config, commit/upload, and barrier."""
        if (
            self._start_id is None
            or self._start_version is None
            or self._head_version is None
        ):
            raise RuntimeError("Call start() before publish()")
        started = time.monotonic()
        self._stager.reset()
        session = LoraSyncSession(self._stager)
        yield session
        self._stager.synchronize()

        rank = _dist_rank(self._process_group)
        world = _dist_world_size(self._process_group)
        version_name = f"v{version:06d}"
        version_dir = self._versions_dir / version_name
        if rank == 0:
            version_dir.mkdir(parents=True, exist_ok=True)
        _dist_barrier(self._process_group)

        written_bytes = 0
        is_keyframe = True
        if session._tensors:
            shard_name = (
                "adapter_model.safetensors"
                if world == 1
                else f"adapter_model-r{rank:05d}.safetensors"
            )
            effective_codec = _resolve_lora_codec(self._codec, self.capabilities)
            if effective_codec == "bpxz":
                out_path, is_keyframe = self._encoder.write_shard(
                    version_dir,
                    version_name,
                    shard_name,
                    session._tensors,
                    force_keyframe=force_keyframe,
                )
            else:
                out_path = version_dir / shard_name
                write_safetensors_file(out_path, session._tensors)
            written_bytes = out_path.stat().st_size

        _dist_barrier(self._process_group)
        # Write adapter_config.json LAST as the completion marker.
        if rank == 0:
            cfg_path = version_dir / "adapter_config.json"
            cfg_path.write_text(
                json.dumps(dict(adapter_config), indent=2), encoding="utf-8"
            )
            _prune_old_lora_dirs(
                self._versions_dir, self._keep, prefix="v", exclude=version_dir
            )
        _dist_barrier(self._process_group)
        export_s = time.monotonic() - started

        try:
            t_io = time.monotonic()
            _sync_dir_to_volume(
                version_dir,
                self._versions_dir,
                volume_name=self._versions_volume,
                prefix=self._versions_prefix,
                upload_mode=self._upload_mode,
                process_group=self._process_group,
                commit=self._commit,
                prune_lora_keep=self._keep,
            )
            sync_io_s = time.monotonic() - t_io

            publication = {
                "kind": "lora",
                "lora_name": self._lora_name,
                "path": version_name,
            }
            base_version = self._head_version
            start_version = self._start_version
            start_id = self._start_id
            t_barrier = time.monotonic()
            barrier = _dist_on_root(
                lambda: self.client.publish_version(
                    version,
                    start=start_version,
                    start_id=start_id,
                    publication=publication,
                    base_version=base_version,
                ),
                self._process_group,
            )
            barrier_s = time.monotonic() - t_barrier
        except Exception:
            self._encoder.reset()
            raise
        self._head_version = version
        session.publication = publication
        session.barrier = barrier
        session.metrics = {
            "export_s": export_s,
            "sync_io_s": sync_io_s,
            "barrier_s": barrier_s,
            "wire_bytes": float(written_bytes),
            "is_keyframe": float(is_keyframe),
        }


# ---------------------------------------------------------------------------
# 3. MultiLoraSync (Multi-tenant / Multi-slot adapters)
# ---------------------------------------------------------------------------


class MultiLoraSync(_BaseSync):
    """High-level trainer-agnostic multi-LoRA sync (``kind='adapters'``).

    Manages per-``adapter_id`` ``BPXZ0002`` encoders, atomic immutable
    ``{adapter_id}/sampler_weights/.v{version:06d}-{tag}`` staging, coalesced
    Volume v2 commits (or ``batch_upload``), and ``POST /adapters`` barriers.
    """

    def __init__(
        self,
        control_url: str,
        adapters_dir: str | Path,
        *,
        adapters_volume: str | None = None,
        adapters_prefix: str = "",
        upload_mode: UploadMode = "auto",
        commit: Callable[[], None] | None = None,
        codec: LoraCodec = "auto",
        keyframe_interval: int = 32,
        bpxz_min_bytes: int = 16 << 20,
        keep: int = 2,
        process_group: Any = None,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
        start_id: str | None = None,
        inference_url: str | None = None,
        capabilities: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(
            control_url,
            process_group=process_group,
            proxy_key=proxy_key,
            proxy_secret=proxy_secret,
            timeout=timeout,
            start_id=start_id,
            start_version=-1 if start_id is not None else None,
            head_version=-1 if start_id is not None else None,
            inference_url=inference_url,
            capabilities=capabilities,
        )
        if codec not in ("auto", "bpxz", "safetensors"):
            raise ValueError(
                f"Unsupported LoRA codec {codec!r}; expected 'auto', 'bpxz', or 'safetensors'"
            )
        self._adapters_dir = Path(adapters_dir)
        self._adapters_volume = adapters_volume
        self._adapters_prefix = adapters_prefix.strip("/")
        self._upload_mode: UploadMode = upload_mode
        self._commit = commit
        self._codec: LoraCodec = codec
        self._keyframe_interval = keyframe_interval
        self._bpxz_min_bytes = bpxz_min_bytes
        self._keep = keep
        self._state_lock = threading.Lock()
        self._stager_pool: list[PinnedStagingBuffer] = []
        self._encoders: dict[str, BpxzShardEncoder] = {}
        self._adapter_locks: dict[str, threading.Lock] = {}

    def _adapter_lock(self, adapter_id: str) -> threading.Lock:
        with self._state_lock:
            lock = self._adapter_locks.get(adapter_id)
            if lock is None:
                lock = threading.Lock()
                self._adapter_locks[adapter_id] = lock
            return lock

    @contextmanager
    def _borrow_stager(self) -> Iterator[PinnedStagingBuffer]:
        with self._state_lock:
            stager = (
                self._stager_pool.pop()
                if self._stager_pool
                else PinnedStagingBuffer()
            )
        try:
            stager.reset()
            yield stager
        finally:
            stager.reset()
            with self._state_lock:
                if len(self._stager_pool) < 8:
                    self._stager_pool.append(stager)

    def _encoder_for(self, adapter_id: str) -> BpxzShardEncoder:
        with self._state_lock:
            enc = self._encoders.get(adapter_id)
            if enc is None:
                enc = BpxzShardEncoder(
                    enabled=(self._codec != "safetensors"),
                    min_bytes=self._bpxz_min_bytes,
                    keyframe_interval=self._keyframe_interval,
                )
                self._encoders[adapter_id] = enc
            return enc

    def start(self) -> str:
        """Start or resume the Stitch pool in multi-LoRA (``kind='adapters'``) mode."""

        def _start_on_root() -> dict[str, Any]:
            info = self.client.info()
            reply = self.client.start(-1, kind="adapters")
            return {
                "inference_url": reply.get("inference_url") or info["inference_url"],
                "start_id": reply["start_id"],
                "capabilities": info.get("capabilities") or {},
            }

        started = _dist_on_root(_start_on_root, self._process_group)
        self.inference_url = started["inference_url"]
        self.capabilities = started["capabilities"]
        self._start_version = -1
        self._start_id = started["start_id"]
        self._head_version = -1
        return self.inference_url

    @contextmanager
    def publish_adapter(
        self,
        adapter_id: str,
        version: int,
        *,
        adapter_config: Mapping[str, Any],
        lora_name: str | None = None,
        snapshot: bool = False,
        force_keyframe: bool = False,
        keep: int | None = None,
        extra_files: Mapping[str, bytes] | None = None,
    ) -> Iterator[LoraSyncSession]:
        """Stage one adapter version into an immutable directory and announce via ``POST /adapters``."""
        if self._start_id is None:
            raise RuntimeError("Call start() or attach() before publish_adapter()")
        _validate_adapter_id(adapter_id)
        if isinstance(version, bool) or not isinstance(version, int) or version < 0:
            raise ValueError(f"version must be a non-negative int, got {version!r}")

        started = time.monotonic()
        with self._borrow_stager() as stager:
            session = LoraSyncSession(stager)
            yield session
            stager.synchronize()

            rank = _dist_rank(self._process_group)
            world = _dist_world_size(self._process_group)
            tag = _dist_broadcast_obj(
                secrets.token_hex(4) if rank == 0 else "", self._process_group
            )
            sw_dir = self._adapters_dir / adapter_id / "sampler_weights"
            version_name = f".v{version:06d}-{tag}"
            target_dir = sw_dir / version_name
            if rank == 0:
                target_dir.mkdir(parents=True, exist_ok=True)
            _dist_barrier(self._process_group)

            effective_codec = _resolve_lora_codec(self._codec, self.capabilities)
            written_bytes = 0
            is_keyframe = True
            adapter_lock = self._adapter_lock(adapter_id)
            with adapter_lock:
                if session._tensors:
                    shard_name = (
                        "adapter_model.safetensors"
                        if world == 1
                        else f"adapter_model-r{rank:05d}.safetensors"
                    )
                    if effective_codec == "bpxz":
                        out_path, is_keyframe = self._encoder_for(
                            adapter_id
                        ).write_shard(
                            target_dir,
                            version_name,
                            shard_name,
                            session._tensors,
                            force_keyframe=force_keyframe or snapshot,
                        )
                    else:
                        out_path = target_dir / shard_name
                        write_safetensors_file(out_path, session._tensors)
                    written_bytes = out_path.stat().st_size

                _dist_barrier(self._process_group)
                if rank == 0:
                    if extra_files:
                        for fname, payload in extra_files.items():
                            (target_dir / fname).write_bytes(payload)
                    (target_dir / "adapter_config.json").write_text(
                        json.dumps(dict(adapter_config), indent=2), encoding="utf-8"
                    )
                    if not snapshot:
                        _prune_old_lora_dirs(
                            sw_dir,
                            self._keep if keep is None else keep,
                            prefix=".v",
                            exclude=target_dir,
                        )
                _dist_barrier(self._process_group)
                export_s = time.monotonic() - started

                try:
                    t_io = time.monotonic()
                    _sync_dir_to_volume(
                        target_dir,
                        self._adapters_dir,
                        volume_name=self._adapters_volume,
                        prefix=self._adapters_prefix,
                        upload_mode=self._upload_mode,
                        process_group=self._process_group,
                        commit=self._commit,
                        coalesce_adapters=True,
                    )
                    sync_io_s = time.monotonic() - t_io

                    rel_path = f"{adapter_id}/sampler_weights/{version_name}"
                    effective_name = None if snapshot else (lora_name or adapter_id)
                    weight_version = None if snapshot else str(version)
                    start_id = self._start_id
                    t_barrier = time.monotonic()
                    barrier = _dist_on_root(
                        lambda: self.client.publish_adapter(
                            path=rel_path,
                            lora_name=effective_name,
                            weight_version=weight_version,
                            withdrawn=False,
                            start=-1,
                            start_id=start_id,
                        ),
                        self._process_group,
                    )
                    barrier_s = time.monotonic() - t_barrier
                except Exception:
                    if (enc := self._encoders.get(adapter_id)) is not None:
                        enc.reset()
                    raise
        session.publication = {
            "path": rel_path,
            "lora_name": effective_name,
            "weight_version": weight_version,
        }
        session.barrier = barrier
        session.metrics = {
            "export_s": export_s,
            "sync_io_s": sync_io_s,
            "barrier_s": barrier_s,
            "wire_bytes": float(written_bytes),
            "is_keyframe": float(is_keyframe),
            "codec": effective_codec,
        }

    def withdraw_adapter(
        self,
        adapter_id: str,
        *,
        lora_name: str | None = None,
        path: str | None = None,
    ) -> dict:
        """Withdraw (unload) a multi-LoRA adapter across serving engines and drop encoder state."""
        if self._start_id is None:
            raise RuntimeError("Call start() or attach() before withdraw_adapter()")
        with self._adapter_lock(adapter_id):
            with self._state_lock:
                self._encoders.pop(adapter_id, None)
            effective_name = (
                lora_name if path is not None else (lora_name or adapter_id)
            )
            start_id = self._start_id
            return _dist_on_root(
                lambda: self.client.withdraw_adapter(
                    path=path,
                    lora_name=effective_name,
                    start=-1,
                    start_id=start_id,
                ),
                self._process_group,
            )
