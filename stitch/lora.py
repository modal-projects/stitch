"""Fast LoRA adapter staging, zero-copy writev safetensors I/O, and BPXZ0002 delta codec.

Trainer-agnostic implementation shared across any PyTorch trainer (Loom, Miles,
veRL, TorchTitan, custom). Supports both ``zstandard`` (Python 3.11-3.13) and
Python 3.14's stdlib ``compression.zstd``.
"""

from __future__ import annotations

import atexit
import json
import os
import struct
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np
    import torch

BPXZ_MAGIC_V1 = b"BPXZ0001"
BPXZ_MAGIC = b"BPXZ0002"
BPXZ_MAGICS = (BPXZ_MAGIC_V1, BPXZ_MAGIC)
BPXZ_SUFFIX = ".bpxz"

_CHUNK_BYTES = 8 << 20
_MAX_IOV = min(512, os.sysconf("SC_IOV_MAX")) if hasattr(os, "sysconf") else 512
_SLAB_ALIGN = 4 << 20
_DEFAULT_BPXZ_CHUNK_BYTES = 16 << 20
_ZSTD_LEVEL = 1
_MIN_RATIO_GAIN = 0.85
_DELTA_KF_CHECK_RATIO = 0.65

_TLS = threading.local()
_POOL_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None


def _safetensors_dtypes() -> dict[Any, str]:
    import torch

    dtypes: dict[Any, str] = {
        torch.bool: "BOOL",
        torch.uint8: "U8",
        torch.int8: "I8",
        torch.int16: "I16",
        torch.int32: "I32",
        torch.int64: "I64",
        torch.float16: "F16",
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.float64: "F64",
    }
    for attr, code in (("float8_e4m3fn", "F8_E4M3"), ("float8_e5m2", "F8_E5M2")):
        if (dt := getattr(torch, attr, None)) is not None:
            dtypes[dt] = code
    return dtypes


def _default_workers() -> int:
    cpus = os.cpu_count() or 4
    try:
        local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local_world = 1
    return max(2, min(16, cpus // local_world))


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(
                    max_workers=_default_workers(), thread_name_prefix="stitch-bpxz"
                )
                atexit.register(_POOL.shutdown, wait=False)
    return _POOL


def _zstd_backend() -> str | None:
    try:
        import zstandard  # noqa: F401

        return "zstandard"
    except ImportError:
        pass
    try:
        from compression import zstd as _stdlib_zstd  # noqa: F401

        return "stdlib"
    except ImportError:
        return None


def zstd_available() -> bool:
    """True when either ``zstandard`` or Python 3.14 ``compression.zstd`` is available."""
    return _zstd_backend() is not None


def _zstd_compress(buf: memoryview) -> bytes:
    backend = _zstd_backend()
    if backend == "zstandard":
        cctx = getattr(_TLS, "cctx", None)
        if cctx is None:
            import zstandard as zstd

            cctx = zstd.ZstdCompressor(level=_ZSTD_LEVEL)
            _TLS.cctx = cctx
        return cctx.compress(buf)
    if backend == "stdlib":
        from compression import zstd as stdlib_zstd

        return stdlib_zstd.compress(buf, level=_ZSTD_LEVEL)
    raise ImportError("zstd compression requires 'zstandard' or Python 3.14+")


def _zstd_decompress(buf: memoryview) -> bytes:
    backend = _zstd_backend()
    if backend == "zstandard":
        dctx = getattr(_TLS, "dctx", None)
        if dctx is None:
            import zstandard as zstd

            dctx = zstd.ZstdDecompressor()
            _TLS.dctx = dctx
        return dctx.decompress(buf)
    if backend == "stdlib":
        from compression import zstd as stdlib_zstd

        return stdlib_zstd.decompress(buf)
    raise ImportError("zstd decompression requires 'zstandard' or Python 3.14+")


def _alloc_host_u8(nbytes: int) -> torch.Tensor:
    import torch

    try:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    except RuntimeError:
        return torch.empty(nbytes, dtype=torch.uint8)


class PinnedStagingBuffer:
    """Reusable pinned host ``uint8`` slab for non-blocking D2H adapter staging.

    Step 1 grows geometrically in chunks; step 2 coalesces into a single pinned
    slab so steady-state syncs perform zero ``cudaHostAlloc`` calls.
    """

    def __init__(self) -> None:
        self._slab: torch.Tensor | None = None
        self._chunks: list[torch.Tensor] = []
        self._cursor = 0
        self._staged_bytes = 0
        self._needed_bytes = 0
        self._peak_bytes = 0
        self._needs_cuda_sync = False

    def reset(self) -> None:
        self._peak_bytes = max(self._peak_bytes, self._needed_bytes)
        if self._peak_bytes > 0 and (
            self._slab is None or self._slab.numel() < self._peak_bytes
        ):
            cap = self._peak_bytes
            if cap >= _SLAB_ALIGN:
                cap = (cap + _SLAB_ALIGN - 1) & ~(_SLAB_ALIGN - 1)
            self._slab = None
            self._chunks = []
            self._slab = _alloc_host_u8(cap)
        self._chunks = [self._slab] if self._slab is not None else []
        self._cursor = 0
        self._staged_bytes = 0
        self._needed_bytes = 0
        self._needs_cuda_sync = False

    def stage(self, tensor: torch.Tensor) -> torch.Tensor:
        import torch

        if not getattr(tensor, "is_cuda", False):
            return (
                tensor.detach().clone() if hasattr(tensor, "detach") else tensor.cpu()
            )
        src = tensor.detach()
        if hasattr(src, "is_contiguous") and not src.is_contiguous():
            src = src.contiguous()
        nbytes = src.numel() * src.element_size()
        if nbytes == 0:
            return torch.empty(src.shape, dtype=src.dtype)

        align = max(src.element_size(), 1)
        aligned = (self._cursor + align - 1) & ~(align - 1)
        if not self._chunks or aligned + nbytes > self._chunks[-1].numel():
            alloc_bytes = max(nbytes, self._staged_bytes)
            chunk = _alloc_host_u8(alloc_bytes)
            self._chunks.append(chunk)
            if self._slab is None:
                self._slab = chunk
            aligned = 0

        dst_u8 = self._chunks[-1][aligned : aligned + nbytes]
        dst = dst_u8.view(src.dtype).view(src.shape)
        dst.copy_(src, non_blocking=True)
        self._cursor = aligned + nbytes
        self._staged_bytes += nbytes
        self._needed_bytes += nbytes + (align - 1)
        self._needs_cuda_sync = True
        return dst

    def synchronize(self) -> None:
        if self._needs_cuda_sync:
            import torch

            torch.cuda.current_stream().synchronize()
            self._needs_cuda_sync = False


def _write_all(fd: int, buf: memoryview) -> None:
    pos = 0
    total = len(buf)
    while pos < total:
        n = os.write(fd, buf[pos:])
        if n <= 0:
            raise OSError(f"short write ({pos}/{total} bytes written)")
        pos += n


def _writev_all(fd: int, views: list[memoryview]) -> None:
    if not hasattr(os, "writev") or len(views) == 1:
        buf = views[0] if len(views) == 1 else memoryview(b"".join(views))
        _write_all(fd, buf)
        return
    idx = 0
    cur = list(views)
    while idx < len(cur):
        n = os.writev(fd, cur[idx:])
        if n <= 0:
            raise OSError("short writev")
        while idx < len(cur) and n >= len(cur[idx]):
            n -= len(cur[idx])
            idx += 1
        if idx < len(cur) and n > 0:
            cur[idx] = cur[idx][n:]


def write_safetensors_file(
    path: Path | str,
    tensors: Mapping[str, torch.Tensor],
    *,
    mode: int = 0o644,
    chunk_bytes: int = _CHUNK_BYTES,
    preserve_order: bool = False,
) -> None:
    """Write ``tensors`` as a standard ``.safetensors`` file via zero-copy vectored ``os.writev``."""
    import torch

    dtypes = _safetensors_dtypes()
    header: dict[str, dict] = {}
    keepalive: list[object] = []
    tensor_views: list[memoryview] = []
    offset = 0

    ordered = (
        list(tensors.items())
        if preserve_order
        else sorted(
            tensors.items(), key=lambda item: (-item[1].element_size(), item[0])
        )
    )
    for name, raw in ordered:
        t = raw.detach()
        if type(t) is not torch.Tensor:
            t = t.as_subclass(torch.Tensor)
        if t.is_cuda:
            t = t.cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        dtype_code = dtypes.get(t.dtype)
        if dtype_code is None:
            raise ValueError(f"unsupported safetensors dtype for {name!r}: {t.dtype}")
        nbytes = t.numel() * t.element_size()
        header[name] = {
            "dtype": dtype_code,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        if nbytes > 0:
            arr = t.reshape(-1).view(torch.uint8).numpy()
            keepalive.append(t)
            keepalive.append(arr)
            tensor_views.append(memoryview(arr))
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes)) + header_bytes

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200)
    try:
        batch_views: list[memoryview] = [memoryview(prefix)]
        batch_len = len(prefix)

        def flush_batch() -> None:
            nonlocal batch_views, batch_len
            if batch_views:
                _writev_all(fd, batch_views)
                batch_views = []
                batch_len = 0

        for mv in tensor_views:
            n = len(mv)
            if n >= chunk_bytes:
                flush_batch()
                for pos in range(0, n, chunk_bytes):
                    _write_all(fd, mv[pos : pos + chunk_bytes])
                continue
            if batch_views and (
                batch_len + n > chunk_bytes or len(batch_views) >= _MAX_IOV
            ):
                flush_batch()
            batch_views.append(mv)
            batch_len += n
        flush_batch()
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def build_safetensors_layout(
    tensors: Mapping[str, torch.Tensor],
    *,
    preserve_order: bool = False,
) -> tuple[bytes, list[np.ndarray], list[object], int]:
    """Return ``(safetensors_prefix, uint8_arrays, keepalive, total_data_bytes)``."""
    import torch

    dtypes = _safetensors_dtypes()
    header: dict[str, dict] = {}
    keepalive: list[object] = []
    arrays: list[np.ndarray] = []
    offset = 0

    ordered = (
        list(tensors.items())
        if preserve_order
        else sorted(
            tensors.items(), key=lambda item: (-item[1].element_size(), item[0])
        )
    )
    for name, raw in ordered:
        t = raw.detach()
        if type(t) is not torch.Tensor:
            t = t.as_subclass(torch.Tensor)
        if t.is_cuda:
            t = t.cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        dtype_code = dtypes.get(t.dtype)
        if dtype_code is None:
            raise ValueError(f"unsupported safetensors dtype for {name!r}: {t.dtype}")
        nbytes = t.numel() * t.element_size()
        header[name] = {
            "dtype": dtype_code,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        if nbytes > 0:
            arr = t.reshape(-1).view(torch.uint8).numpy()
            keepalive.append(t)
            keepalive.append(arr)
            arrays.append(arr)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes)) + header_bytes
    return prefix, arrays, keepalive, offset


def _contiguous_u8_view(
    keepalive: list[object], arrays: list[np.ndarray], total_bytes: int
) -> np.ndarray | None:
    import numpy as np
    import torch

    if total_bytes == 0:
        return np.empty(0, dtype=np.uint8)
    if not arrays:
        return None
    if len(arrays) == 1:
        return arrays[0]
    tensors = [obj for obj in keepalive if isinstance(obj, torch.Tensor)]
    if len(tensors) != len(arrays):
        return None
    first = tensors[0]
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    start_ptr = first.data_ptr()
    expected = start_ptr
    for t, arr in zip(tensors, arrays, strict=True):
        if t.untyped_storage().data_ptr() != storage_ptr or t.data_ptr() != expected:
            return None
        expected += arr.nbytes
    start_off = start_ptr - storage_ptr
    if start_off < 0 or start_off + total_bytes > storage.nbytes():
        return None
    view_t = torch.empty(0, dtype=torch.uint8).set_(storage, start_off, (total_bytes,))
    keepalive.append(view_t)
    return view_t.numpy()


def pack_flat_u8(
    arrays: list[np.ndarray], total_bytes: int, out: np.ndarray | None = None
) -> np.ndarray:
    import numpy as np

    dst = (
        out
        if (out is not None and out.nbytes == total_bytes)
        else np.empty(total_bytes, dtype=np.uint8)
    )
    if total_bytes < (32 << 20):
        pos = 0
        for arr in arrays:
            n = arr.nbytes
            dst[pos : pos + n] = arr
            pos += n
        return dst

    slice_bytes = 16 << 20
    tasks: list[tuple[int, np.ndarray]] = []
    pos = 0
    for arr in arrays:
        n = arr.nbytes
        if n >= slice_bytes:
            for off in range(0, n, slice_bytes):
                end = min(off + slice_bytes, n)
                tasks.append((pos + off, arr[off:end]))
        else:
            tasks.append((pos, arr))
        pos += n

    def _copy(item: tuple[int, np.ndarray]) -> None:
        p, src = item
        dst[p : p + src.nbytes] = src

    list(_get_pool().map(_copy, tasks))
    return dst


def _encode_chunk_keyframe_planes(curr_u8: np.ndarray) -> bytes:
    import numpy as np

    n = curr_u8.nbytes
    even = n & ~1
    planes = np.empty(n, dtype=np.uint8)
    if even:
        half = even // 2
        if sys.byteorder == "little":
            planes[:half] = curr_u8[1:even:2]
            planes[half:even] = curr_u8[0:even:2]
        else:
            w = curr_u8[:even].view(np.uint16)
            planes[:half] = (w >> 8).astype(np.uint8)
            planes[half:even] = (w & 0xFF).astype(np.uint8)
    if n > even:
        planes[even] = curr_u8[even]
    return _zstd_compress(memoryview(planes))


def _decode_chunk_keyframe_planes(
    enc_buf: memoryview, raw_nbytes: int, out_u8: np.ndarray
) -> None:
    import numpy as np

    planes = np.frombuffer(_zstd_decompress(enc_buf), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(
            f"bpxz keyframe chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}"
        )
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        if sys.byteorder == "little":
            out_u8[0:even:2] = planes[half:even]
            out_u8[1:even:2] = planes[:half]
        else:
            w = (planes[:half].astype(np.uint16) << 8) | planes[half:even].astype(
                np.uint16
            )
            out_u8[:even].view(np.uint16)[:] = w
    if raw_nbytes > even:
        out_u8[even] = planes[even]


def _encode_chunk_delta_planes(prev_u8: np.ndarray, curr_u8: np.ndarray) -> bytes:
    import numpy as np

    n = curr_u8.nbytes
    even = n & ~1
    planes = np.empty(n, dtype=np.uint8)
    if even:
        half = even // 2
        d = np.subtract(
            curr_u8[:even].view(np.uint16), prev_u8[:even].view(np.uint16)
        ).view(np.int16)
        z = np.bitwise_xor(
            np.left_shift(d, np.int16(1)).view(np.uint16),
            np.right_shift(d, np.int16(15)).view(np.uint16),
        )
        planes[:half] = (z >> 8).astype(np.uint8)
        planes[half:even] = (z & 0xFF).astype(np.uint8)
    if n > even:
        planes[even] = (int(curr_u8[even]) - int(prev_u8[even])) & 0xFF
    return _zstd_compress(memoryview(planes))


def _apply_chunk_delta_planes(
    base_u8: np.ndarray,
    enc_buf: memoryview,
    raw_nbytes: int,
    out_u8: np.ndarray,
    *,
    is_v1_xor: bool = False,
) -> None:
    import numpy as np

    planes = np.frombuffer(_zstd_decompress(enc_buf), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(
            f"bpxz chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}"
        )
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        hi = planes[:half].astype(np.uint16)
        lo = planes[half:even].astype(np.uint16)
        w = (hi << 8) | lo
        src = base_u8[:even].view(np.uint16)
        dst = out_u8[:even].view(np.uint16)
        if is_v1_xor:
            np.bitwise_xor(src, w, out=dst)
        else:
            d = np.bitwise_xor(
                np.right_shift(w, np.uint16(1)),
                (-(w & np.uint16(1)).astype(np.int16)).view(np.uint16),
            )
            np.add(src, d, out=dst)
    if raw_nbytes > even:
        if is_v1_xor:
            out_u8[even] = int(base_u8[even]) ^ int(planes[even])
        else:
            out_u8[even] = (int(base_u8[even]) + int(planes[even])) & 0xFF


def encode_bpxz_keyframe_chunks(
    curr_u8: np.ndarray, *, chunk_bytes: int = _DEFAULT_BPXZ_CHUNK_BYTES
) -> tuple[list[int], list[bytes]]:
    total = curr_u8.nbytes
    if total == 0:
        return [], []
    step = max(2, chunk_bytes & ~1)
    spans = [(off, min(off + step, total)) for off in range(0, total, step)]
    raw_sizes = [e - s for s, e in spans]

    def _work(span: tuple[int, int]) -> bytes:
        s, e = span
        return _encode_chunk_keyframe_planes(curr_u8[s:e])

    chunks = (
        [_work(spans[0])] if len(spans) == 1 else list(_get_pool().map(_work, spans))
    )
    return raw_sizes, chunks


def encode_bpxz_chunks(
    prev_u8: np.ndarray,
    curr_u8: np.ndarray,
    *,
    chunk_bytes: int = _DEFAULT_BPXZ_CHUNK_BYTES,
) -> tuple[list[int], list[bytes]]:
    if prev_u8.nbytes != curr_u8.nbytes:
        raise ValueError(
            f"bpxz baseline length mismatch: {prev_u8.nbytes} != {curr_u8.nbytes}"
        )
    total = curr_u8.nbytes
    if total == 0:
        return [], []
    step = max(2, chunk_bytes & ~1)
    spans = [(off, min(off + step, total)) for off in range(0, total, step)]
    raw_sizes = [e - s for s, e in spans]

    def _work(span: tuple[int, int]) -> bytes:
        s, e = span
        enc = _encode_chunk_delta_planes(prev_u8[s:e], curr_u8[s:e])
        prev_u8[s:e] = curr_u8[s:e]
        return enc

    chunks = (
        [_work(spans[0])] if len(spans) == 1 else list(_get_pool().map(_work, spans))
    )
    return raw_sizes, chunks


def write_bpxz_file(
    path: Path | str,
    prefix: bytes,
    base_rel: str | None,
    raw_sizes: list[int],
    chunks: list[bytes],
    *,
    mode: int = 0o644,
) -> int:
    meta = {
        "base_rel": base_rel,
        "header_len": len(prefix),
        "data_bytes": sum(raw_sizes),
        "chunk_raw_bytes": raw_sizes,
        "chunk_enc_bytes": [len(c) for c in chunks],
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    preamble = BPXZ_MAGIC + struct.pack("<I", len(meta_bytes)) + meta_bytes

    views = [memoryview(preamble), memoryview(prefix), *(memoryview(c) for c in chunks)]
    total_written = sum(len(v) for v in views)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200)
    try:
        batch: list[memoryview] = []
        batch_len = 0
        for mv in views:
            n = len(mv)
            if n >= (8 << 20):
                if batch:
                    _writev_all(fd, batch)
                    batch, batch_len = [], 0
                for pos in range(0, n, 8 << 20):
                    _writev_all(fd, [mv[pos : pos + (8 << 20)]])
                continue
            if batch and batch_len + n > (8 << 20):
                _writev_all(fd, batch)
                batch, batch_len = [], 0
            batch.append(mv)
            batch_len += n
        if batch:
            _writev_all(fd, batch)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)
    return total_written


def parse_bpxz_header(buf: bytes | bytearray | memoryview) -> tuple[dict, bytes, int]:
    mv = memoryview(buf)
    if len(mv) < 12 or bytes(mv[:8]) not in BPXZ_MAGICS:
        raise ValueError("invalid BPXZ magic")
    (meta_len,) = struct.unpack("<I", mv[8:12])
    meta_end = 12 + meta_len
    if len(mv) < meta_end:
        raise ValueError("truncated BPXZ metadata")
    meta = json.loads(bytes(mv[12:meta_end]))
    st_len = int(meta["header_len"])
    st_end = meta_end + st_len
    if len(mv) < st_end:
        raise ValueError("truncated BPXZ safetensors header")
    return meta, bytes(mv[meta_end:st_end]), st_end


def apply_bpxz_delta(
    base_u8: np.ndarray | None, bpxz_buf: bytes | bytearray | memoryview
) -> np.ndarray:
    import numpy as np

    mv = memoryview(bpxz_buf)
    is_v1_xor = len(mv) >= 8 and bytes(mv[:8]) == BPXZ_MAGIC_V1
    meta, _, chunks_off = parse_bpxz_header(mv)
    data_bytes = int(meta["data_bytes"])
    is_keyframe = meta.get("base_rel") is None
    if not is_keyframe:
        if base_u8 is None:
            raise ValueError("bpxz delta requires a base buffer")
        if base_u8.nbytes != data_bytes:
            raise ValueError(
                f"bpxz base length mismatch: got {base_u8.nbytes}, expected {data_bytes}"
            )
    raw_sizes = meta["chunk_raw_bytes"]
    enc_sizes = meta["chunk_enc_bytes"]
    out = np.empty(data_bytes, dtype=np.uint8)
    if data_bytes == 0:
        return out

    tasks: list[tuple[int, int, int, int]] = []
    raw_pos = 0
    enc_pos = chunks_off
    for rsz, esz in zip(raw_sizes, enc_sizes, strict=True):
        tasks.append((raw_pos, rsz, enc_pos, esz))
        raw_pos += rsz
        enc_pos += esz

    def _work(task: tuple[int, int, int, int]) -> None:
        r_off, r_sz, e_off, e_sz = task
        if is_keyframe:
            _decode_chunk_keyframe_planes(
                mv[e_off : e_off + e_sz], r_sz, out[r_off : r_off + r_sz]
            )
        else:
            assert base_u8 is not None
            _apply_chunk_delta_planes(
                base_u8[r_off : r_off + r_sz],
                mv[e_off : e_off + e_sz],
                r_sz,
                out[r_off : r_off + r_sz],
                is_v1_xor=is_v1_xor,
            )

    if len(tasks) == 1:
        _work(tasks[0])
    else:
        list(_get_pool().map(_work, tasks))
    return out


def is_keyframe_lora_dir(directory: Path) -> bool:
    """True iff every ``.bpxz`` shard in ``directory`` is a standalone keyframe (``base_rel is None``)."""
    for path in directory.iterdir():
        if not path.name.endswith(BPXZ_SUFFIX) or not path.is_file():
            continue
        try:
            with open(path, "rb") as f:
                head = f.read(12)
                if len(head) < 12 or head[:8] not in BPXZ_MAGICS:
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


class BpxzShardEncoder:
    """Per-rank stateful delta + compressed-keyframe encoder for LoRA shards."""

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_bytes: int = 16 << 20,
        keyframe_interval: int = 32,
        chunk_bytes: int = _DEFAULT_BPXZ_CHUNK_BYTES,
    ) -> None:
        self.enabled = enabled and zstd_available()
        self.min_bytes = min_bytes
        self.keyframe_interval = max(1, keyframe_interval)
        self.chunk_bytes = chunk_bytes
        self._prev_prefix: bytes | None = None
        self._prev_data: np.ndarray | None = None
        self._prev_rel_dir: str | None = None
        self._prev_filename: str | None = None
        self._steps_since_keyframe = 0
        self._curr_scratch: np.ndarray | None = None

    def reset(self) -> None:
        """Drop delta baseline so the next write emits a standalone keyframe."""
        self._prev_prefix = None
        self._prev_data = None
        self._prev_rel_dir = None
        self._prev_filename = None
        self._steps_since_keyframe = 0

    def write_shard(
        self,
        version_dir: str | Path,
        version_name: str,
        shard_basename: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        mode: int = 0o644,
        write_fn=None,
        force_keyframe: bool = False,
        preserve_order: bool = False,
    ) -> tuple[Path, bool]:
        """Write ``tensors`` into ``version_dir``; return ``(written_path, is_keyframe)``."""
        writer = write_fn or write_safetensors_file

        def _write_plain(out_path: Path) -> None:
            if preserve_order and writer is write_safetensors_file:
                write_safetensors_file(
                    out_path, tensors, mode=mode, preserve_order=True
                )
            else:
                writer(out_path, tensors, mode=mode)

        use_preserve_order = preserve_order and writer is write_safetensors_file
        prefix, arrays, keepalive, data_bytes = build_safetensors_layout(
            tensors, preserve_order=use_preserve_order
        )
        can_delta = (
            self.enabled
            and not force_keyframe
            and data_bytes >= self.min_bytes
            and self._prev_prefix == prefix
            and self._prev_data is not None
            and self._prev_data.nbytes == data_bytes
            and self._prev_rel_dir is not None
            and self._prev_filename is not None
            and self._prev_rel_dir != version_name
            and (
                Path(version_dir).parent / self._prev_rel_dir / self._prev_filename
            ).is_file()
            and self._steps_since_keyframe < self.keyframe_interval - 1
        )

        if can_delta:
            curr_u8 = _contiguous_u8_view(keepalive, arrays, data_bytes)
            if curr_u8 is None:
                curr_u8 = pack_flat_u8(arrays, data_bytes, out=self._curr_scratch)
                self._curr_scratch = curr_u8
            raw_sizes, chunks = encode_bpxz_chunks(
                self._prev_data, curr_u8, chunk_bytes=self.chunk_bytes
            )
            enc_total = sum(len(c) for c in chunks)
            if enc_total < int(data_bytes * _DELTA_KF_CHECK_RATIO):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                base_rel = f"../{self._prev_rel_dir}/{self._prev_filename}"
                write_bpxz_file(
                    out_path, prefix, base_rel, raw_sizes, chunks, mode=mode
                )
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe += 1
                del keepalive
                return out_path, False

            kf_raw, kf_chunks = encode_bpxz_keyframe_chunks(
                self._prev_data, chunk_bytes=self.chunk_bytes
            )
            kf_total = sum(len(c) for c in kf_chunks)
            if kf_total < int(data_bytes * _MIN_RATIO_GAIN) and kf_total <= int(
                enc_total * 1.02
            ):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                write_bpxz_file(out_path, prefix, None, kf_raw, kf_chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe = 0
                del keepalive
                return out_path, True
            if enc_total < int(data_bytes * _MIN_RATIO_GAIN):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                base_rel = f"../{self._prev_rel_dir}/{self._prev_filename}"
                write_bpxz_file(
                    out_path, prefix, base_rel, raw_sizes, chunks, mode=mode
                )
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe += 1
                del keepalive
                return out_path, False

            out_path = Path(version_dir, shard_basename)
            _write_plain(out_path)
            self._prev_rel_dir = version_name
            self._prev_filename = shard_basename
            self._steps_since_keyframe = 0
            del keepalive
            return out_path, True

        if self.enabled and data_bytes >= self.min_bytes:
            self._prev_prefix = prefix
            self._prev_data = pack_flat_u8(arrays, data_bytes, out=self._prev_data)
            kf_raw, kf_chunks = encode_bpxz_keyframe_chunks(
                self._prev_data, chunk_bytes=self.chunk_bytes
            )
            if sum(len(c) for c in kf_chunks) < int(data_bytes * _MIN_RATIO_GAIN):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                write_bpxz_file(out_path, prefix, None, kf_raw, kf_chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe = 0
                del keepalive
                return out_path, True
            out_path = Path(version_dir, shard_basename)
            _write_plain(out_path)
            self._prev_rel_dir = version_name
            self._prev_filename = shard_basename
            self._steps_since_keyframe = 0
            del keepalive
            return out_path, True

        out_path = Path(version_dir, shard_basename)
        _write_plain(out_path)
        self._prev_prefix = None
        self._prev_data = None
        self._prev_rel_dir = None
        self._prev_filename = None
        self._steps_since_keyframe = 0
        del keepalive
        return out_path, True
