"""Tier 2 full-model SGLang gpu-delta profiler on a fixed 3-point changed-byte curve.

Encodes real gpu-delta publications at (0.1%, 0.5%, 1.0%) changed bytes for both `gap-zstd`
and `bitcomp-zstd` (plus a forced NVFP4 `weight_scale_2` update when present), then applies
them to a live SGLang engine serving steady decode traffic and verifies byte-exact parity.

    modal run tests/bench/engine_sync.py --model qwen3.6-35b-a3b-nvfp4 --out report.json
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import multiprocessing
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parents[1] / "e2e"))
import harness  # noqa: E402
from configs import (  # noqa: E402
    _QWEN3_5_ENGINE,
    _QWEN3_5_SERVE,
    _QWEN3_6_NVFP4_ENGINE,
    BF16_TRAINER_NVFP4_ENV,
    DSV41_ENV,
    DSV41_NVFP4_ENGINE,
    DSV41_NVFP4_ENV,
    GLM5_ENV,
    GLM5_NVFP4_ENGINE,
    GLM53_FLASH_NVFP4_ENGINE,
    MUSE_SPARK_BF16_ENGINE,
    NVFP4_ENV,
    dp_attention,
)

RATIOS = (0.001, 0.005, 0.010)
CODECS = ("gap-zstd", "bitcomp-zstd")
TRAFFIC_CONCURRENCY = 32
TRAFFIC_WINDOW_S = 8.0
MAX_TARGET_COPY_BYTES = 700 * 1024**3
DECODE_RE = re.compile(
    r"^\[(\S+ \S+)( DP(\d+))?[^\]]*\] Decode batch.*gen throughput \(token/s\): ([\d.]+)"
)


@dataclass(frozen=True)
class BenchModel:
    """Full-size model serving topology for SGLang gpu-delta engine profiling."""

    gpu: str
    gpus: int
    checkpoint: str
    engine_args: str
    env: dict[str, str] = field(default_factory=dict)
    frozen: tuple[str, ...] = ()


BENCH_MODELS: dict[str, BenchModel] = {
    "qwen3.6-35b-a3b-nvfp4": BenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-nvfp4-miles",
        engine_args="--tp-size 1 " + _QWEN3_5_ENGINE + _QWEN3_6_NVFP4_ENGINE,
        env=BF16_TRAINER_NVFP4_ENV,
        frozen=("model.visual.", ".input_scale"),
    ),
    "qwen3.6-35b-a3b-bf16": BenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-bf16",
        engine_args="--tp-size 1 "
        + _QWEN3_5_ENGINE
        + "--moe-runner-backend flashinfer_trtllm ",
        frozen=("model.visual.", ".input_scale"),
    ),
    "qwen3.6-35b-a3b-nvfp4-dflash2": BenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-nvfp4-miles",
        engine_args="--tp-size 1 " + _QWEN3_5_SERVE + "--speculative-algorithm DFLASH "
        "--speculative-draft-model-path /checkpoints/qwen3-6-35b-a3b-dflash2 "
        "--speculative-num-draft-tokens 8 --moe-runner-backend flashinfer_cutedsl ",
        env=BF16_TRAINER_NVFP4_ENV,
        frozen=("model.visual.", ".input_scale"),
    ),
    "qwen3.8-27b-bf16": BenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-8-27b-release-bf16",
        engine_args="--tp-size 1 " + _QWEN3_5_ENGINE,
        frozen=("model.visual.", "mtp."),
    ),
    "glm5.3-flash-nvfp4": BenchModel(
        gpu="B200",
        gpus=8,
        checkpoint="glm5-3-flash-nvfp4",
        engine_args=dp_attention(8)
        + GLM53_FLASH_NVFP4_ENGINE
        + "--mem-fraction-static 0.7 ",
        env=BF16_TRAINER_NVFP4_ENV,
        frozen=(
            "model.language_model.layers.45.",
            "e_score_correction_bias",
            "model.visual.",
            ".input_scale",
        ),
    ),
    "dsv4.1-nvfp4": BenchModel(
        gpu="B200",
        gpus=8,
        checkpoint="deepseek-v4-1-flash-1017-release-nvfp4-miles",
        engine_args=dp_attention(8) + DSV41_NVFP4_ENGINE + "--mem-fraction-static 0.7 ",
        env=DSV41_ENV | DSV41_NVFP4_ENV,
        frozen=(
            ".engram.embed.",
            ".gate.bias_vl",
            "vision.",
            "aligner.",
            "image_",
            ".input_scale",
            "mtp.",
        ),
    ),
    "muse-spark-bf16": BenchModel(
        gpu="B300",
        gpus=8,
        checkpoint="muse-spark-open-816b-a42b-bf16-per-expert",
        engine_args=MUSE_SPARK_BF16_ENGINE
        + "--mem-fraction-static 0.94 --max-running-requests 128 --cuda-graph-max-bs-decode 64 ",
        frozen=(
            "model.vision_tower.",
            "model.vision_adapter.",
            "model.vision_projection.",
            "model.audio_tower.",
            "e_score_correction_bias",
        ),
    ),
    "glm5.3-nvfp4": BenchModel(
        gpu="B200",
        gpus=8,
        checkpoint="glm5-3-nvfp4",
        engine_args=dp_attention(8) + GLM5_NVFP4_ENGINE + "--mem-fraction-static 0.7 ",
        env=GLM5_ENV | NVFP4_ENV,
        frozen=("model.layers.78.", "e_score_correction_bias", ".input_scale"),
    ),
}

app = modal.App(
    "stitch-engine-sync-bench",
    image=harness.image.add_local_python_source("harness"),
)
VOLUMES = {
    harness.CHECKPOINTS: harness.checkpoints,
    harness.DATA: harness.data,
    harness.SGLANG_CACHE: harness.sglang_cache,
}
SINGLE_GPU_NODE = dict(
    cpu=16,
    memory=262144,
    ephemeral_disk=1048576,
    timeout=3 * 3600,
    volumes=VOLUMES,
)
WHOLE_NODE = dict(
    cpu=64,
    memory=1048576,
    ephemeral_disk=2097152,
    timeout=4 * 3600,
    volumes=VOLUMES,
    experimental_options=harness.EXPERIMENTAL_OPTIONS,
)


@app.function(gpu="B200:1", **SINGLE_GPU_NODE)
def bench_b200_1(
    model_name: str, ratios: list[float], codecs: list[str], seed: int
) -> dict:
    return _bench(model_name, tuple(ratios), tuple(codecs), seed)


@app.function(gpu="B200:8", **WHOLE_NODE)
@modal.clustered(size=1)
def bench_b200_8(
    model_name: str, ratios: list[float], codecs: list[str], seed: int
) -> dict:
    return _bench(model_name, tuple(ratios), tuple(codecs), seed)


@app.function(gpu="B300:8", **WHOLE_NODE)
@modal.clustered(size=1)
def bench_b300_8(
    model_name: str, ratios: list[float], codecs: list[str], seed: int
) -> dict:
    return _bench(model_name, tuple(ratios), tuple(codecs), seed)


def _is_frozen(name: str, frozen: tuple[str, ...]) -> bool:
    return any(pattern in name for pattern in frozen)


def _mutate_tensor(
    raw,
    name: str,
    dtype: str,
    seed: int,
    version: int,
    ratio: float,
    force_scale_flip: bool,
):
    """Flips LSBs to produce an exact target changed-byte fraction without NaN/Inf corruption."""
    import numpy as np
    from miles.utils.gpu_delta.publication import DTYPE_BYTES, FRAME_BYTES

    result = raw.copy()
    if force_scale_flip and dtype == "F32" and result.size >= 4:
        # Flip the lowest mantissa byte of element 0 (safe finite F32 perturbation).
        result[0] ^= np.uint8(1)
        return result
    if not name.endswith(".weight") or dtype not in {"U8", "I8", "BF16", "F16", "F32"}:
        return result
    itemsize = DTYPE_BYTES[dtype]
    key = hashlib.sha256(f"{seed}:{version}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
    for start in range(0, result.size, FRAME_BYTES):
        chunk_bytes = min(FRAME_BYTES, result.size - start)
        count = chunk_bytes // itemsize
        if not count:
            continue
        # Target exact changed-byte ratio by flipping 1 LSB byte per selected element.
        n_flips = min(count, max(1, round(ratio * chunk_bytes)))
        positions = rng.choice(count, size=n_flips, replace=False) * itemsize + start
        result[positions] ^= np.uint8(1)
    return result


def _group_key(name: str) -> tuple[int, int]:
    if match := re.search(r"(?:^|\.)layers\.(\d+)\.", name):
        return 0, int(match[1])
    if "embed_tokens." in name:
        return 1, 0
    if "lm_head." in name:
        return 2, 0
    return 3, 0


def _partition_plan(plan: list[dict], owner_count: int) -> list[dict]:
    from miles.utils.gpu_delta.publication import DTYPE_BYTES

    groups: dict[tuple[int, int], list[dict]] = {}
    for tensor in plan:
        groups.setdefault(_group_key(tensor["name"]), []).append(tensor)
    ordered = sorted(groups)
    count, remainder = divmod(len(ordered), owner_count)
    owners, start = [], 0
    for owner in range(owner_count):
        stop = start + count + (owner < remainder)
        keys = ordered[start:stop]
        tensors = [
            tensor
            for key in keys
            for tensor in sorted(groups[key], key=lambda item: item["name"])
        ]
        if tensors:
            owners.append(
                {
                    "owner": owner,
                    "gpu": owner,
                    "tensors": tensors,
                    "canonical_bytes": sum(
                        math.prod(t["shape"]) * DTYPE_BYTES[t["dtype"]] for t in tensors
                    ),
                }
            )
        start = stop
    return owners


def _encode_owner_worker(
    model_dir: str,
    pub_root: str,
    target_dir: str | None,
    owner: dict,
    index: dict,
    plan_digest: str,
    ratios: tuple[float, ...],
    codecs: tuple[str, ...],
    frozen: tuple[str, ...],
    scale_flip_name: str | None,
    seed: int,
) -> dict:
    """Reads each base tensor once and encodes all (codec, ratio) versions on this GPU."""
    if harness.MILES not in sys.path:
        sys.path.insert(0, harness.MILES)
    import numpy as np
    import torch
    from miles.utils.gpu_delta.encoder import GpuBatchEncoder
    from miles.utils.gpu_delta.publication import FRAME_BYTES, PublicationWriter

    gpu = owner["gpu"]
    torch.cuda.set_device(gpu)
    device = torch.device("cuda", gpu)
    encoders = {
        codec: GpuBatchEncoder(device, codec=codec, frame_bytes=FRAME_BYTES)
        for codec in codecs
    }
    versions = len(ratios)
    writers: dict[tuple[str, int], PublicationWriter] = {}
    pending_tensors: dict[tuple[str, int], list[dict]] = {}
    pending_encoded: dict[tuple[str, int], list] = {}
    batches: dict[tuple[str, int], list] = {}
    batch_bytes: dict[tuple[str, int], int] = {}
    changed_totals: dict[tuple[str, int], int] = {}
    encode_wall: dict[tuple[str, int], float] = {}
    write_wall: dict[tuple[str, int], float] = {}

    for codec in codecs:
        stream_id = f"{codec}-s{seed}"
        for version in range(1, versions + 1):
            key = (codec, version)
            writers[key] = PublicationWriter(
                Path(pub_root) / codec / f"v{version}",
                stream_id=stream_id,
                base_stream_id=None if version == 1 else stream_id,
                base_version=version - 1,
                target_version=version,
                plan_digest=plan_digest,
                codec=codec,
                frame_bytes=FRAME_BYTES,
                owner=owner["owner"],
                publication_id=f"{stream_id}:{version}",
            )
            pending_tensors[key] = []
            pending_encoded[key] = []
            batches[key] = []
            batch_bytes[key] = 0
            changed_totals[key] = 0
            encode_wall[key] = 0.0
            write_wall[key] = 0.0

    def flush_batch(codec: str, version: int) -> None:
        key = (codec, version)
        if not batches[key]:
            return
        t0 = time.monotonic()
        pending_encoded[key].extend(encoders[codec].encode_device(batches[key]))
        encode_wall[key] += time.monotonic() - t0
        batches[key] = []
        batch_bytes[key] = 0

    try:
        model_path = Path(model_dir)
        target_path = Path(target_dir) if target_dir else None
        for tensor in owner["tensors"]:
            name = tensor["name"]
            spec = index[name]
            nbytes = spec["nbytes"]
            with (model_path / spec["shard"]).open("rb") as f:
                f.seek(spec["offset"])
                base_np = np.frombuffer(f.read(nbytes), dtype=np.uint8).copy()
            if base_np.size != nbytes:
                raise ValueError(f"incomplete read for {name}")
            frozen_tensor = _is_frozen(name, frozen)
            current = base_np
            for version, ratio in enumerate(ratios, 1):
                force_scale = version == 1 and name == scale_flip_name
                if frozen_tensor and not force_scale:
                    nxt = current
                else:
                    nxt = _mutate_tensor(
                        current, name, spec["dtype"], seed, version, ratio, force_scale
                    )
                if tensor["encoding"] == "xor_raw_bytes":
                    xor_bytes = np.bitwise_xor(current, nxt)
                    for codec in codecs:
                        key = (codec, version)
                        t0 = time.monotonic()
                        entry = writers[key].add_raw_xor_tensor(name, xor_bytes, tensor)
                        write_wall[key] += time.monotonic() - t0
                        changed_totals[key] += entry["changed_bytes"]
                else:
                    before_pin = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                    after_pin = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                    before_pin.numpy()[:] = current
                    after_pin.numpy()[:] = nxt
                    for codec in codecs:
                        key = (codec, version)
                        pending_tensors[key].append(tensor)
                        batches[key].append((before_pin, after_pin))
                        batch_bytes[key] += nbytes
                        if batch_bytes[key] >= 256 * 1024**2:
                            flush_batch(codec, version)
                current = nxt
            if target_path is not None and not np.array_equal(base_np, current):
                with (target_path / spec["shard"]).open("r+b") as out:
                    out.seek(spec["offset"])
                    out.write(current)

        shards: dict[str, dict[int, dict]] = {codec: {} for codec in codecs}
        for codec in codecs:
            for version in range(1, versions + 1):
                key = (codec, version)
                flush_batch(codec, version)
                t0 = time.monotonic()
                finalized = encoders[codec].finish_device(pending_encoded[key])
                finalize_s = time.monotonic() - t0
                t1 = time.monotonic()
                for tensor, (frames, payload, outer, count, _) in zip(
                    pending_tensors[key], finalized, strict=True
                ):
                    writers[key].add_encoded_tensor(
                        tensor["name"], frames, payload, outer, count, tensor
                    )
                    changed_totals[key] += count
                shard = writers[key].finish_shard()
                write_wall[key] += time.monotonic() - t1
                shards[codec][version] = {
                    "shard": shard,
                    "changed_bytes": changed_totals[key],
                    "encode_s": encode_wall[key] + finalize_s,
                    "write_s": write_wall[key],
                }
        return shards
    finally:
        for writer in writers.values():
            writer.close()


class _Traffic:
    """Steady background decode requests to measure pause impact and throughput."""

    def __init__(self, url: str, concurrency: int):
        self.url = url
        self.stop = threading.Event()
        self.done: list[tuple[float, float]] = []
        self.failed: list[tuple[float, int, str]] = []
        self.threads = [
            threading.Thread(target=self._loop, args=(i,), daemon=True)
            for i in range(concurrency)
        ]

    def _loop(self, index: int) -> None:
        body = json.dumps(
            {
                "text": f"Request {index}: write a detailed essay about distributed systems.",
                "sampling_params": {
                    "max_new_tokens": 192,
                    "ignore_eos": True,
                    "temperature": 1.0,
                },
            }
        ).encode()
        while not self.stop.is_set():
            started = time.monotonic()
            req = urllib.request.Request(
                f"{self.url}/generate",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    payload = json.loads(resp.read())
                    finish = (payload.get("meta_info") or {}).get("finish_reason") or {}
                    if resp.status == 200 and finish.get("type") == "length":
                        self.done.append((time.time(), time.monotonic() - started))
                    else:
                        self.failed.append((time.time(), resp.status, str(finish)))
            except Exception as error:
                self.failed.append((time.time(), 0, repr(error)))
                self.stop.wait(2.0)

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=600)


class _EngineClient:
    """Adapter for Miles' async `activate_engine` against a local SGLang server."""

    def __init__(self, engine: harness.Engine):
        self.engine = engine

    async def _make_request(self, endpoint: str, payload: dict) -> dict:
        return await asyncio.to_thread(self.engine.post, f"/{endpoint}", payload, 1800)


def _decode_throughput(log_text: str, windows: list[tuple[str, float, float]]) -> dict:
    samples = []
    for line in log_text.splitlines():
        match = DECODE_RE.match(line)
        if match:
            when = datetime.strptime(match[1], "%Y-%m-%d %H:%M:%S").timestamp()
            samples.append((when, int(match[3] or 0), float(match[4])))
    out = {}
    for name, start, end in windows:
        ranks: dict[int, list[float]] = {}
        for when, rank, value in samples:
            if start - 1 < when <= end:
                ranks.setdefault(rank, []).append(value)
        out[name] = (
            round(sum(sum(v) / len(v) for v in ranks.values()), 2) if ranks else None
        )
    return out


def _publication_bytes(pub: dict) -> int:
    from miles.utils.gpu_delta.publication import read_publication_metadata

    path = Path(pub["manifest_path"])
    manifest = read_publication_metadata(path)
    payload_bytes = sum(item["nbytes"] for item in manifest["files"])
    meta_bytes = sum(
        (path.parent / name).stat().st_size
        for name in ("manifest.json", "catalog.json", "metadata.safetensors")
        if (path.parent / name).exists()
    )
    return payload_bytes + meta_bytes


def _bench(
    model_name: str, ratios: tuple[float, ...], codecs: tuple[str, ...], seed: int
) -> dict:
    revisions = harness.install_overlays()
    sys.path.insert(0, harness.MILES)

    from miles.backends.training_utils.weight_update.protocols.gpu_delta.session import (
        activate_engine,
    )
    from miles.utils.gpu_delta.publication import (
        DTYPE_BYTES,
        checkpoint_plan_digest,
        read_checkpoint_plan,
        read_safetensors_headers,
        seal_publication,
    )

    spec = BENCH_MODELS[model_name]
    model_dir = Path(harness.CHECKPOINTS, spec.checkpoint)
    stamp = f"{datetime.now():%m%d-%H%M%S}-{os.urandom(2).hex()}"
    work_dir = Path("/tmp/engine-sync-bench", model_name, stamp)
    pub_root = work_dir / "publications"
    pub_root.mkdir(parents=True)
    log_dir = Path(harness.DATA, "bench", "engine_sync", model_name, stamp)
    log_dir.mkdir(parents=True)

    result: dict = {
        "model": model_name,
        "checkpoint": spec.checkpoint,
        "gpu": spec.gpu,
        "gpus": spec.gpus,
        "ratios": list(ratios),
        "codecs": list(codecs),
        "seed": seed,
        "revisions": revisions,
        "host": harness._host(),
        "log_dir": str(log_dir),
    }

    engines: list[harness.Engine] = []
    try:
        # Phase 1: encode all (codec, ratio) publications across all available GPUs before SGLang boots.
        plan = read_checkpoint_plan(model_dir)
        plan_digest = checkpoint_plan_digest(model_dir, plan)
        headers = read_safetensors_headers(sorted(model_dir.glob("*.safetensors")))
        index = {
            name: {
                "shard": path.name,
                "offset": offset,
                "nbytes": nbytes,
                "dtype": dtype,
                "shape": shape,
            }
            for name, (path, offset, nbytes, dtype, shape) in headers.items()
        }
        canonical_bytes = sum(
            math.prod(t["shape"]) * DTYPE_BYTES[t["dtype"]] for t in plan
        )
        scale_flip_name = next(
            (
                t["name"]
                for t in plan
                if t["name"].endswith(".weight_scale_2")
                and t["dtype"] == "F32"
                and not _is_frozen(t["name"], spec.frozen)
            ),
            None,
        )
        result["canonical_bytes"] = canonical_bytes
        result["plan_tensors"] = len(plan)
        result["scale_flip_tensor"] = scale_flip_name

        # Copy target checkpoint for fresh-engine oracle when it fits comfortably on ephemeral NVMe.
        free_disk = shutil.disk_usage("/tmp").free
        write_target = (
            canonical_bytes <= MAX_TARGET_COPY_BYTES
            and free_disk > canonical_bytes * 1.5
        )
        target_dir = work_dir / "target-checkpoint" if write_target else None
        if target_dir is not None:
            target_dir.mkdir()
            for item in sorted(model_dir.iterdir()):
                if item.is_file():
                    if item.suffix == ".safetensors":
                        shutil.copy2(item, target_dir / item.name)
                    else:
                        (target_dir / item.name).symlink_to(item)
                elif item.is_dir():
                    (target_dir / item.name).symlink_to(item)
        result["reference_engine_check"] = write_target

        owners = _partition_plan(plan, spec.gpus)
        encode_started = time.monotonic()
        if len(owners) == 1:
            owner_results = [
                _encode_owner_worker(
                    str(model_dir),
                    str(pub_root),
                    str(target_dir) if target_dir else None,
                    owners[0],
                    index,
                    plan_digest,
                    ratios,
                    codecs,
                    spec.frozen,
                    scale_flip_name,
                    seed,
                )
            ]
        else:
            with ProcessPoolExecutor(
                max_workers=len(owners),
                mp_context=multiprocessing.get_context("spawn"),
                max_tasks_per_child=1,
            ) as pool:
                futures = [
                    pool.submit(
                        _encode_owner_worker,
                        str(model_dir),
                        str(pub_root),
                        str(target_dir) if target_dir else None,
                        owner,
                        index,
                        plan_digest,
                        ratios,
                        codecs,
                        spec.frozen,
                        scale_flip_name,
                        seed,
                    )
                    for owner in owners
                ]
                owner_results = [future.result() for future in futures]
        result["encode_phase_wall_s"] = round(time.monotonic() - encode_started, 3)

        publications: dict[str, list[dict]] = {codec: [] for codec in codecs}
        pub_stats: dict[str, list[dict]] = {codec: [] for codec in codecs}
        for codec in codecs:
            for version, ratio in enumerate(ratios, 1):
                records = [res[codec][version] for res in owner_results]
                seal_t0 = time.monotonic()
                pub = seal_publication(
                    pub_root / codec / f"v{version}",
                    [record["shard"] for record in records],
                )
                seal_s = time.monotonic() - seal_t0
                changed = sum(record["changed_bytes"] for record in records)
                pub_bytes = _publication_bytes(pub)
                publications[codec].append(pub)
                pub_stats[codec].append(
                    {
                        "version": version,
                        "target_ratio": ratio,
                        "changed_bytes": changed,
                        "changed_fraction": changed / canonical_bytes,
                        "publication_bytes": pub_bytes,
                        "wire_ratio": pub_bytes / canonical_bytes,
                        "encode_s": round(max(r["encode_s"] for r in records), 4),
                        "write_s": round(max(r["write_s"] for r in records), 4),
                        "seal_s": round(seal_s, 4),
                    }
                )

        # Phase 2: boot SGLang, apply every (codec, ratio) under steady decode traffic, verify parity.
        gpus = ",".join(str(i) for i in range(spec.gpus))
        dummy_cfg = harness.Config(
            gpu=spec.gpu,
            rollout_checkpoint=spec.checkpoint,
            trainer_checkpoint=spec.checkpoint,
            megatron_model_type="",
            train_args="",
            engine_args=spec.engine_args,
            env=spec.env,
            engine_gpus=spec.gpus,
        )
        engine_log = log_dir / "engine.log"
        boot_started = time.monotonic()
        engine = harness.Engine(
            str(model_dir), dummy_cfg, gpus, harness.ENGINE_PORT, engine_log
        )
        engines.append(engine)
        engine.wait()
        engine.warm_up()
        result["engine_boot_s"] = round(time.monotonic() - boot_started, 3)

        state_v0 = engine.state()
        info = engine.post("/get_gpu_delta_info", {"engine_id": "bench-engine"})
        participants = [row["identity"] for row in info["participants"]]
        client = _EngineClient(engine)

        windows: list[tuple[str, float, float]] = []
        codec_results: dict[str, list[dict]] = {}
        final_states: dict[str, dict] = {}
        reverse_checks: dict[str, dict] = {}

        with _Traffic(engine.url, TRAFFIC_CONCURRENCY) as traffic:
            t0 = time.time()
            time.sleep(2 * TRAFFIC_WINDOW_S)
            windows.append(("baseline", t0 + TRAFFIC_WINDOW_S, time.time()))

            for codec_idx, codec in enumerate(codecs):
                rows = []
                for idx, (pub, stats) in enumerate(
                    zip(publications[codec], pub_stats[codec], strict=True), 1
                ):
                    win_start = time.time()
                    t_act = time.monotonic()
                    reply = asyncio.run(
                        activate_engine(
                            client,
                            pub,
                            participants,
                            uuid.uuid4().hex,
                            f"{codec}-v{idx}",
                            1800,
                            pause_mode="in_place",
                        )
                    )
                    activate_s = time.monotonic() - t_act
                    windows.append((f"{codec}-v{idx}", win_start, time.time()))
                    rows.append(
                        {
                            **stats,
                            "activate_s": round(activate_s, 4),
                            "timings": reply["timings"],
                        }
                    )
                    time.sleep(TRAFFIC_WINDOW_S)
                codec_results[codec] = rows
                final_states[codec] = engine.state()

                # Reverse back to v0 to verify round-trip exactness and prepare for next codec.
                if codec_idx < len(codecs) - 1 or not write_target:
                    for idx, pub in enumerate(reversed(publications[codec]), 1):
                        asyncio.run(
                            activate_engine(
                                client,
                                pub,
                                participants,
                                uuid.uuid4().hex,
                                f"{codec}-rev{idx}",
                                1800,
                                pause_mode="in_place",
                                reverse=True,
                            )
                        )
                    reverse_checks[codec] = harness.compare(engine.state(), state_v0)

        result["traffic"] = {
            "completed": len(traffic.done),
            "failed": traffic.failed[:20],
        }
        result["throughput_tok_s"] = _decode_throughput(
            engine_log.read_text(errors="replace"), windows
        )
        result["results"] = codec_results

        checks: dict[str, dict] = {}
        # Confirm mutated state actually differs from v0.
        first_codec = codecs[0]
        diff_from_v0 = harness.compare(final_states[first_codec], state_v0)
        checks["mutated_vs_v0"] = {
            "differ_count": len(diff_from_v0["differ"]),
            "only_one": diff_from_v0["only_one"],
        }
        if len(codecs) > 1:
            for other in codecs[1:]:
                checks[f"{first_codec}_vs_{other}"] = harness.compare(
                    final_states[first_codec], final_states[other]
                )
        for codec, rev in reverse_checks.items():
            checks[f"{codec}_reverse_to_v0"] = rev

        engine.stop()
        if target_dir is not None:
            ref = harness.Engine(
                str(target_dir),
                dummy_cfg,
                gpus,
                harness.ENGINE_PORT,
                log_dir / "ref.log",
            )
            engines.append(ref)
            ref.wait()
            ref_state = ref.state()
            ref.stop()
            for codec in codecs:
                checks[f"{codec}_vs_reference"] = harness.compare(
                    final_states[codec], ref_state
                )
        result["checks"] = checks
    except Exception as error:
        result["error"] = repr(error)
    finally:
        for engine in engines:
            engine.stop()
        shutil.rmtree(work_dir, ignore_errors=True)
        (log_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        harness.data.commit()
        harness.sglang_cache.commit()
    return result


@app.local_entrypoint()
def main(
    model: str = "qwen3.6-35b-a3b-nvfp4",
    ratios: str = "0.001,0.005,0.010",
    codecs: str = "gap-zstd,bitcomp-zstd",
    seed: int = 42,
    out: str = "",
):
    spec = BENCH_MODELS[model]
    ratio_list = [float(x) for x in ratios.split(",") if x.strip()]
    codec_list = [x.strip() for x in codecs.split(",") if x.strip()]
    fn = {
        ("B200", 1): bench_b200_1,
        ("B200", 8): bench_b200_8,
        ("B300", 8): bench_b300_8,
    }[(spec.gpu, spec.gpus)]
    result = fn.remote(model, ratio_list, codec_list, seed)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2)[:8000])
    failures = _failures(result)
    if failures:
        raise SystemExit(f"engine sync bench FAILED: {failures}")
    print("engine sync bench passed")


def _failures(result: dict) -> list[str]:
    if result.get("error"):
        return [result["error"]]
    failures = []
    if result.get("traffic", {}).get("failed"):
        failures.append(f"traffic failures: {result['traffic']['failed'][:5]}")
    checks = result.get("checks", {})
    mut = checks.get("mutated_vs_v0", {})
    if mut.get("differ_count", 0) == 0 or mut.get("only_one"):
        failures.append(f"weights did not mutate from v0: {mut}")
    for name, check in checks.items():
        if name == "mutated_vs_v0":
            continue
        if check.get("differ") or check.get("only_one") or not check.get("tensors"):
            failures.append(f"check {name} failed: {json.dumps(check)[:1000]}")
    return failures
