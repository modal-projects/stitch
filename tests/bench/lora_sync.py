"""Full-model SGLang disk-lora sync profiler under steady 32-stream SSE decode traffic.

Synthesizes byte-balanced 8-shard PEFT adapter versions directly from the checkpoint's
safetensors headers, serves them over a live SGLang engine with startup pre-pinning and
`lora_slot_check` installed, and profiles both `in_place` and `retract` pause modes.

    modal run tests/bench/lora_sync.py --model qwen3.6-35b-a3b-bf16 --out report.json
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parents[1] / "e2e"))
import harness  # noqa: E402
from configs import (  # noqa: E402
    _DSV41_FULL_PREFILL,
    _DSV41_LORA_TARGETS,
    _GLM53_FLASH_LORA_TARGETS,
    _QWEN3_5_SERVE,
    DSV41_ENV,
    _lora_engine,
    dp_attention,
)

TRAFFIC_CONCURRENCY = 32
TRAFFIC_WINDOW_S = 8.0
DEFAULT_RANK = 32
DEFAULT_SHARDS = 8
DECODE_RE = re.compile(
    r"^\[(\S+ \S+)( DP(\d+))?[^\]]*\] Decode batch.*gen throughput \(token/s\): ([\d.]+)"
)
EXPERT_PER_RE = re.compile(
    r"^(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$"
)
EXPERT_PACKED_RE = re.compile(r"^(.+\.experts)\.(gate_up_proj|down_proj)(?:\.weight)?$")


@dataclass(frozen=True)
class LoraBenchModel:
    """Full-size model serving topology for SGLang disk-lora engine profiling."""

    gpu: str
    gpus: int
    checkpoint: str
    engine_args: str
    target_leaves: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    shared_outer: bool = True
    pinned: bool = False
    strip_prefix: str = ""
    key_prefix: str = "base_model.model."
    config_targets: tuple[str, ...] = ()
    frozen: tuple[str, ...] = (
        "model.visual.",
        "visual.",
        "vision.",
        "aligner.",
        "mtp.",
        "image_",
    )


_QWEN3_5_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
_DSV41_LEAVES = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b", "w1", "w2", "w3")
_DSV41_CONFIG_TARGETS = (
    "layers.*.attn.wq_a",
    "layers.*.attn.wq_b",
    "layers.*.attn.wkv",
    "layers.*.attn.wo_a",
    "layers.*.attn.wo_b",
    "layers.*.ffn.experts.w1",
    "layers.*.ffn.experts.w2",
    "layers.*.ffn.experts.w3",
    "layers.*.ffn.shared_experts.w1",
    "layers.*.ffn.shared_experts.w2",
    "layers.*.ffn.shared_experts.w3",
)
_GLM53_FLASH_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "b_proj",
    "f_a_proj",
    "f_b_proj",
    "g_a_proj",
    "g_b_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "gate_proj",
    "up_proj",
    "down_proj",
)


LORA_BENCH_MODELS: dict[str, LoraBenchModel] = {
    "qwen3.6-35b-a3b-bf16": LoraBenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-bf16",
        engine_args="--tp-size 1 "
        + _QWEN3_5_SERVE
        + "--moe-runner-backend triton "
        + _lora_engine(2),
        target_leaves=_QWEN3_5_LEAVES,
        shared_outer=True,
        pinned=False,
        strip_prefix="model.language_model.",
    ),
    "qwen3.6-35b-a3b-bf16-dp8": LoraBenchModel(
        gpu="B200",
        gpus=8,
        checkpoint="qwen3-6-35b-a3b-release-bf16",
        engine_args=dp_attention(8)
        + "--enable-dp-lm-head "
        + _QWEN3_5_SERVE
        + "--moe-runner-backend triton "
        + _lora_engine(2),
        target_leaves=_QWEN3_5_LEAVES,
        shared_outer=True,
        pinned=True,
        strip_prefix="model.language_model.",
    ),
    "qwen3.6-35b-a3b-nvfp4": LoraBenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-nvfp4-miles",
        engine_args="--tp-size 1 "
        + _QWEN3_5_SERVE
        + "--moe-runner-backend marlin "
        + _lora_engine(2),
        target_leaves=_QWEN3_5_LEAVES,
        shared_outer=True,
        pinned=False,
        strip_prefix="model.language_model.",
    ),
    "qwen3.8-27b-bf16": LoraBenchModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-8-27b-release-bf16",
        engine_args="--tp-size 1 " + _QWEN3_5_SERVE + _lora_engine(2, experts=False),
        target_leaves=_QWEN3_5_LEAVES,
        shared_outer=False,
        pinned=False,
        strip_prefix="model.language_model.",
    ),
    "dsv4.1-bf16-dp8": LoraBenchModel(
        gpu="B300",
        gpus=8,
        checkpoint="deepseek-v4-1-flash-1017-release-bf16-miles",
        engine_args=dp_attention(8)
        + "--enable-dp-lm-head --attention-backend dsv4 --moe-runner-backend triton "
        "--mem-fraction-static 0.85 "
        + _DSV41_FULL_PREFILL
        + _lora_engine(2, targets=_DSV41_LORA_TARGETS),
        target_leaves=_DSV41_LEAVES,
        env=DSV41_ENV | {"SGLANG_DSV4_FP4_EXPERTS": "0"},
        shared_outer=True,
        pinned=True,
        key_prefix="",
        config_targets=_DSV41_CONFIG_TARGETS,
    ),
    "glm5.3-flash-nvfp4": LoraBenchModel(
        gpu="B200",
        gpus=8,
        checkpoint="glm5-3-flash-nvfp4",
        engine_args=dp_attention(8) + "--enable-dp-lm-head --moe-runner-backend marlin "
        "--dsa-prefill-backend tilelang --dsa-decode-backend tilelang --kv-cache-dtype bfloat16 "
        "--chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.7 "
        "--disable-flashinfer-autotune --cuda-graph-max-bs-decode 128 "
        + _lora_engine(2, targets=_GLM53_FLASH_LORA_TARGETS),
        target_leaves=_GLM53_FLASH_LEAVES,
        shared_outer=True,
        pinned=True,
        strip_prefix="model.language_model.",
        frozen=(
            "vision",
            "visual",
            "audio",
            "aligner.",
            "mtp.",
            "layers.45.",
            "kv_b_proj",
            "image_",
        ),
    ),
}

app = modal.App(
    "stitch-lora-sync-bench",
    image=harness.image.add_local_python_source("harness"),
)
SINGLE_GPU = dict(
    cpu=32,
    memory=262144,
    ephemeral_disk=1048576,
    timeout=3 * 3600,
    volumes={
        harness.CHECKPOINTS: harness.checkpoints,
        harness.DATA: harness.data,
        harness.SGLANG_CACHE: harness.sglang_cache,
    },
)


@app.function(gpu="B200:1", **SINGLE_GPU)
def bench_b200_1(model: str, rank: int, shards: int, seed: int) -> dict:
    return _bench(model, rank, shards, seed)


@app.function(gpu="B200:8", **harness.NODE)
@modal.clustered(size=1)
def bench_b200_8(model: str, rank: int, shards: int, seed: int) -> dict:
    return _bench(model, rank, shards, seed)


@app.function(gpu="B300:8", **harness.NODE)
@modal.clustered(size=1)
def bench_b300_8(model: str, rank: int, shards: int, seed: int) -> dict:
    return _bench(model, rank, shards, seed)


@app.local_entrypoint()
def main(
    model: str = "qwen3.6-35b-a3b-bf16",
    rank: int = DEFAULT_RANK,
    shards: int = DEFAULT_SHARDS,
    seed: int = 42,
    out: str = "",
):
    spec = LORA_BENCH_MODELS[model]
    fn = (
        bench_b200_1
        if spec.gpus == 1
        else {"B200": bench_b200_8, "B300": bench_b300_8}[spec.gpu]
    )
    result = fn.remote(model, rank, shards, seed)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2)[:8000])
    failures = _failures(result)
    if failures:
        raise SystemExit(f"lora_sync bench FAILED: {failures}")
    print("lora_sync bench passed")


def _failures(result: dict) -> list[str]:
    if result.get("error"):
        return [result["error"]]
    failures = []
    if result["traffic"]["failed"]:
        failures.append(f"traffic failures: {result['traffic']['failed'][:5]}")
    base_check = result["checks"]["base_unchanged"]
    if base_check["differ"] or base_check["only_one"] or not base_check["tensors"]:
        failures.append(f"base weights mutated: {base_check}")
    for mode, ranks in result["checks"]["lora_slots"].items():
        for idx, counts in enumerate(ranks):
            if (
                not counts["written"]
                or counts["mismatch"]
                or counts["unwritten_nonzero"]
                or counts["written_outside_regions"]
            ):
                failures.append(f"{mode} rank {idx} slot mismatch: {counts}")
    for mode, rows in result["results"].items():
        for row in rows:
            if row["observed_version"] != row["expected_version"]:
                failures.append(
                    f"{mode} v{row['version']} version mismatch: "
                    f"got {row['observed_version']!r}, expected {row['expected_version']!r}"
                )
    return failures


def _read_safetensors_headers(
    checkpoint: Path,
) -> dict[str, tuple[str, tuple[int, ...]]]:
    """Reads tensor dtypes and shapes from safetensors headers without loading tensor bytes."""
    import struct

    headers: dict[str, tuple[str, tuple[int, ...]]] = {}
    for path in sorted(checkpoint.glob("*.safetensors")):
        with path.open("rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(header_len))
        for name, info in meta.items():
            if name == "__metadata__":
                continue
            headers[name] = (info["dtype"], tuple(info["shape"]))
    return headers


def _discover_lora_specs(
    checkpoint: Path, spec: LoraBenchModel
) -> list[tuple[str, str, tuple[int, ...]]]:
    """Discovers PEFT adapter tensor specs `(peft_name, kind, shape_info)` from checkpoint headers."""
    headers = _read_safetensors_headers(checkpoint)
    target_set = set(spec.target_leaves)
    dense_specs: list[tuple[str, str, tuple[int, ...]]] = []
    # (experts_prefix, proj) -> (max_expert_id, out_dim, in_dim)
    expert_groups: dict[tuple[str, str], list[int]] = {}

    for raw_name, (dtype, shape) in sorted(headers.items()):
        if any(tok in raw_name for tok in spec.frozen):
            continue
        if not raw_name.endswith(".weight") and not EXPERT_PACKED_RE.match(raw_name):
            continue
        norm_name = raw_name
        if spec.strip_prefix and norm_name.startswith(spec.strip_prefix):
            norm_name = "model." + norm_name.removeprefix(spec.strip_prefix)

        m_per = EXPERT_PER_RE.match(norm_name)
        if m_per:
            prefix, eid_s, proj = m_per.groups()
            if proj not in target_set:
                continue
            out_dim, in_dim = shape[0], shape[1] * (2 if dtype == "U8" else 1)
            entry = expert_groups.setdefault((prefix, proj), [0, out_dim, in_dim])
            entry[0] = max(entry[0], int(eid_s) + 1)
            continue

        m_packed = EXPERT_PACKED_RE.match(norm_name)
        if m_packed:
            prefix, proj = m_packed.groups()
            num_experts = shape[0]
            if proj == "gate_up_proj" and "gate_proj" in target_set:
                out_dim = shape[1] // 2
                in_dim = shape[2] * (2 if dtype == "U8" else 1)
                expert_groups[(prefix, "gate_proj")] = [num_experts, out_dim, in_dim]
                expert_groups[(prefix, "up_proj")] = [num_experts, out_dim, in_dim]
            elif proj == "down_proj" and "down_proj" in target_set:
                out_dim = shape[1]
                in_dim = shape[2] * (2 if dtype == "U8" else 1)
                expert_groups[(prefix, "down_proj")] = [num_experts, out_dim, in_dim]
            continue

        if len(shape) != 2 or not norm_name.endswith(".weight"):
            continue
        module_path = norm_name.removesuffix(".weight")
        leaf = module_path.rsplit(".", 1)[-1]
        if leaf not in target_set:
            continue
        out_dim, in_dim = shape[0], shape[1] * (2 if dtype == "U8" else 1)
        if spec.config_targets and (
            re.sub(r"layers\.\d+\.", "layers.*.", module_path)
            not in spec.config_targets
        ):
            continue
        dense_specs.append(
            (f"{spec.key_prefix}{module_path}", "dense", (out_dim, in_dim))
        )

    for (prefix, proj), (num_experts, out_dim, in_dim) in sorted(expert_groups.items()):
        module_path = f"{prefix}.{proj}"
        if spec.config_targets and (
            re.sub(r"layers\.\d+\.", "layers.*.", module_path)
            not in spec.config_targets
        ):
            continue
        kind = "expert_down" if proj in ("down_proj", "w2") else "expert_gate_up"
        dense_specs.append(
            (f"{spec.key_prefix}{module_path}", kind, (num_experts, out_dim, in_dim))
        )
    return dense_specs


def _write_adapter_version(
    out_dir: Path,
    tensor_specs: list[tuple[str, str, tuple[int, ...]]],
    rank: int,
    shards: int,
    seed: int,
    shared_outer: bool,
    config_targets: tuple[str, ...] = (),
) -> dict:
    """Writes one byte-balanced sharded PEFT adapter version directory."""
    import safetensors.torch
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    shard_tensors: list[dict[str, torch.Tensor]] = [{} for _ in range(shards)]
    shard_bytes = [0] * shards
    target_modules: set[str] = set()

    def _add(key: str, shape: tuple[int, ...]):
        owner = min(range(shards), key=shard_bytes.__getitem__)
        # Small non-zero BF16 weights so forward passes stay numerically stable.
        tensor = (torch.randn(shape, generator=gen, dtype=torch.float32) * 1e-3).to(
            torch.bfloat16
        )
        shard_tensors[owner][key] = tensor
        shard_bytes[owner] += tensor.numel() * tensor.element_size()

    for base_name, kind, dims in tensor_specs:
        target_modules.add(base_name.rsplit(".", 1)[-1])
        if kind == "dense":
            out_dim, in_dim = dims
            _add(f"{base_name}.lora_A.weight", (rank, in_dim))
            _add(f"{base_name}.lora_B.weight", (out_dim, rank))
        elif kind == "expert_gate_up":
            num_experts, out_dim, in_dim = dims
            if shared_outer:
                _add(f"{base_name}.lora_A.weight", (1, rank, in_dim))
                _add(f"{base_name}.lora_B.weight", (num_experts, out_dim, rank))
            else:
                _add(f"{base_name}.lora_A.weight", (num_experts, rank, in_dim))
                _add(f"{base_name}.lora_B.weight", (num_experts, out_dim, rank))
        elif kind == "expert_down":
            num_experts, out_dim, in_dim = dims
            if shared_outer:
                _add(f"{base_name}.lora_A.weight", (num_experts, rank, in_dim))
                _add(f"{base_name}.lora_B.weight", (1, out_dim, rank))
            else:
                _add(f"{base_name}.lora_A.weight", (num_experts, rank, in_dim))
                _add(f"{base_name}.lora_B.weight", (num_experts, out_dim, rank))

    non_empty = 0
    for idx, tensors in enumerate(shard_tensors):
        if not tensors:
            continue
        non_empty += 1
        Path(out_dir, f"adapter_model-{idx:05d}.safetensors").write_bytes(
            safetensors.torch.save(tensors)
        )
    config = {
        "peft_type": "LORA",
        "r": rank,
        "lora_alpha": rank,
        "target_modules": list(config_targets)
        if config_targets
        else sorted(target_modules),
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    Path(out_dir, "adapter_config.json").write_text(json.dumps(config, indent=2))
    nonzero_bytes = [b for b in shard_bytes if b > 0]
    return {
        "total_bytes": sum(shard_bytes),
        "shards": non_empty,
        "tensor_count": sum(len(t) for t in shard_tensors),
        "shard_skew_ratio": round(max(nonzero_bytes) / min(nonzero_bytes), 4)
        if nonzero_bytes
        else 1.0,
    }


class _LoraTraffic:
    """Steady SSE streaming decode traffic against a served LoRA adapter, tracking ITL spikes."""

    def __init__(self, url: str, lora_name: str, concurrency: int):
        self.url, self.lora_name, self.concurrency = url, lora_name, concurrency
        self.stop_event = threading.Event()
        self.completed = 0
        self.failed: list[str] = []
        self.itls_ms: list[tuple[float, float]] = []  # (timestamp, gap_ms)
        self._lock = threading.Lock()
        self._threads: list[threading.Thread] = []

    def start(self) -> None:
        for i in range(self.concurrency):
            t = threading.Thread(target=self._worker, args=(i,), daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self.stop_event.set()
        for t in self._threads:
            t.join(timeout=30)

    def itl_stats(self, t0: float, t1: float) -> dict:
        with self._lock:
            vals = sorted(ms for ts, ms in self.itls_ms if t0 <= ts <= t1)
        if not vals:
            return {"count": 0}
        n = len(vals)
        return {
            "count": n,
            "p50_ms": round(vals[int(0.50 * (n - 1))], 2),
            "p95_ms": round(vals[int(0.95 * (n - 1))], 2),
            "p99_ms": round(vals[int(0.99 * (n - 1))], 2),
            "max_ms": round(vals[-1], 2),
        }

    def _worker(self, idx: int) -> None:
        payload = json.dumps(
            {
                "text": f"Write a short numbered list of observations about stream {idx}.",
                "lora_path": self.lora_name,
                "stream": True,
                "sampling_params": {
                    "temperature": 0.7,
                    "max_new_tokens": 128,
                    "ignore_eos": True,
                },
            }
        ).encode()
        while not self.stop_event.is_set():
            req = urllib.request.Request(
                f"{self.url}/generate",
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=180) as reply:
                    last = None
                    for raw in reply:
                        if self.stop_event.is_set():
                            break
                        if not raw.startswith(b"data:"):
                            continue
                        now = time.monotonic()
                        if last is not None:
                            with self._lock:
                                self.itls_ms.append((now, (now - last) * 1000.0))
                        last = now
                with self._lock:
                    self.completed += 1
            except Exception as err:
                if not self.stop_event.is_set():
                    with self._lock:
                        self.failed.append(f"worker {idx}: {err}")
                    time.sleep(0.2)


def _decode_throughput(log: Path, t0_wall: float, t1_wall: float) -> float | None:
    if not log.exists():
        return None
    samples: list[float] = []
    for line in log.read_text(errors="replace").splitlines():
        m = DECODE_RE.match(line)
        if not m:
            continue
        try:
            ts = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            continue
        if t0_wall <= ts <= t1_wall:
            samples.append(float(m.group(4)))
    return round(sum(samples) / len(samples), 2) if samples else None


def _bench(model: str, rank: int, shards: int, seed: int) -> dict:
    spec = LORA_BENCH_MODELS[model]
    revisions = harness.install_overlays()
    stamp = f"{datetime.now():%m%d-%H%M%S}-{os.urandom(2).hex()}"
    log_dir = Path(harness.DATA, "bench", "lora_sync", model, stamp)
    log_dir.mkdir(parents=True, exist_ok=True)
    work_dir = Path("/tmp/lora-sync-bench")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)

    result: dict = {
        "model": model,
        "checkpoint": spec.checkpoint,
        "gpu": spec.gpu,
        "gpus": spec.gpus,
        "rank": rank,
        "shards": shards,
        "pinned": spec.pinned,
        "revisions": revisions,
        "host": harness._host(),
        "log_dir": str(log_dir),
        "results": {},
        "throughput_tok_s": {},
        "checks": {"lora_slots": {}},
    }

    checkpoint = Path(harness.CHECKPOINTS, spec.checkpoint)
    t_gen0 = time.monotonic()
    tensor_specs = _discover_lora_specs(checkpoint, spec)
    version_dirs: dict[int, Path] = {}
    adapter_meta = None
    for v in (1, 2, 3):
        vdir = work_dir / f"miles_lora_bench_v{v}"
        adapter_meta = _write_adapter_version(
            vdir,
            tensor_specs,
            rank,
            shards,
            seed + v * 997,
            spec.shared_outer,
            spec.config_targets,
        )
        version_dirs[v] = vdir
    result["adapter"] = {
        **adapter_meta,
        "generate_3_versions_s": round(time.monotonic() - t_gen0, 3),
    }

    cfg = harness.Config(
        gpu=spec.gpu,
        rollout_checkpoint=spec.checkpoint,
        trainer_checkpoint=spec.checkpoint,
        megatron_model_type="",
        train_args="",
        engine_args=spec.engine_args,
        env=spec.env,
        train_gpus=spec.gpus,
        engine_gpus=spec.gpus,
        served_lora=True,
    )
    gpus = ",".join(map(str, range(spec.gpus)))
    engine_log = log_dir / "engine.log"
    engine = harness.Engine(str(checkpoint), cfg, gpus, harness.ENGINE_PORT, engine_log)
    traffic: _LoraTraffic | None = None
    try:
        t_boot = time.monotonic()
        engine.wait()
        engine.warm_up()
        result["engine_boot_s"] = round(time.monotonic() - t_boot, 3)
        base_v0 = engine.state()

        # Check whether startup pre-pin ran cleanly.
        log_text = engine_log.read_text(errors="replace")
        result["prepin_logged"] = (
            "pre-pinned" in log_text.lower() or "prepin" in log_text.lower()
        )

        # Initial load (v1) so traffic can stream through miles_lora immediately.
        t0 = time.monotonic()
        engine.post(
            "/update_lora_adapter",
            {
                "lora_name": harness.LORA_ADAPTER,
                "lora_path": str(version_dirs[1]),
                "weight_version": "1",
                "pause_mode": "in_place",
                "pinned": spec.pinned,
            },
        )
        result["initial_load_s"] = round(time.monotonic() - t0, 4)

        # Warm up Triton LoRA prefill/decode kernels once before starting steady traffic.
        engine.post(
            "/generate",
            {
                "text": ["Warmup prompt for LoRA kernels."] * TRAFFIC_CONCURRENCY,
                "lora_path": harness.LORA_ADAPTER,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 8},
            },
        )

        traffic = _LoraTraffic(engine.url, harness.LORA_ADAPTER, TRAFFIC_CONCURRENCY)
        traffic.start()
        w0 = time.time()
        m0 = time.monotonic()
        time.sleep(TRAFFIC_WINDOW_S)
        result["throughput_tok_s"]["baseline"] = _decode_throughput(
            engine_log, w0, time.time()
        )
        result["baseline_itl"] = traffic.itl_stats(m0, time.monotonic())

        version_counter = 1
        for mode in ("in_place", "retract"):
            rows = []
            for target_v in (2, 3, 2):
                version_counter += 1
                expected_ver = str(version_counter)
                t_start = time.monotonic()
                engine.post(
                    "/update_lora_adapter",
                    {
                        "lora_name": harness.LORA_ADAPTER,
                        "lora_path": str(version_dirs[target_v]),
                        "weight_version": expected_ver,
                        "pause_mode": mode,
                        "pinned": spec.pinned,
                    },
                )
                update_s = time.monotonic() - t_start
                t_end = time.monotonic()
                with urllib.request.urlopen(
                    f"{engine.url}/model_info", timeout=30
                ) as rep:
                    mi = json.loads(rep.read())
                obs_ver = (mi.get("lora_weight_versions") or {}).get(
                    harness.LORA_ADAPTER, mi.get("weight_version")
                )
                w_start = time.time()
                time.sleep(TRAFFIC_WINDOW_S)
                rows.append(
                    {
                        "version": version_counter,
                        "adapter_v": target_v,
                        "update_s": round(update_s, 4),
                        "expected_version": expected_ver,
                        "observed_version": obs_ver,
                        "itl_during_update": traffic.itl_stats(t_start, t_end + 1.0),
                        "steady_tok_s": _decode_throughput(
                            engine_log, w_start, time.time()
                        ),
                    }
                )
            result["results"][mode] = rows
            result["checks"]["lora_slots"][mode] = engine.check_lora_slot(
                harness.LORA_ADAPTER, str(version_dirs[2]), tag=mode
            )

        traffic.stop()
        result["traffic"] = {
            "completed": traffic.completed,
            "failed": traffic.failed,
        }
        result["checks"]["base_unchanged"] = harness.compare(engine.state(), base_v0)
    except Exception as err:
        result["error"] = repr(err)
        if traffic is not None:
            traffic.stop()
            result.setdefault(
                "traffic", {"completed": traffic.completed, "failed": traffic.failed}
            )
    finally:
        engine.stop()
        (log_dir / "result.json").write_text(json.dumps(result, indent=2))
        harness.data.commit()
        harness.sglang_cache.commit()
    return result
