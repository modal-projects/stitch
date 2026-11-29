"""Full-model Multi-LoRA `in_place` vs `snapshot` profiler and standalone Miles Tinker value-proof.

Measures on real SGLang engines (zero Stitch):
1. Multi-turn cross-step `in_place` vs `snapshot` value proof:
   - Prefix KV cache hit rate across weight updates (`cached_tokens / prompt_tokens`)
   - End-to-end throughput (tok/s), TTFT, and decode ITL
   - Per-adapter `weight_version`, `weight_versions`, and `prefill_weight_versions` isolation
2. Scale & contention sweep (`N=4, 16, 32` tenants with `max_loras_per_batch=8`):
   - Resident `in_place` update latency vs non-resident catalog re-point (~2 ms)
   - Concurrent `N`-tenant update burst (`lora_update_lock` contention check)
   - Cold mixed-LoRA batch latency vs steady state
   - Live decode SSE ITL (p50 / p99 / max) during concurrent updates
3. Byte-exact multi-adapter GPU LoRA slot parity and base-weight immutability.
4. Standalone Miles Tinker (`InPlaceAdapters` + `MilesBackend`) verification:
   - Concurrent multi-tenant updates, `n=num_samples` batching, per-token `weight_version`,
     bad-adapter fault isolation, and adapter delete/unload.

Usage:
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/bench/multi_lora_sync.py --model qwen3.6-35b-a3b-bf16
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/bench/multi_lora_sync.py --model glm5.3-flash-nvfp4
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/bench/multi_lora_sync.py --model dsv4.1-bf16-tp8
"""

import asyncio
import concurrent.futures
import json
import os
import statistics
import sys
import tempfile
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parents[1] / "e2e"))
sys.path.insert(0, str(Path(__file__).parent))
import harness  # noqa: E402
import lora_sync  # noqa: E402
from configs import (  # noqa: E402
    _DSV41_FULL_PREFILL,
    _DSV41_LORA_TARGETS,
    _GLM53_FLASH_LORA_TARGETS,
    _QWEN3_5_SERVE,
    DSV41_ENV,
    _lora_engine,
)

MAX_LORAS_PER_BATCH = 8
DEFAULT_RANK = 16
DEFAULT_SHARDS = 4


@dataclass(frozen=True)
class MultiLoraModel:
    gpu: str
    gpus: int
    checkpoint: str
    engine_args: str
    target_leaves: tuple[str, ...]
    tenant_counts: tuple[int, ...] = (4, 16)
    has_radix_cache: bool = True
    run_tinker_gateway: bool = False
    env: dict[str, str] = field(default_factory=dict)
    shared_outer: bool = True
    strip_prefix: str = ""
    key_prefix: str = "base_model.model."
    config_targets: tuple[str, ...] = ()
    frozen: tuple[str, ...] = (
        "vision",
        "visual",
        "audio",
        "aligner.",
        "mtp.",
        "image_",
    )


MODELS: dict[str, MultiLoraModel] = {
    "qwen3.6-35b-a3b-bf16": MultiLoraModel(
        gpu="B200",
        gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-bf16",
        engine_args="--tp-size 1 "
        + _QWEN3_5_SERVE
        + "--moe-runner-backend triton --enable-prefill-weight-versions "
        + _lora_engine(MAX_LORAS_PER_BATCH),
        target_leaves=lora_sync._QWEN3_5_LEAVES,
        tenant_counts=(4, 16, 32),
        has_radix_cache=True,
        run_tinker_gateway=True,
        strip_prefix="model.language_model.",
    ),
    "glm5.3-flash-nvfp4": MultiLoraModel(
        gpu="B200",
        gpus=8,
        checkpoint="glm5-3-flash-nvfp4",
        engine_args="--tp-size 8 --ep-size 8 --moe-a2a-backend none "
        "--moe-runner-backend marlin "
        "--dsa-prefill-backend tilelang --dsa-decode-backend tilelang "
        "--kv-cache-dtype bfloat16 --chunked-prefill-size 8192 "
        "--disable-radix-cache --mem-fraction-static 0.7 "
        "--disable-flashinfer-autotune --cuda-graph-max-bs-decode 128 "
        + _lora_engine(MAX_LORAS_PER_BATCH, targets=_GLM53_FLASH_LORA_TARGETS),
        target_leaves=lora_sync._GLM53_FLASH_LEAVES,
        tenant_counts=(4, 16),
        has_radix_cache=False,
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
    "dsv4.1-bf16-tp8": MultiLoraModel(
        gpu="B300",
        gpus=8,
        checkpoint="deepseek-v4-1-flash-1017-release-bf16-miles",
        engine_args="--tp-size 8 --ep-size 8 --moe-a2a-backend none "
        "--attention-backend dsv4 --moe-runner-backend triton "
        "--enable-prefill-weight-versions --mem-fraction-static 0.80 "
        + _DSV41_FULL_PREFILL
        + _lora_engine(MAX_LORAS_PER_BATCH, targets=_DSV41_LORA_TARGETS),
        target_leaves=lora_sync._DSV41_LEAVES,
        tenant_counts=(4, 16),
        has_radix_cache=True,
        env=DSV41_ENV | {"SGLANG_DSV4_FP4_EXPERTS": "0"},
        key_prefix="",
        config_targets=lora_sync._DSV41_CONFIG_TARGETS,
    ),
}

app = modal.App(
    "stitch-multi-lora-bench",
    image=harness.image.add_local_python_source("harness").add_local_python_source(
        "lora_sync"
    ),
)


@app.function(gpu="B200:1", **lora_sync.SINGLE_GPU)
def bench_b200_1(model: str, rank: int, shards: int) -> dict:
    return _bench(model, rank, shards)


@app.function(gpu="B200:8", **harness.NODE)
@modal.clustered(size=1)
def bench_b200_8(model: str, rank: int, shards: int) -> dict:
    return _bench(model, rank, shards)


@app.function(gpu="B300:8", **harness.NODE)
@modal.clustered(size=1)
def bench_b300_8(model: str, rank: int, shards: int) -> dict:
    return _bench(model, rank, shards)


@app.local_entrypoint()
def main(
    model: str = "qwen3.6-35b-a3b-bf16",
    rank: int = DEFAULT_RANK,
    shards: int = DEFAULT_SHARDS,
    out: str = "",
):
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choices: {sorted(MODELS)}")
    spec = MODELS[model]
    fn = {
        ("B200", 1): bench_b200_1,
        ("B200", 8): bench_b200_8,
        ("B300", 8): bench_b300_8,
    }[(spec.gpu, spec.gpus)]
    report = fn.remote(model, rank, shards)
    text = json.dumps(report, indent=2)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")
    if report.get("error"):
        raise SystemExit(1)


def _post_json(url: str, body: dict, timeout: float = 300.0) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as rep:
        raw = rep.read()
        return (
            json.loads(raw)
            if raw.lstrip().startswith((b"{", b"["))
            else {"raw": raw.decode(errors="replace")}
        )


def _get_json(url: str, timeout: float = 30.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as rep:
        return json.loads(rep.read())


def _multi_turn_tokens(
    tenant: int, conv: int, turn: int, sys_len: int = 512, task_len: int = 512
) -> list[int]:
    """Realistic multi-turn sequence: shared per-tenant system prompt + per-conv task + monotonic turns."""
    # Keep token IDs safely within vocab (100..20000).
    sys_offset = 100 + (tenant * 409) % 4000
    tokens = [sys_offset + (i * 5) % 2000 for i in range(sys_len)]
    task_offset = 2500 + (tenant * 409 + conv * 53) % 3500
    tokens.extend(task_offset + (i * 7) % 3000 for i in range(task_len))
    for t in range(1, turn + 1):
        turn_offset = 6000 + ((tenant * 31 + conv * 17 + t * 97) % 8000)
        tokens.extend(turn_offset + (i * 3) % 2000 for i in range(256))
    return tokens


def _run_multi_turn_experiment(
    engine_url: str,
    mode: str,
    n_tenants: int,
    convs_per_tenant: int,
    version_dirs: list[Path],
    adapter_prefix: str,
    *,
    num_steps: int = 3,
    turns_per_step: int = 3,
) -> dict:
    """Realistic multi-turn RL workload: `turns_per_step` turns per policy step across `num_steps` weight versions.

    Both `snapshot` and `in_place` enjoy normal intra-step radix KV cache reuse; the comparison isolates
    the true incremental impact at weight-update boundaries (KV retention + avoiding cold adapter loads/evictions).
    """
    turns = []
    total_prompt_tokens = 0
    total_cached_tokens = 0
    total_completion_tokens = 0
    total_update_s = 0.0
    t_overall0 = time.monotonic()

    if mode == "in_place":
        # Register initial v1 for all tenants before step 1.
        for t in range(n_tenants):
            _post_json(
                f"{engine_url}/update_lora_adapter",
                {
                    "lora_name": f"{adapter_prefix}_t{t}",
                    "lora_path": str(version_dirs[0]),
                    "weight_version": "1",
                    "pause_mode": "in_place",
                    "pinned": False,
                },
            )

    global_turn = 0
    for step in range(num_steps):
        vdir = version_dirs[step % len(version_dirs)]
        update_times = []
        if mode == "in_place" and step > 0:
            # Update all n_tenants concurrently via /update_lora_adapter.
            def _upd(t: int, _vdir: Path = vdir, _step: int = step) -> float:
                t0 = time.monotonic()
                _post_json(
                    f"{engine_url}/update_lora_adapter",
                    {
                        "lora_name": f"{adapter_prefix}_t{t}",
                        "lora_path": str(_vdir),
                        "weight_version": str(_step + 1),
                        "pause_mode": "in_place",
                        "pinned": False,
                    },
                )
                return time.monotonic() - t0

            t_upd0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=n_tenants) as pool:
                update_times = list(pool.map(_upd, range(n_tenants)))
            total_update_s += time.monotonic() - t_upd0

        tasks = [(t, c) for t in range(n_tenants) for c in range(convs_per_tenant)]

        for local_turn in range(turns_per_step):
            is_boundary = step > 0 and local_turn == 0
            is_intra = local_turn > 0

            def _one_req(
                tc: tuple[int, int],
                _vdir: Path = vdir,
                _step: int = step,
                _gturn: int = global_turn,
            ) -> dict:
                t, c = tc
                input_ids = _multi_turn_tokens(t, c, _gturn)
                if mode == "in_place":
                    body = {
                        "input_ids": input_ids,
                        "lora_path": f"{adapter_prefix}_t{t}",
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
                    }
                else:
                    name = f"{adapter_prefix}_t{t}_v{_step + 1}"
                    body = {
                        "input_ids": input_ids,
                        "lora_path": name,
                        "lora_backfill_paths": {name: str(_vdir)},
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 32},
                    }
                t0 = time.monotonic()
                rep = _post_json(f"{engine_url}/generate", body)
                lat = time.monotonic() - t0
                meta = rep["meta_info"]
                return {
                    "tenant": t,
                    "lat_s": lat,
                    "prompt_tokens": int(meta.get("prompt_tokens", len(input_ids))),
                    "cached_tokens": int(meta.get("cached_tokens", 0)),
                    "completion_tokens": int(meta.get("completion_tokens", 0)),
                    "weight_version": meta.get("weight_version"),
                    "weight_versions": meta.get("weight_versions"),
                    "prefill_weight_versions": meta.get("prefill_weight_versions"),
                }

            t_turn0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(tasks)) as pool:
                replies = list(pool.map(_one_req, tasks))
            turn_wall = time.monotonic() - t_turn0

            r_prompt = sum(x["prompt_tokens"] for x in replies)
            r_cached = sum(x["cached_tokens"] for x in replies)
            r_comp = sum(x["completion_tokens"] for x in replies)
            lats = sorted(x["lat_s"] for x in replies)
            total_prompt_tokens += r_prompt
            total_cached_tokens += r_cached
            total_completion_tokens += r_comp

            version_check = None
            if mode == "in_place":
                expected = str(step + 1)
                mismatches = [
                    x["weight_version"]
                    for x in replies
                    if x["weight_version"] != expected
                ]
                sample_pvv = replies[0].get("prefill_weight_versions")
                version_check = {
                    "expected": expected,
                    "mismatches": len(mismatches),
                    "sample_prefill_weight_versions": sample_pvv,
                }

            turns.append(
                {
                    "turn": global_turn + 1,
                    "step": step + 1,
                    "turn_in_step": local_turn + 1,
                    "post_update_boundary": is_boundary,
                    "intra_step": is_intra,
                    "wall_s": round(turn_wall, 4),
                    "update_s_max": round(max(update_times), 4)
                    if is_boundary and update_times
                    else 0.0,
                    "prompt_tokens": r_prompt,
                    "cached_tokens": r_cached,
                    "kv_hit_rate": round(r_cached / max(r_prompt, 1), 4),
                    "completion_tokens": r_comp,
                    "req_lat_p50_s": round(lats[len(lats) // 2], 4),
                    "req_lat_p99_s": round(
                        lats[min(len(lats) - 1, int(0.99 * len(lats)))], 4
                    ),
                    "req_lat_max_s": round(lats[-1], 4),
                    "version_check": version_check,
                }
            )
            global_turn += 1

    # Unload all adapters created by this experiment so the next experiment starts clean.
    if mode == "in_place":
        for t in range(n_tenants):
            _post_json(
                f"{engine_url}/unload_lora_adapter",
                {"lora_name": f"{adapter_prefix}_t{t}"},
            )
    else:
        for step in range(num_steps):
            for t in range(n_tenants):
                try:
                    _post_json(
                        f"{engine_url}/unload_lora_adapter",
                        {"lora_name": f"{adapter_prefix}_t{t}_v{step + 1}"},
                    )
                except Exception:
                    pass

    wall = time.monotonic() - t_overall0
    intra_turns = [t for t in turns if t["intra_step"]]
    boundary_turns = [t for t in turns if t["post_update_boundary"]]
    return {
        "mode": mode,
        "n_tenants": n_tenants,
        "convs_per_tenant": convs_per_tenant,
        "num_steps": num_steps,
        "turns_per_step": turns_per_step,
        "total_wall_s": round(wall, 4),
        "update_wall_s": round(total_update_s, 4),
        "overall_kv_hit_rate": round(
            total_cached_tokens / max(total_prompt_tokens, 1), 4
        ),
        "intra_step_kv_hit_rate": round(
            sum(t["cached_tokens"] for t in intra_turns)
            / max(sum(t["prompt_tokens"] for t in intra_turns), 1),
            4,
        ),
        "post_update_boundary_kv_hit_rate": round(
            sum(t["cached_tokens"] for t in boundary_turns)
            / max(sum(t["prompt_tokens"] for t in boundary_turns), 1),
            4,
        ),
        "total_tok_s": round(
            (total_prompt_tokens + total_completion_tokens) / max(wall, 1e-6), 1
        ),
        "completion_tok_s": round(total_completion_tokens / max(wall, 1e-6), 1),
        "turns": turns,
    }


def _run_scale_sweep(
    engine_url: str,
    n_tenants: int,
    version_dirs: list[Path],
    adapter_prefix: str,
) -> dict:
    """Measures resident vs non-resident update latency, concurrent burst contention, mixed-batch JIT, and ITL."""
    # 1. Define all N tenants (catalog re-point only: none loaded yet).
    t0 = time.monotonic()
    for t in range(n_tenants):
        _post_json(
            f"{engine_url}/update_lora_adapter",
            {
                "lora_name": f"{adapter_prefix}_t{t}",
                "lora_path": str(version_dirs[0]),
                "weight_version": "1",
                "pause_mode": "in_place",
                "pinned": False,
            },
        )
    define_all_s = time.monotonic() - t0

    # 2. Warm first K = min(n_tenants, MAX_LORAS_PER_BATCH) tenants into GPU slots (cold mixed-LoRA batch).
    hot_k = min(n_tenants, MAX_LORAS_PER_BATCH)

    def _fire_mixed(tag: str) -> float:
        t_s = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=hot_k) as pool:
            futs = [
                pool.submit(
                    _post_json,
                    f"{engine_url}/generate",
                    {
                        "text": f"Mixed-LoRA batch probe {tag} tenant {t}:",
                        "lora_path": f"{adapter_prefix}_t{t}",
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
                    },
                )
                for t in range(hot_k)
            ]
            for f in futs:
                f.result()
        return time.monotonic() - t_s

    cold_mixed_batch_s = _fire_mixed("cold")
    warm_mixed_batch_s = _fire_mixed("warm")

    # 3. Single hot (resident) update vs single cold (non-resident) catalog re-point.
    t0 = time.monotonic()
    rep_hot = _post_json(
        f"{engine_url}/update_lora_adapter",
        {
            "lora_name": f"{adapter_prefix}_t0",
            "lora_path": str(version_dirs[1]),
            "weight_version": "2",
            "pause_mode": "in_place",
            "pinned": False,
        },
    )
    hot_single_s = time.monotonic() - t0

    cold_single_s = None
    if n_tenants > hot_k:
        t0 = time.monotonic()
        _post_json(
            f"{engine_url}/update_lora_adapter",
            {
                "lora_name": f"{adapter_prefix}_t{hot_k}",
                "lora_path": str(version_dirs[1]),
                "weight_version": "2",
                "pause_mode": "in_place",
                "pinned": False,
            },
        )
        cold_single_s = time.monotonic() - t0

    # Verify per-adapter version isolation: t0 is at "2", t1 is still at "1"!
    ver_t0 = _post_json(
        f"{engine_url}/generate",
        {
            "text": "Version check t0",
            "lora_path": f"{adapter_prefix}_t0",
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 4},
        },
    )["meta_info"]["weight_version"]
    ver_t1 = _post_json(
        f"{engine_url}/generate",
        {
            "text": "Version check t1",
            "lora_path": f"{adapter_prefix}_t1",
            "sampling_params": {"temperature": 0.0, "max_new_tokens": 4},
        },
    )["meta_info"]["weight_version"]

    # 4. Live SSE decode ITL on hot tenants during a concurrent burst of ALL N updates!
    traffic = lora_sync._LoraTraffic(engine_url, f"{adapter_prefix}_t0", concurrency=16)
    traffic.start()
    time.sleep(2.0)
    t_base0 = time.monotonic()
    time.sleep(3.0)
    baseline_itl = traffic.itl_stats(t_base0, time.monotonic())

    def _burst_one(t: int) -> tuple[int, float, dict]:
        s = time.monotonic()
        rep = _post_json(
            f"{engine_url}/update_lora_adapter",
            {
                "lora_name": f"{adapter_prefix}_t{t}",
                "lora_path": str(version_dirs[2]),
                "weight_version": "3",
                "pause_mode": "in_place",
                "pinned": False,
            },
        )
        return t, time.monotonic() - s, rep.get("timings") or {}

    t_burst0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_tenants) as pool:
        burst_rows = list(pool.map(_burst_one, range(n_tenants)))
    burst_wall_s = time.monotonic() - t_burst0
    burst_itl = traffic.itl_stats(t_burst0, time.monotonic() + 0.5)
    traffic.stop()

    hot_times = [lat for t, lat, _ in burst_rows if t < hot_k]
    cold_times = [lat for t, lat, _ in burst_rows if t >= hot_k]
    prepare_times = [tim["prepare_s"] for _, _, tim in burst_rows if "prepare_s" in tim]
    switch_times = [tim["switch_s"] for _, _, tim in burst_rows if "switch_s" in tim]

    # Clean up adapters.
    for t in range(n_tenants):
        _post_json(
            f"{engine_url}/unload_lora_adapter", {"lora_name": f"{adapter_prefix}_t{t}"}
        )

    return {
        "n_tenants": n_tenants,
        "hot_slots": hot_k,
        "define_all_non_resident_s": round(define_all_s, 4),
        "cold_mixed_batch_s": round(cold_mixed_batch_s, 4),
        "warm_mixed_batch_s": round(warm_mixed_batch_s, 4),
        "single_hot_update_s": round(hot_single_s, 4),
        "single_hot_timings": rep_hot.get("timings"),
        "single_cold_repoint_s": round(cold_single_s, 4)
        if cold_single_s is not None
        else None,
        "version_isolation": {"t0_expected_2": ver_t0, "t1_expected_1": ver_t1},
        "concurrent_burst": {
            "wall_s": round(burst_wall_s, 4),
            "hot_p50_s": round(statistics.median(hot_times), 4),
            "hot_max_s": round(max(hot_times), 4),
            "cold_p50_s": round(statistics.median(cold_times), 4)
            if cold_times
            else None,
            "cold_max_s": round(max(cold_times), 4) if cold_times else None,
            "prepare_sum_s": round(sum(prepare_times), 4),
            "switch_max_ms": round(max(switch_times) * 1000, 2)
            if switch_times
            else None,
            "baseline_itl": baseline_itl,
            "burst_itl": burst_itl,
        },
        "traffic": {"completed": traffic.completed, "failed": traffic.failed},
    }


def _run_standalone_tinker_gateway_check(
    engine_url: str, version_dirs: list[Path]
) -> dict:
    """Exercises real Miles InPlaceAdapters + MilesBackend directly against SGLang (zero Stitch)."""
    import subprocess
    from types import SimpleNamespace

    if "/root/miles" not in sys.path:
        sys.path.insert(0, "/root/miles")
    try:
        import tinker  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "tinker==0.36.0"],
            check=True,
        )

    from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
    from miles.tinker.in_place_adapters import InPlaceAdapters
    from miles.tinker.runtime import MilesBackend

    async def _run() -> dict:
        with tempfile.TemporaryDirectory(dir="/tmp") as root_str:
            root = Path(root_str)
            client = SGLangApiClient(server_url=engine_url)

            class _LocalController:
                def __init__(self):
                    self.failed = []

                async def start_update_weights(self):
                    return SimpleNamespace(
                        rollout_engines=[client],
                        engine_cell_ids=["local-0"],
                        snapshot_cell_id_to_hashes={"local-0": "h0"},
                    )

                async def serving_engines(self):
                    return [client], ["local-0"], {"local-0": "h0"}

                async def end_update_weights(self, hashes, failed):
                    self.failed.append(list(failed))

                async def abort_update_weights(self):
                    pass

                async def resume_health_monitoring(self):
                    pass

            controller = _LocalController()
            adapters = InPlaceAdapters(controller, root_str)
            await adapters.start()

            def _commit_link(
                model_id: str, commit: str, version: int, src: Path
            ) -> str:
                sw = root / model_id / "sampler_weights"
                d = sw / f".latest.{commit}"
                d.mkdir(parents=True, exist_ok=True)
                for f in src.iterdir():
                    dst = d / f.name
                    if not dst.exists():
                        os.symlink(f, dst)
                (d / "version.json").write_text(json.dumps({"version": version}))
                tmp = sw / f".staging-{commit}"
                if tmp.is_symlink():
                    tmp.unlink()
                tmp.symlink_to(d.name)
                os.replace(tmp, sw / "latest")
                return str(sw / "latest")

            # 1. Concurrent updates for 4 tenants via InPlaceAdapters
            links = [
                _commit_link(f"gw_m{i}", "c1", 1, version_dirs[0]) for i in range(4)
            ]
            t0 = time.monotonic()
            res = await asyncio.gather(*(adapters.update(link) for link in links))
            assert all(r is None for r in res), f"unexpected update error: {res}"
            concurrent_4_s = time.monotonic() - t0

            # 2. Sample with MilesBackend (batched n=4 + per-token weight_version)
            backend = MilesBackend(
                trainer=None, router_url=engine_url, lora_layout=None, in_place=adapters
            )
            payload = {
                "prompt_tokens": [101, 102, 103, 104, 105, 106, 107, 108],
                "num_samples": 4,
                "prompt_logprobs": False,
                "topk_prompt_logprobs": 0,
                "sampling_params": {
                    "max_tokens": 16,
                    "temperature": 0.8,
                    "top_p": 1.0,
                    "top_k": -1,
                    "seed": None,
                    "stop": None,
                },
            }
            t_batched = time.monotonic()
            out_v1 = await backend.sample(
                payload, lora_name="gw_m0/sampler_weights/latest"
            )
            batched_s = time.monotonic() - t_batched
            assert len(out_v1["sequences"]) == 4
            assert all(s.get("weight_version") == "1" for s in out_v1["sequences"])
            assert all(s.get("weight_versions") for s in out_v1["sequences"])

            # 3. Update gw_m0 to v2 while gw_m1 stays at v1
            link0_v2 = _commit_link("gw_m0", "c2", 2, version_dirs[1])
            assert await adapters.update(link0_v2) is None
            out_m0 = await backend.sample(
                payload, lora_name="gw_m0/sampler_weights/latest"
            )
            out_m1 = await backend.sample(
                payload, lora_name="gw_m1/sampler_weights/latest"
            )
            assert all(s.get("weight_version") == "2" for s in out_m0["sequences"])
            assert all(s.get("weight_version") == "1" for s in out_m1["sequences"])

            # 4. Bad adapter fault isolation: rank=128 > max_lora_rank=32 must fail ONLY bad tenant, not mark cell failed!
            bad_dir = root / "gw_bad" / "sampler_weights" / ".latest.c1"
            bad_dir.mkdir(parents=True)
            (bad_dir / "adapter_config.json").write_text(
                json.dumps({"r": 128, "lora_alpha": 256, "target_modules": ["q_proj"]})
            )
            (bad_dir / "version.json").write_text(json.dumps({"version": 1}))
            bad_link = root / "gw_bad" / "sampler_weights" / "latest"
            bad_link.symlink_to(bad_dir.name)
            bad_err = await adapters.update(str(bad_link))
            assert bad_err is not None, "expected rank-128 adapter to be rejected"
            assert controller.failed == [[]], (
                f"bad adapter must not fail engine cell: {controller.failed}"
            )
            # Healthy tenant still samples cleanly after bad adapter rejection.
            out_healthy = await backend.sample(
                payload, lora_name="gw_m0/sampler_weights/latest"
            )
            assert len(out_healthy["sequences"]) == 4

            # 5. Unload all 4 tenants cleanly
            for link in links:
                assert await adapters.remove(link) is None

            return {
                "passed": True,
                "concurrent_4_tenant_update_s": round(concurrent_4_s, 4),
                "batched_n4_sample_s": round(batched_s, 4),
                "v1_weight_versions_present": True,
                "v2_vs_v1_isolated": True,
                "bad_adapter_isolated": True,
                "engine_cell_marked_failed": any(controller.failed),
            }

    return asyncio.run(_run())


def _bench(model: str, rank: int, shards: int) -> dict:
    spec = MODELS[model]
    revisions = harness.install_overlays()
    checkpoint = Path(harness.CHECKPOINTS, spec.checkpoint)
    lora_spec = lora_sync.LoraBenchModel(
        gpu=spec.gpu,
        gpus=spec.gpus,
        checkpoint=spec.checkpoint,
        engine_args=spec.engine_args,
        target_leaves=spec.target_leaves,
        env=spec.env,
        shared_outer=spec.shared_outer,
        pinned=False,
        strip_prefix=spec.strip_prefix,
        key_prefix=spec.key_prefix,
        config_targets=spec.config_targets,
        frozen=spec.frozen,
    )
    tensor_specs = lora_sync._discover_lora_specs(checkpoint, lora_spec)
    result: dict = {
        "model": model,
        "checkpoint": spec.checkpoint,
        "gpu": f"{spec.gpu}x{spec.gpus}",
        "rank": rank,
        "shards": shards,
        "revisions": revisions,
        "max_loras_per_batch": MAX_LORAS_PER_BATCH,
        "has_radix_cache": spec.has_radix_cache,
        "num_lora_modules": len(tensor_specs),
        "multi_turn_comparison": {},
        "scale_sweep": {},
        "tinker_gateway_check": None,
        "checks": {},
    }

    with tempfile.TemporaryDirectory(dir="/tmp") as tmp_s:
        tmp = Path(tmp_s)
        version_dirs = []
        for idx, v_seed in enumerate((101, 202, 303), start=1):
            vdir = tmp / f"adapter_v{idx}"
            meta = lora_sync._write_adapter_version(
                vdir,
                tensor_specs,
                rank=rank,
                shards=shards,
                seed=v_seed,
                shared_outer=spec.shared_outer,
                config_targets=spec.config_targets,
            )
            version_dirs.append(vdir)
            if idx == 1:
                result["adapter_meta"] = meta

        cfg = harness.Config(
            gpu=spec.gpu,
            rollout_checkpoint=spec.checkpoint,
            trainer_checkpoint=spec.checkpoint,
            megatron_model_type="bench",
            train_args="",
            engine_args=spec.engine_args,
            env=spec.env,
            engine_gpus=spec.gpus,
            served_lora=True,
        )
        engine_log = tmp / "engine.log"
        t_boot = time.monotonic()
        gpus = ",".join(map(str, range(spec.gpus)))
        engine = harness.Engine(
            str(checkpoint), cfg, gpus, harness.ENGINE_PORT, engine_log
        )
        try:
            engine.wait()
            engine.warm_up()
            result["engine_boot_s"] = round(time.monotonic() - t_boot, 3)
            base_v0 = engine.state()

            # Warm up Triton LoRA kernels once before A/B so neither snapshot nor in_place pays cold JIT bias.
            _post_json(
                f"{engine.url}/generate",
                {
                    "input_ids": [100] * 64,
                    "lora_path": "__jit_warmup__",
                    "lora_backfill_paths": {"__jit_warmup__": str(version_dirs[0])},
                    "sampling_params": {"temperature": 0.0, "max_new_tokens": 4},
                },
            )
            _post_json(
                f"{engine.url}/unload_lora_adapter", {"lora_name": "__jit_warmup__"}
            )
            _post_json(f"{engine.url}/flush_cache", {})

            # Experiment A: Fair multi-turn RL comparison (3 turns/step × 3 policy steps = 9 turns)
            result["multi_turn_comparison"]["snapshot"] = _run_multi_turn_experiment(
                engine.url,
                "snapshot",
                n_tenants=4,
                convs_per_tenant=4,
                version_dirs=version_dirs,
                adapter_prefix="snap",
            )
            _post_json(f"{engine.url}/flush_cache", {})
            result["multi_turn_comparison"]["in_place"] = _run_multi_turn_experiment(
                engine.url,
                "in_place",
                n_tenants=4,
                convs_per_tenant=4,
                version_dirs=version_dirs,
                adapter_prefix="ip",
            )

            # Experiment B: Scale sweep across tenant_counts (e.g. N=4, 16, 32)
            for n in spec.tenant_counts:
                result["scale_sweep"][f"N={n}"] = _run_scale_sweep(
                    engine.url,
                    n_tenants=n,
                    version_dirs=version_dirs,
                    adapter_prefix=f"sw{n}",
                )

            # Experiment C: Byte-exact multi-adapter slot parity + base weights unchanged
            for idx, name in enumerate(("verify_a", "verify_b")):
                _post_json(
                    f"{engine.url}/update_lora_adapter",
                    {
                        "lora_name": name,
                        "lora_path": str(version_dirs[idx]),
                        "weight_version": str(idx + 1),
                        "pause_mode": "in_place",
                        "pinned": False,
                    },
                )
                # Load into GPU slot via 1 minimal generate, then update in place to v3!
                _post_json(
                    f"{engine.url}/generate",
                    {
                        "text": f"Load {name}",
                        "lora_path": name,
                        "sampling_params": {"temperature": 0.0, "max_new_tokens": 4},
                    },
                )
                _post_json(
                    f"{engine.url}/update_lora_adapter",
                    {
                        "lora_name": name,
                        "lora_path": str(version_dirs[2]),
                        "weight_version": "9",
                        "pause_mode": "in_place",
                        "pinned": False,
                    },
                )
                result["checks"][f"slot_{name}"] = engine.check_lora_slot(
                    name, str(version_dirs[2]), tag=name
                )
            for name in ("verify_a", "verify_b"):
                _post_json(f"{engine.url}/unload_lora_adapter", {"lora_name": name})

            # Experiment D: Standalone Miles Tinker gateway check (zero Stitch)
            if spec.run_tinker_gateway:
                result["tinker_gateway_check"] = _run_standalone_tinker_gateway_check(
                    engine.url, version_dirs
                )

            result["checks"]["base_unchanged"] = harness.compare(
                engine.state(), base_v0
            )
        except Exception as err:
            result["error"] = repr(err)
            result["engine_log_tail"] = (
                engine_log.read_text(errors="replace")[-4000:]
                if engine_log.exists()
                else ""
            )
        finally:
            engine.stop()

    return result
