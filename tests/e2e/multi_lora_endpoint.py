"""Stitch Multi-LoRA E2E: concurrent tenants, per-tenant fault isolation, deletes, late-join, and byte-exact parity.

Deploys a real multi-engine Stitch RunConfig(adapters=...) on Modal Volume v2 without setting any
mode flag in Stitch (the trainer/driver declares mode='in_place' on /start and /adapters) and verifies:
  1. Multi-tenant in_place updates with independent per-token weight_version tracking
  2. Shared-system-prompt routing probe across multiple Stitch engines
  3. Per-tenant fault isolation (rank-exceeding adapter returns HTTP 422 without killing any engine)
  4. Adapter delete / unload across all engines
  5. Mid-run late-joining engine catching up via full Volume scan
  6. Byte-exact multi-rank LoRA slot parity across every engine (including the late joiner)

Usage:
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/e2e/multi_lora_endpoint.py --config qwen3.6-35b-a3b-bf16
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/e2e/multi_lora_endpoint.py --config glm5.3-flash-cut-bf16
    MODAL_ENVIRONMENT=nan-dev uv run modal run tests/e2e/multi_lora_endpoint.py --config dsv4.1-cut-bf16
"""

import concurrent.futures
import io
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parents[1].parent))
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parents[1] / "bench"))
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

from stitch.run import PoolConfig, RunConfig, create_run  # noqa: E402
from stitch.sglang import SGLangConfig  # noqa: E402

ADAPTERS_VOL_NAME = "stitch-adapters-v2"
ADAPTERS_MOUNT = "/adapters"
MAX_LORAS = 8


@dataclass(frozen=True)
class MultiLoraE2EConfig:
    gpu: str
    engine_gpus: int
    checkpoint: str
    engine_args: str
    target_leaves: tuple[str, ...]
    engines: int = 2
    rank: int = 16
    shards: int = 4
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


E2E_CONFIGS: dict[str, MultiLoraE2EConfig] = {
    "qwen3.6-35b-a3b-bf16": MultiLoraE2EConfig(
        gpu="B200",
        engine_gpus=1,
        checkpoint="qwen3-6-35b-a3b-release-bf16",
        engine_args="--tp-size 1 "
        + _QWEN3_5_SERVE
        + "--moe-runner-backend triton --enable-prefill-weight-versions "
        + _lora_engine(MAX_LORAS),
        target_leaves=lora_sync._QWEN3_5_LEAVES,
        strip_prefix="model.language_model.",
    ),
    "glm5.3-flash-cut-bf16": MultiLoraE2EConfig(
        gpu="B200",
        engine_gpus=4,
        checkpoint="glm5-3-flash-cut5-bf16",
        engine_args="--tp-size 4 --ep-size 4 --moe-a2a-backend none "
        "--moe-runner-backend triton --dsa-prefill-backend tilelang "
        "--dsa-decode-backend tilelang --kv-cache-dtype bfloat16 "
        "--chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.7 "
        + _lora_engine(MAX_LORAS, targets=_GLM53_FLASH_LORA_TARGETS),
        target_leaves=lora_sync._GLM53_FLASH_LEAVES,
        strip_prefix="model.language_model.",
        frozen=(
            "vision",
            "visual",
            "audio",
            "aligner.",
            "mtp.",
            "layers.5.",
            "kv_b_proj",
            "image_",
        ),
    ),
    "dsv4.1-cut-bf16": MultiLoraE2EConfig(
        gpu="B200",
        engine_gpus=4,
        checkpoint="deepseek-v4-1-flash-cut7-bf16",
        engine_args="--tp-size 4 --ep-size 4 --moe-a2a-backend none "
        "--attention-backend dsv4 --moe-runner-backend triton "
        "--enable-prefill-weight-versions --mem-fraction-static 0.7 "
        + _DSV41_FULL_PREFILL
        + _lora_engine(MAX_LORAS, targets=_DSV41_LORA_TARGETS),
        target_leaves=lora_sync._DSV41_LEAVES,
        env=DSV41_ENV | {"SGLANG_DSV4_FP4_EXPERTS": "0"},
        key_prefix="",
        config_targets=lora_sync._DSV41_CONFIG_TARGETS,
    ),
}

adapters_vol = modal.Volume.from_name(
    ADAPTERS_VOL_NAME, create_if_missing=True, version=2
)

app = modal.App(
    "stitch-multi-lora-e2e",
    image=harness.image.add_local_python_source("harness", "lora_sync", "stitch"),
)


@app.function(
    cpu=8,
    memory=32768,
    region="us-east",
    timeout=3600,
    volumes={
        harness.CHECKPOINTS: harness.checkpoints,
        harness.DATA: harness.data,
        ADAPTERS_MOUNT: adapters_vol,
    },
    secrets=[modal.Secret.from_name("stitch-proxy-auth")],
)
def drive_e2e(config_name: str, run_id: str, stitch_run: dict) -> dict:
    return _drive(config_name, run_id, stitch_run)


def _auth_headers(extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("MODAL_PROXY_TOKEN_ID") or os.environ.get("MODAL_KEY")
    secret = os.environ.get("MODAL_PROXY_TOKEN_SECRET") or os.environ.get(
        "MODAL_SECRET"
    )
    if key and secret:
        headers["Authorization"] = f"Bearer {key}.{secret}"
        headers["Modal-Key"] = key
        headers["Modal-Secret"] = secret
    elif token := os.environ.get("MILES_ROLLOUT_EXTERNAL_API_KEY"):
        headers["Authorization"] = f"Bearer {token}"
    if extra:
        headers.update(extra)
    return headers


def _http_json(
    url: str,
    body: dict | None = None,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 300.0,
) -> tuple[int, dict]:
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        headers=_auth_headers(headers),
        method="GET" if body is None else "POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as rep:
            return rep.status, json.loads(rep.read())
    except urllib.error.HTTPError as err:
        raw = err.read().decode(errors="replace")
        try:
            parsed = json.loads(raw)
        except Exception:
            parsed = {"raw": raw}
        return err.code, parsed


def _write_tenant_link(
    adapters_root: Path,
    model_id: str,
    commit_tag: str,
    version: int,
    src_dir: Path,
) -> Path:
    sw = adapters_root / model_id / "sampler_weights"
    target_dir = sw / f".latest.{commit_tag}"
    if target_dir.exists():
        shutil.rmtree(target_dir)
    shutil.copytree(src_dir, target_dir)
    (target_dir / "version.json").write_text(json.dumps({"version": version}))
    tmp = sw / f".staging-{commit_tag}"
    if tmp.is_symlink():
        tmp.unlink()
    tmp.symlink_to(target_dir.name)
    link = sw / "latest"
    os.replace(tmp, link)
    return link


def _drive(config_name: str, run_id: str, stitch_run: dict) -> dict:
    from stitch.trainer import commit_adapters

    spec = E2E_CONFIGS[config_name]
    control_url = stitch_run["control_url"].rstrip("/")
    info_code, info_body = _http_json(f"{control_url}/info")
    assert info_code == 200 and info_body.get("inference_url"), (
        f"GET /info failed: {info_code} {info_body}"
    )
    generate_url = info_body["inference_url"].rstrip("/")
    app_name = stitch_run["app_name"]
    adapters_root = Path(ADAPTERS_MOUNT) / run_id
    adapters_root.mkdir(parents=True, exist_ok=True)
    os.environ["STITCH_ADAPTERS_VOLUME"] = ADAPTERS_VOL_NAME
    os.environ["LOCAL_RANK"] = "0"

    checkpoint = Path(harness.CHECKPOINTS, spec.checkpoint)
    lora_spec = lora_sync.LoraBenchModel(
        gpu=spec.gpu,
        gpus=spec.engine_gpus,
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
    tmp_versions = Path(f"/tmp/versions-{run_id}")
    version_dirs = []
    for idx, v_seed in enumerate((11, 22, 33), start=1):
        vdir = tmp_versions / f"v{idx}"
        lora_sync._write_adapter_version(
            vdir,
            tensor_specs,
            rank=spec.rank,
            shards=spec.shards,
            seed=v_seed,
            shared_outer=spec.shared_outer,
            config_targets=spec.config_targets,
        )
        version_dirs.append(vdir)

    result: dict = {"config": config_name, "run_id": run_id}
    # 1. Trainer starts Control at base weights (-1) and declares mode="in_place".
    code, started = _http_json(
        f"{control_url}/start",
        {"version": -1, "publication": {"kind": "adapters", "mode": "in_place"}},
    )
    assert code == 200, f"/start failed: {code} {started}"
    start_id = started["start_id"]
    result["start_id"] = start_id

    # Wait until initial engines open at version -1.
    deadline = time.monotonic() + 1800
    while True:
        code, st = _http_json(
            f"{control_url}/status?start=-1&start_id={start_id}&head=-1"
        )
        assert code == 200, f"/status failed: {code} {st}"
        if st["serving"].get("-1", 0) >= spec.engines:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"engines never opened: {st}")
        time.sleep(3)

    pool = modal.Server.from_name(app_name, "EnginePool")
    initial_containers = sorted(
        c.container_id for c in pool._experimental_list_containers()
    )
    result["initial_serving"] = st["serving"]

    # 2. Publish 4 tenants at v1 and commit on Volume v2.
    t0 = time.monotonic()
    links = [
        _write_tenant_link(adapters_root, f"t{i}", "c1", 1, version_dirs[0])
        for i in range(4)
    ]
    commit_adapters(None, str(links[-1]), [])
    pub_v1 = []
    for link in links:
        c, rep = _http_json(
            f"{control_url}/adapters",
            {
                "path": str(link),
                "mode": "in_place",
                "withdrawn": False,
                "start": -1,
                "start_id": start_id,
            },
        )
        assert c == 200, f"/adapters v1 failed: {c} {rep}"
        pub_v1.append(rep)
    result["publish_4_tenants_v1_s"] = round(time.monotonic() - t0, 3)

    # Sample all 4 tenants and verify weight_version == "1".
    def _sample(
        lora_name: str, input_ids: list[int], routing_key: str | None = None
    ) -> dict:
        hdrs = {"X-SMG-Routing-Key": routing_key} if routing_key else None
        c, rep = _http_json(
            f"{generate_url}/generate",
            {
                "input_ids": input_ids,
                "lora_path": lora_name,
                "sampling_params": {"temperature": 0.0, "max_new_tokens": 16},
            },
            headers=hdrs,
        )
        assert c == 200, f"/generate {lora_name} failed: {c} {rep}"
        return rep

    for i in range(4):
        rep = _sample(f"t{i}/sampler_weights/latest", [100 + i] * 64)
        assert rep["meta_info"]["weight_version"] == "1", rep["meta_info"]

    # 3. Update ONLY t0 and t1 to v2; verify t0/t1 report "2" while t2/t3 remain "1".
    link0_v2 = _write_tenant_link(adapters_root, "t0", "c2", 2, version_dirs[1])
    link1_v2 = _write_tenant_link(adapters_root, "t1", "c2", 2, version_dirs[1])
    commit_adapters(None, str(link1_v2), [])
    for link in (link0_v2, link1_v2):
        c, rep = _http_json(
            f"{control_url}/adapters",
            {
                "path": str(link),
                "mode": "in_place",
                "withdrawn": False,
                "start": -1,
                "start_id": start_id,
            },
        )
        assert c == 200, f"/adapters v2 failed: {c} {rep}"

    v_check = {
        f"t{i}": _sample(f"t{i}/sampler_weights/latest", [200 + i] * 64)["meta_info"][
            "weight_version"
        ]
        for i in range(4)
    }
    assert v_check == {"t0": "2", "t1": "2", "t2": "1", "t3": "1"}, v_check
    result["version_isolation_v2"] = v_check

    # 4. Shared-system-prompt routing & cross-step KV hit probe across multiple engines.
    shared_sys = [500 + (k % 300) for k in range(512)]
    kv_probe = {}
    for step_idx, vdir in enumerate((version_dirs[1], version_dirs[2]), start=2):
        if step_idx == 3:
            link0_v3 = _write_tenant_link(adapters_root, "t0", "c3", 3, vdir)
            commit_adapters(None, str(link0_v3), [])
            c, rep = _http_json(
                f"{control_url}/adapters",
                {
                    "path": str(link0_v3),
                    "mode": "in_place",
                    "withdrawn": False,
                    "start": -1,
                    "start_id": start_id,
                },
            )
            assert c == 200, rep
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool_exec:
            futs_t0 = [
                pool_exec.submit(
                    _sample,
                    "t0/sampler_weights/latest",
                    shared_sys + [900 + k for k in range(64)],
                    "t0/sampler_weights/latest",
                )
                for _ in range(4)
            ]
            futs_t1 = [
                pool_exec.submit(
                    _sample,
                    "t1/sampler_weights/latest",
                    shared_sys + [900 + k for k in range(64)],
                    "t1/sampler_weights/latest",
                )
                for _ in range(4)
            ]
            reps_t0 = [f.result() for f in futs_t0]
            reps_t1 = [f.result() for f in futs_t1]
        kv_probe[f"step_{step_idx}"] = {
            "t0_cached_tokens": [
                r["meta_info"].get("cached_tokens", 0) for r in reps_t0
            ],
            "t0_versions": [r["meta_info"].get("weight_version") for r in reps_t0],
            "t1_cached_tokens": [
                r["meta_info"].get("cached_tokens", 0) for r in reps_t1
            ],
            "t1_versions": [r["meta_info"].get("weight_version") for r in reps_t1],
        }
    result["shared_prompt_kv_probe"] = kv_probe

    # 5. Per-tenant fault isolation: publish rank-128 bad adapter (> --max-lora-rank 32).
    bad_sw = adapters_root / "bad_tenant" / "sampler_weights"
    bad_dir = bad_sw / ".latest.c1"
    bad_dir.mkdir(parents=True)
    (bad_dir / "adapter_config.json").write_text(
        json.dumps({"r": 128, "lora_alpha": 256, "target_modules": ["q_proj"]})
    )
    (bad_dir / "version.json").write_text(json.dumps({"version": 1}))
    bad_link = bad_sw / "latest"
    bad_link.symlink_to(bad_dir.name)
    commit_adapters(None, str(bad_link), [])
    bad_code, bad_rep = _http_json(
        f"{control_url}/adapters",
        {
            "path": str(bad_link),
            "mode": "in_place",
            "withdrawn": False,
            "start": -1,
            "start_id": start_id,
        },
    )
    assert bad_code == 422, (
        f"expected HTTP 422 for bad adapter, got {bad_code} {bad_rep}"
    )
    # Clean up bad symlink so late-joiner full scan doesn't re-hit it.
    bad_link.unlink()
    commit_adapters(None, str(bad_link), [])

    # Verify engines are STILL healthy and t0/t1 still serve cleanly!
    _, st_after_bad = _http_json(f"{control_url}/status")
    assert st_after_bad["serving"].get("-1", 0) >= spec.engines, st_after_bad
    healthy_rep = _sample("t0/sampler_weights/latest", [300] * 64)
    assert healthy_rep["meta_info"]["weight_version"] == "3"
    result["fault_isolation"] = {
        "bad_adapter_http_code": bad_code,
        "serving_after_bad": st_after_bad["serving"],
        "healthy_t0_version": healthy_rep["meta_info"]["weight_version"],
    }

    # 6. Delete / withdraw t3 across all engines.
    links[3].unlink()
    commit_adapters(None, str(links[3]), [])
    del_code, del_rep = _http_json(
        f"{control_url}/adapters",
        {
            "path": str(links[3]),
            "mode": "in_place",
            "withdrawn": True,
            "start": -1,
            "start_id": start_id,
        },
    )
    assert del_code == 200, f"withdraw t3 failed: {del_code} {del_rep}"
    result["withdraw_t3"] = del_rep

    # 7. Scale up a late-joining engine (2 -> 3) and verify it catches up on live adapters!
    pool.autoscaler.update(min_containers=spec.engines + 1)
    deadline = time.monotonic() + 1800
    while True:
        _, st_join = _http_json(f"{control_url}/status")
        if st_join["serving"].get("-1", 0) >= spec.engines + 1:
            break
        if time.monotonic() > deadline:
            raise TimeoutError(f"late joiner never opened: {st_join}")
        time.sleep(3)
    result["serving_after_late_join"] = st_join["serving"]

    # Check Control modal.Dict persistence has adapters_mode == "in_place".
    store = modal.Dict.from_name("stitch-control-state")
    persisted = store.get(run_id)
    assert persisted is not None and persisted.get("adapters_mode") == "in_place", (
        persisted
    )
    result["control_dict_state"] = {
        "head": persisted.get("head"),
        "adapters_mode": persisted.get("adapters_mode"),
    }

    # 8. Sample t0 across the 3-engine fleet to ensure the late joiner loads t0@v3 cleanly,
    # then record the reference adapter directory on Volume for byte-exact slot check.
    t0_target = os.readlink(adapters_root / "t0" / "sampler_weights" / "latest")
    result["t0_v3_rel"] = str(Path(run_id) / "t0" / "sampler_weights" / t0_target)
    t0_samples = [
        _sample("t0/sampler_weights/latest", [700 + i] * 64)["meta_info"][
            "weight_version"
        ]
        for i in range(12)
    ]
    assert all(v == "3" for v in t0_samples), t0_samples
    result["t0_fleet_versions_after_join"] = t0_samples

    result["initial_containers"] = initial_containers
    result["engines_at_end"] = sorted(
        c.container_id for c in pool._experimental_list_containers()
    )
    return result


@app.local_entrypoint()
def main(config: str = "qwen3.6-35b-a3b-bf16", out: str = ""):
    if config not in E2E_CONFIGS:
        raise ValueError(f"unknown config {config!r}; choices: {sorted(E2E_CONFIGS)}")
    spec = E2E_CONFIGS[config]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"mlora-e2e-{config}-{stamp}"
    hook_rel = f"mlora-hooks/{run_id}"
    with harness.data.batch_upload(force=True) as batch:
        batch.put_file(
            Path(__file__).with_name("lora_slot_check.py"),
            f"{hook_rel}/lora_slot_check.py",
        )
        batch.put_file(
            io.BytesIO(harness.LORA_CHECK_SITE.encode()),
            f"{hook_rel}/sitecustomize.py",
        )
    env = dict(spec.env)
    env["PYTHONPATH"] = f"{harness.DATA}/{hook_rel}:/pkg/:/root/"

    run_config = RunConfig(
        run_id=run_id,
        image=harness.MILES_IMAGE,
        image_commands=harness.ENGINE_COMMANDS,
        volumes={
            harness.CHECKPOINTS: harness.checkpoints.name,
            harness.DATA: harness.data.name,
            ADAPTERS_MOUNT: ADAPTERS_VOL_NAME,
        },
        checkpoint=f"{harness.CHECKPOINTS}/{spec.checkpoint}",
        versions=f"{harness.DATA}/versions-{run_id}",
        adapters=f"{ADAPTERS_MOUNT}/{run_id}",
        engine=SGLangConfig(server_args=harness.server_args(spec.engine_args), env=env),
        pool=PoolConfig(
            gpu=f"{spec.gpu}:{spec.engine_gpus}",
            cpu=max(16, 8 * spec.engine_gpus),
            memory=max(131072, 65536 * spec.engine_gpus),
            min_containers=spec.engines,
            max_containers=spec.engines + 1,
            experimental_options=(
                {"exclude_reserved_capacity": True} if spec.engine_gpus == 8 else {}
            ),
        ),
    )
    run = create_run(run_config)
    stitch_run = {
        "control_url": run.url,
        "app_name": run_config.app_name,
    }
    try:
        result = drive_e2e.remote(config, run_id, stitch_run)
        # Verify byte-exact LoRA GPU slot parity on every running EnginePool container (including late joiner)!
        import endpoint as ep

        containers = result["engines_at_end"]
        result["engine_containers"] = containers
        assert len(containers) == spec.engines + 1, (
            f"expected {spec.engines + 1} EnginePool containers, found {containers}"
        )
        slot_script = (
            ep._IN_ENGINE
            + """
post("/generate", {"text": "The river", "lora_path": sys.argv[4], "sampling_params": {"max_new_tokens": 1}})
for stale in glob.glob("/tmp/lora_slot_check_rank*.json"):
    os.unlink(stale)
post("/load_lora_adapter", {"lora_name": "__check__" + sys.argv[4], "lora_path": sys.argv[3]})
files = sorted(glob.glob("/tmp/lora_slot_check_rank*.json"), key=lambda f: int(re.search(r"rank(\\d+)", f)[1]))
upload(json.dumps([json.load(open(f)) for f in files]).encode())
"""
        )
        slot_checks = {}
        expected_dir = f"/stitch-adapters/{result['t0_v3_rel']}"
        check_out = Path(harness.DATA) / "mlora-checks" / run_id
        for cid in containers:
            ranks = ep._in_engine(
                cid, check_out, slot_script, expected_dir, "t0/sampler_weights/latest"
            )
            slot_checks[cid] = ranks
            assert len(ranks) == spec.engine_gpus, (
                f"{cid}: expected {spec.engine_gpus} ranks, got {len(ranks)}"
            )
            for idx, r in enumerate(ranks):
                assert (
                    r["written"] > 0
                    and r["mismatch"] == 0
                    and r["unwritten_nonzero"] == 0
                    and r["written_outside_regions"] == 0
                ), f"{cid} rank {idx} mismatch: {r}"
        result["lora_slots"] = slot_checks
    finally:
        run.stop()

    text = json.dumps(result, indent=2)
    print(text)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(text + "\n")
    print("multi_lora_endpoint e2e PASSED")
