"""Tier 4 Stitch Endpoint E2E: Miles trains against a Stitch run while an engine joins.

Verifies byte-exact `kernel_state_checksum` parity on every engine (including the late joiner and
resumed runs) against a fresh reference engine loaded from the trainer's final save.

    modal run tests/e2e/endpoint.py --config glm5.3-flash-cut-nvfp4 --out report.json
"""

import ast
import io
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).parents[1].parent))
import harness  # noqa: E402
from configs import CONFIGS  # noqa: E402

NUM_ROLLOUT = 5
DAPO_ROLLOUT = (
    "--rm-type deepscaler "
    "--rollout-batch-size 16 --n-samples-per-prompt 8 --rollout-max-response-len 8192 "
    "--rollout-temperature 1 --global-batch-size 128 --balance-data "
)


@dataclass(frozen=True)
class Setup:
    """Pool sizing, late-join version, optional resume step, and rollout/loss recipe."""

    engines: int
    join_at: int
    rollout: str = harness.SEEDED_ROLLOUT
    loss: str = harness.POLICY_LOSS
    resume_at: int | None = None
    save_interval: int | None = None


SETUPS: dict[str, Setup] = {
    "glm5.3-cut-nvfp4": Setup(engines=2, join_at=4, resume_at=2),
    "glm5.3-flash-cut-nvfp4": Setup(engines=2, join_at=4, resume_at=2),
    "glm5.3-flash-cut-nvfp4-pp2": Setup(engines=2, join_at=4, resume_at=2),
    "glm5.3-flash-cut-nvfp4-bf16-sr": Setup(engines=2, join_at=4, resume_at=2),
    # No resume: streamed Adam state and two runs' saves outgrow the trainer's local disk.
    "dsv4.1-cut-nvfp4": Setup(engines=2, join_at=4),
    "kimi-k3-cut-nvfp4": Setup(engines=2, join_at=4),
    "muse-spark-cut-bf16": Setup(engines=2, join_at=4, resume_at=2),
    "glm5.3-flash-cut-nvfp4-merged-lora": Setup(engines=2, join_at=4),
    "dsv4.1-cut-nvfp4-merged-lora": Setup(engines=2, join_at=4),
    "kimi-k3-cut-nvfp4-merged-lora": Setup(engines=2, join_at=4),
    "muse-spark-cut-bf16-merged-lora": Setup(engines=2, join_at=4),
    **{
        name: Setup(engines=2, join_at=3)
        for name in (
            "qwen3.6-35b-a3b-bf16-node-lora",
            "qwen3.6-35b-a3b-nvfp4-node-lora",
            "qwen3.8-27b-bf16-node-lora",
        )
    },
    "qwen3.6-35b-a3b-bf16-node-lora-dp8": Setup(engines=1, join_at=3),
    "glm5.3-flash-cut-bf16-lora": Setup(engines=2, join_at=4),
    "glm5.3-flash-cut-bf16-lora-pp2": Setup(engines=2, join_at=4),
    "dsv4.1-cut-bf16-lora": Setup(engines=2, join_at=4),
    "dsv4.1-cut-bf16-lora-dp4": Setup(engines=2, join_at=4),
    "kimi-k3-cut-nvfp4-lora": Setup(engines=2, join_at=4),
    "qwen4-35b-a3b-bf16": Setup(engines=2, join_at=4),
    "qwen4-35b-a3b-bf16-lora": Setup(engines=2, join_at=4),
    # Resumes from a LoRA adapter checkpoint (no --override-opt-param-scheduler needed).
    "lora-resume": Setup(engines=2, join_at=4, resume_at=2),
    **{
        name: Setup(engines=2, join_at=3, rollout=DAPO_ROLLOUT)
        for name in (
            "qwen3.6-35b-a3b-bf16-node",
            "qwen3.6-35b-a3b-nvfp4-node",
            "qwen3.6-35b-a3b-nvfp4-node-dflash2",
            "qwen3.8-27b-bf16-node",
        )
    },
}

app = modal.App(
    "stitch-endpoint-e2e",
    image=harness.image.add_local_python_source("harness", "stitch"),
)
TRAINER = dict(
    **harness.NODE,
    secrets=[
        modal.Secret.from_name("stitch-proxy-auth"),
        modal.Secret.from_name("wandb-secret"),
    ],
)


# Keep B200 trainers in the US for fast Volume v2 batch_upload without starving on a single AZ.
@app.function(gpu="B200:8", region="us", **TRAINER)
@modal.clustered(size=1)
def train_b200(
    name: str, setup: str, run_dir: str, stitch_run: dict, options: dict
) -> dict:
    return _train_against_run(name, SETUPS[setup], Path(run_dir), stitch_run, **options)


@app.function(gpu="B300:8", **TRAINER)
@modal.clustered(size=1)
def train_b300(
    name: str, setup: str, run_dir: str, stitch_run: dict, options: dict
) -> dict:
    return _train_against_run(name, SETUPS[setup], Path(run_dir), stitch_run, **options)


def _train_against_run(
    name: str,
    setup: Setup,
    run_dir: Path,
    stitch_run: dict,
    check_state: bool,
    num_rollout: int,
    codec: str,
    fast_upload: bool = False,
) -> dict:
    config = CONFIGS[name]
    if codec:
        config = harness.Config(
            **{**config.__dict__, "env": {**config.env, "GPU_DELTA_CODEC": codec}}
        )
    logs = run_dir / "logs"
    if logs.exists():
        raise RuntimeError(
            f"{run_dir} already has a trainer: Modal retried after losing the first worker"
        )
    logs.mkdir(parents=True)
    result = {
        "config": name,
        "codec": codec or "default",
        "fast_upload": fast_upload,
        "revisions": harness.install_overlays(),
        "run_dir": str(run_dir),
        "host": harness._host(),
        "trainer_place": {
            key: os.environ.get(key) for key in ("MODAL_REGION", "MODAL_CLOUD_PROVIDER")
        },
    }
    _trainer_env(stitch_run)
    pool = modal.Server.from_name(stitch_run["app_name"], "EnginePool")
    post_write = (
        "stitch.trainer.upload_versions"
        if fast_upload
        else "stitch.trainer.commit_versions"
    )
    eval_args = ""
    if eval_url := stitch_run.get("eval_control_url"):
        eval_jsonl = run_dir / "eval_prompts.jsonl"
        src_prompts = Path(harness.DATA, "datasets/dapo-math-17k/dapo-math-17k.jsonl")
        with src_prompts.open() as src, eval_jsonl.open("w") as dst:
            for _, line in zip(range(8), src, strict=False):
                dst.write(line)
        eval_args = (
            f"--eval-external-url {eval_url} "
            f"--eval-interval 2 "
            f"--eval-prompt-data dapo_eval {eval_jsonl} "
            "--n-samples-per-eval-prompt 1 --eval-max-response-len 256 "
        )
    disk_override = "--update-weight-disk-dir /tmp/versions " if fast_upload else ""
    base_args = (
        f"{harness.recipe_args(config, run_dir, setup.rollout, setup.loss)}"
        f"{disk_override}{eval_args}--num-rollout {num_rollout} "
        f"--rollout-external-url {stitch_run['control_url']} "
        f"--custom-update-weight-post-write-path {post_write} "
        "--no-save-optim "
    )
    saves = harness.SAVE if setup.save_interval is None else str(run_dir / "save")
    phases = ["train"] if setup.resume_at is None else ["train", "resume"]
    try:
        for phase in phases:
            save = f"{saves}/{phase}"
            args = f"{base_args}--save {save}/torch_dist --save-hf {save}/hf/step_{{rollout_id}} "
            if phase == "resume":
                result["engines"] = _engines(pool)
                if config.served_lora:
                    args += (
                        f"--lora-adapter-path {saves}/train/torch_dist/iter_{setup.resume_at:07d}/adapter "
                        "--no-load-optim "
                    )
                else:
                    args += (
                        f"--load {saves}/train/torch_dist --ckpt-step {setup.resume_at} "
                        "--no-load-optim --no-load-rng "
                    )
            last = phase == phases[-1]
            if last and check_state:
                result["joined"] = _join_once_published(setup, pool, stitch_run)
            interval = (
                (setup.save_interval or num_rollout) if last else setup.resume_at + 1
            )
            harness.train(
                config,
                logs / f"{phase}.log",
                f"{args}--save-interval {interval} ",
                fully_async=True,
                cpus=harness.CPUS,
            )
        if check_state:
            checkpoint = Path(harness.CHECKPOINTS, config.rollout_checkpoint)
            result["reference"] = _reference_state(
                config,
                str(checkpoint)
                if config.served_lora
                else str(
                    harness.in_checkpoint_dtypes(
                        Path(f"{saves}/{phases[-1]}/hf/step_{num_rollout - 1}"),
                        checkpoint,
                    )
                ),
                logs,
            )
            result["serving_after_s"] = _wait_serving(
                stitch_run, setup.engines + 1, num_rollout
            )
        result["engines_at_end"] = _engines(pool)
    except Exception as error:
        result["error"] = repr(error)
    finally:
        for phase in phases:
            result[f"{phase}_served"] = _served(logs / f"{phase}.log")
            result[f"{phase}_syncs"] = harness.syncs(logs / f"{phase}.log")
            if stitch_run.get("eval_control_url"):
                result[f"{phase}_evals"] = _evals(logs / f"{phase}.log")
        (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        harness.data.commit()
    return result


def _trainer_env(stitch_run: dict) -> None:
    os.environ["MILES_ROLLOUT_EXTERNAL_API_KEY"] = (
        f"{os.environ['MODAL_PROXY_TOKEN_ID']}.{os.environ['MODAL_PROXY_TOKEN_SECRET']}"
    )
    os.environ["STITCH_VERSIONS_VOLUME"] = stitch_run["versions_volume"]
    if stitch_run.get("versions_prefix"):
        os.environ["STITCH_VERSIONS_PREFIX"] = stitch_run["versions_prefix"]


def _join_once_published(setup: Setup, pool: modal.Server, stitch_run: dict) -> dict:
    """Scales the pool by +1 engine once `setup.join_at` is published."""
    joined: dict = {}

    def join():
        below = False
        while True:
            head = _status(stitch_run)["head"]
            below |= head is None or head < setup.join_at
            if below and head is not None and head >= setup.join_at:
                break
            time.sleep(10)
        count = setup.engines + 1
        pool.autoscaler.update(min_containers=count, max_containers=count)
        joined["at"] = head

    threading.Thread(target=join, daemon=True).start()
    return joined


def _wait_serving(stitch_run: dict, engines: int, version: int) -> float:
    started = time.monotonic()
    while _status(stitch_run)["serving"].get(str(version), 0) < engines:
        if time.monotonic() - started > 3600:
            raise TimeoutError(
                f"{engines} engines did not serve version {version} in 3600 s"
            )
        time.sleep(10)
    return time.monotonic() - started


def _status(stitch_run: dict) -> dict:
    request = urllib.request.Request(
        f"{stitch_run['control_url']}/status",
        headers={
            "Authorization": f"Bearer {os.environ['MILES_ROLLOUT_EXTERNAL_API_KEY']}"
        },
    )
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                return json.loads(reply.read())
        except urllib.error.URLError as error:
            if getattr(error, "code", 500) < 500 or attempt == 5:
                raise
        time.sleep(10)
    raise RuntimeError("unreachable")


def _reference_state(config, save: str, logs: Path) -> dict:
    gpus = ",".join(map(str, range(config.engine_gpus)))
    reference = harness.Engine(
        save, config, gpus, harness.ENGINE_PORT, logs / "reference.log"
    )
    try:
        reference.wait()
        return reference.state()
    finally:
        reference.stop()


def _engines(pool: modal.Server) -> list[str]:
    return sorted(c.container_id for c in pool._experimental_list_containers())


def _served(log: Path) -> dict[int, dict]:
    if not log.exists():
        return {}
    lines = re.finditer(
        r"the external rollout serves version (\d+): (\{.*\})",
        log.read_text(errors="replace"),
    )
    return {int(match[1]): ast.literal_eval(match[2]) for match in lines}


def _evals(log: Path) -> dict[str, object]:
    if not log.exists():
        return {"versions": [], "logged": []}
    text = log.read_text(errors="replace")
    versions = [
        int(m[1])
        for m in re.finditer(r"the external eval pool serves version (\d+)", text)
    ]
    logged = [int(m[1]) for m in re.finditer(r"eval (\d+): \{", text)]
    return {"versions": versions, "logged": logged}


_IN_ENGINE = """
import glob, io, json, os, re, sys, urllib.request
import modal
for pid in filter(str.isdigit, os.listdir("/proc")):
    try:
        argv = open(f"/proc/{pid}/cmdline", "rb").read().decode().split("\\0")
    except OSError:
        continue
    if "sglang.launch_server" in argv:
        break
else:
    argv = None
def flag(name):
    for index, word in enumerate(argv):
        if word == name:
            return argv[index + 1]
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
def post(path, body):
    request = urllib.request.Request(
        f"http://127.0.0.1:{flag('--port')}{path}",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + flag("--admin-api-key")},
    )
    return urllib.request.urlopen(request, timeout=1800).read()
def upload(reply):
    with modal.Volume.from_name(sys.argv[2]).batch_upload(force=True) as batch:
        batch.put_file(io.BytesIO(reply), sys.argv[1])
if argv is None:
    upload(json.dumps({"error": "no SGLang server runs in this container"}).encode())
    sys.exit()
"""

_STATE_SCRIPT = (
    _IN_ENGINE
    + """
upload(post("/weights_checker", {"action": "kernel_state_checksum"}))
"""
)

_LORA_SLOT_SCRIPT = (
    _IN_ENGINE
    + """
post("/generate", {"text": "The river", "lora_path": "miles_lora", "sampling_params": {"max_new_tokens": 1}})
for stale in glob.glob("/tmp/lora_slot_check_rank*.json"):
    os.unlink(stale)
post("/load_lora_adapter", {"lora_name": "__check__miles_lora", "lora_path": sys.argv[3]})
files = sorted(glob.glob("/tmp/lora_slot_check_rank*.json"), key=lambda f: int(re.search(r"rank(\\d+)", f)[1]))
upload(json.dumps([json.load(open(f)) for f in files]).encode())
"""
)


def _in_engine(container_id: str, out_dir: Path, script: str, *extra: str):
    path = str((out_dir / f"{container_id}.json").relative_to(harness.DATA))
    command = [
        sys.executable,
        "-m",
        "modal",
        "container",
        "exec",
        "--no-pty",
        container_id,
        "--",
        "python3",
        "-c",
        script,
        path,
        harness.data.name,
        *extra,
    ]
    subprocess.run(command, check=True)
    reply = json.loads(b"".join(harness.data.read_file(path)))
    if isinstance(reply, dict) and "error" in reply:
        raise RuntimeError(f"{container_id}: {reply['error']}")
    return reply


def _engine_state(container_id: str, run_dir: Path) -> dict:
    reply = _in_engine(container_id, run_dir / "states", _STATE_SCRIPT)
    return harness.tp_states(reply["ranks"])


def _engine_lora_slot(container_id: str, run_dir: Path, version_dir: str) -> list:
    return _in_engine(
        container_id, run_dir / "lora-slots", _LORA_SLOT_SCRIPT, version_dir
    )


@app.local_entrypoint()
def main(
    config: str = "glm5.3-flash-cut-nvfp4",
    check_state: bool = True,
    setup: str = "",
    num_rollout: int = NUM_ROLLOUT,
    codec: str = "",
    fast_upload: bool | None = None,
    online_eval: bool = False,
    out: str = "",
):
    from stitch.run import PoolConfig, RunConfig, create_run
    from stitch.sglang import SGLangConfig

    setup_name = setup or config
    e2e, run_setup = CONFIGS[config], SETUPS[setup_name]
    use_fast_upload = False if fast_upload is None else fast_upload
    stamp = f"{datetime.now().strftime('%m%d-%H%M%S')}-{secrets.token_hex(2)}"
    run_dir = Path(harness.DATA, "endpoint", config, stamp)
    versions_rel = f"endpoint/{config}/{stamp}/adapters"
    if use_fast_upload:
        versions_vol_name = "stitch-adapters-v2"
        modal.Volume.from_name(
            versions_vol_name, create_if_missing=True, version=2
        ).hydrate()
        versions_mount = "/adapters"
        versions = Path(versions_mount, versions_rel)
        volumes = {
            harness.CHECKPOINTS: harness.checkpoints.name,
            harness.DATA: harness.data.name,
            versions_mount: versions_vol_name,
        }
    else:
        versions_vol_name = harness.data.name
        versions_mount = harness.DATA
        versions = harness.update_dir(e2e, run_dir)
        volumes = {
            harness.CHECKPOINTS: harness.checkpoints.name,
            harness.DATA: harness.data.name,
        }
    env = dict(e2e.env)
    if e2e.served_lora and check_state:
        hook = run_dir / "lora-check"
        with harness.data.batch_upload(force=True) as batch:
            batch.put_file(
                Path(__file__).with_name("lora_slot_check.py"),
                str((hook / "lora_slot_check.py").relative_to(harness.DATA)),
            )
            batch.put_file(
                io.BytesIO(harness.LORA_CHECK_SITE.encode()),
                str((hook / "sitecustomize.py").relative_to(harness.DATA)),
            )
        # Prepend ahead of Modal's paths so sitecustomize installs the slot check in SGLang.
        env["PYTHONPATH"] = f"{hook}:/pkg/:/root/"
    run_config = RunConfig(
        run_id=f"endpoint-e2e-{stamp}",
        image=harness.MILES_IMAGE,
        image_commands=harness.ENGINE_COMMANDS,
        volumes=volumes,
        checkpoint=f"{harness.CHECKPOINTS}/{e2e.rollout_checkpoint}",
        versions=str(versions),
        engine=SGLangConfig(server_args=harness.server_args(e2e.engine_args), env=env),
        pool=PoolConfig(
            gpu=f"{e2e.gpu}:{e2e.engine_gpus}",
            cpu=max(16, 8 * e2e.engine_gpus),
            memory=max(131072, 65536 * e2e.engine_gpus),
            min_containers=run_setup.engines,
            max_containers=run_setup.engines + (1 if check_state else 0),
            # Modal accepts exclude_reserved_capacity only on whole-node 8-GPU clustered engines.
            experimental_options=(
                {"exclude_reserved_capacity": True} if e2e.engine_gpus == 8 else {}
            ),
        ),
    )
    run = create_run(run_config)
    eval_run = None
    if online_eval:
        eval_config = RunConfig(
            run_id=f"endpoint-eval-{stamp}",
            image=harness.MILES_IMAGE,
            image_commands=harness.ENGINE_COMMANDS,
            volumes=volumes,
            checkpoint=f"{harness.CHECKPOINTS}/{e2e.rollout_checkpoint}",
            versions=str(versions),
            engine=SGLangConfig(
                server_args=harness.server_args(e2e.engine_args), env=env
            ),
            pool=PoolConfig(
                gpu=f"{e2e.gpu}:{e2e.engine_gpus}",
                cpu=max(16, 8 * e2e.engine_gpus),
                memory=max(131072, 65536 * e2e.engine_gpus),
                min_containers=0,
                max_containers=1,
                scaledown_window=120,
                experimental_options=(
                    {"exclude_reserved_capacity": True} if e2e.engine_gpus == 8 else {}
                ),
            ),
        )
        eval_run = create_run(eval_config)
    stitch_run = {
        "control_url": run.url,
        "app_name": run_config.app_name,
        "versions_volume": run_config.versions_volume,
        "versions_prefix": versions_rel if use_fast_upload else "",
        **({"eval_control_url": eval_run.url} if eval_run is not None else {}),
    }
    train = {"B200": train_b200, "B300": train_b300}[e2e.gpu]
    try:
        options = dict(
            check_state=check_state,
            num_rollout=num_rollout,
            codec=codec,
            fast_upload=use_fast_upload,
        )
        result = train.remote(config, setup_name, str(run_dir), stitch_run, options)
        if "reference" in result:
            reference = result.pop("reference")
            result["checks"] = {
                container: harness.compare(_engine_state(container, run_dir), reference)
                for container in result["engines_at_end"]
            }
            if e2e.served_lora:
                versions_vol = modal.Volume.from_name(versions_vol_name)
                version_dir = max(
                    entry.path
                    for entry in versions_vol.listdir(
                        str(versions.relative_to(versions_mount))
                    )
                    if entry.path.endswith(f"_v{num_rollout}")
                )
                result["lora_slots"] = {
                    container: _engine_lora_slot(
                        container, run_dir, f"{versions_mount}/{version_dir}"
                    )
                    for container in result["engines_at_end"]
                }
    finally:
        run.stop()
        if eval_run is not None:
            eval_run.stop()

    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    shown = {"lora_slots": result.get("lora_slots"), **result}
    print(json.dumps(shown, indent=1)[:8000])
    failures = _failures(
        run_setup,
        result,
        check_state,
        num_rollout,
        e2e.engine_gpus,
        online_eval=online_eval,
    )
    if failures:
        raise SystemExit(f"endpoint e2e FAILED: {failures}")
    print("endpoint e2e passed")


def _failures(
    setup: Setup,
    result: dict,
    check_state: bool,
    num_rollout: int,
    engine_gpus: int = 1,
    *,
    online_eval: bool = False,
) -> list[str]:
    if result.get("error"):
        return [result["error"]]
    failures = []
    firsts = (
        {"train": 1}
        if setup.resume_at is None
        else {"train": 1, "resume": setup.resume_at + 2}
    )
    for phase, first in firsts.items():
        served = result[f"{phase}_served"]
        missing = [
            v
            for v in range(first, num_rollout + 1)
            if "perf/update_weights_external_s" not in served.get(v, {})
        ]
        if missing:
            failures.append(f"{phase}: versions {missing} not served through /versions")
    if online_eval:
        for phase in firsts:
            ev = result.get(f"{phase}_evals") or {}
            if not ev.get("versions") or not ev.get("logged"):
                failures.append(f"{phase}: online eval did not log metrics: {ev}")
    if setup.resume_at is not None and set(result["engines"]) & set(
        result["engines_at_end"]
    ):
        failures.append(
            f"an engine past the resume kept serving: {result['engines']} -> "
            f"{result['engines_at_end']}"
        )
    if not check_state:
        return failures
    if len(result["engines_at_end"]) != setup.engines + 1:
        failures.append(
            f"{len(result['engines_at_end'])} engines at the end, not {setup.engines + 1}: "
            f"joined {result.get('joined')}"
        )
    for container, check in result["checks"].items():
        if check["differ"] or check["only_one"] or not check["tensors"]:
            failures.append(
                f"engine {container} is not the trainer's save: {json.dumps(check)[:2000]}"
            )
    for container, ranks in result.get("lora_slots", {}).items():
        if len(ranks) != engine_gpus:
            failures.append(
                f"engine {container} reported {len(ranks)} LoRA rank checks, expected {engine_gpus}"
            )
        failures += [
            f"engine {container} rank {rank} serves another adapter: {counts}"
            for rank, counts in enumerate(ranks)
            if not counts["written"]
            or counts["mismatch"]
            or counts["unwritten_nonzero"]
            or counts["written_outside_regions"]
        ]
    return failures
