"""Standalone Tier 3 e2e harness: Miles + one external SGLang engine, zero Stitch.

Runs Miles against a local SGLang engine on one 8-GPU node (GPUs 0-3 train, GPUs 4-7 serve)
and verifies byte-exact weight parity against a fresh engine loaded from the trainer's save.

    modal run tests/e2e/harness.py --config glm5.3-flash-cut-nvfp4 --fully-async --resume-at 2
"""

import ast
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime
from glob import glob
from pathlib import Path

import modal
import modal.experimental
from configs import CONFIGS, Config

SGLANG_REPO = os.environ.get(
    "SGLANG_REPO", "https://github.com/modal-projects/sglang.git"
)
SGLANG_BRANCH = os.environ.get("SGLANG_BRANCH", "stitch")
MILES_REPO = os.environ.get("MILES_REPO", "https://github.com/modal-projects/miles.git")
MILES_BRANCH = os.environ.get("MILES_BRANCH", "stitch")
SGLANG_SOURCE = os.environ.get("SGLANG_SOURCE")
MILES_SOURCE = os.environ.get("MILES_SOURCE")

MILES_IMAGE = os.environ.get("MILES_IMAGE", "radixark/miles:dev-202612170955")
MILES, MILES_OVERLAY = "/root/miles", "/root/miles-overlay"
MILES_DIRS = ("miles", "miles_plugins", "packages", "scripts", "tools")
GPU_DELTA_PROTOCOL_PATH = "miles_gpu_delta.trainer.protocol.UpdateWeightFromGpuDelta"
MEGATRON_PATH = "/root/Megatron-LM"
SGLANG, SGLANG_OVERLAY = "/sgl-workspace/sglang/python/sglang", "/root/sglang-overlay"
SGLANG_BUILD_PRODUCTS = (
    "_version.py",
    "srt/rust_extensions/*.so",
    "srt/mem_cache/rust_tree_core/*.so",
)
SGLANG_CACHE = "/root/.cache/sglang"
REWARD_DIR = "/root/stitch-e2e"
LORA_CHECK_DIR = "/root/lora-check"
LORA_CHECK_SITE = "import lora_slot_check\nlora_slot_check.install()\n"
CHECKPOINTS, DATA = "/checkpoints", "/data"
SAVE = "/tmp/save"
ENGINE_GPU_START = 4
CPUS = 64
ENGINE_PORT = 30000
RAY_PORT = 6379
NUM_ROLLOUT = 5
TRAIN_TIMEOUT = 3 * 3600
LORA_ADAPTER = "miles_lora"
LORA_SLOTS = frozenset(
    (
        "A_buffer",
        "B_buffer",
        "A_buffer_qkv",
        "B_buffer_qkv",
        "lora_a",
        "lora_b",
        "embedding_A_buffer",
        "embedding_B_buffer",
        "new_embeddings_buffer",
        "lm_head_A_buffer",
        "lm_head_B_buffer",
    )
)

PIP_EXTRAS = (
    "python3 -m pip install --no-deps nvidia-libnvcomp-cu13==6.0.0.12 "
    "&& python3 -m pip install backports.zstd"
)


def _revision(source: str) -> str:
    git = ["git", "-C", source]
    head = subprocess.run(
        [*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    changes = subprocess.run(
        [*git, "diff", "HEAD"], capture_output=True, text=True, check=True
    ).stdout
    changes += subprocess.run(
        [*git, "ls-files", "--others", "--exclude-standard"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if not changes:
        return head
    return f"{head}+dirty-{hashlib.sha256(changes.encode()).hexdigest()[:12]}"


def _branch_head(repo: str, branch: str) -> str:
    listed = subprocess.run(
        ["git", "ls-remote", repo, f"refs/heads/{branch}"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return listed.split()[0]


def _revisions() -> str:
    if not modal.is_local():
        return os.environ.get("E2E_REVISIONS", "{}")
    return json.dumps(
        {
            "sglang": _revision(SGLANG_SOURCE)
            if SGLANG_SOURCE
            else _branch_head(SGLANG_REPO, SGLANG_BRANCH),
            "miles": _revision(MILES_SOURCE)
            if MILES_SOURCE
            else _branch_head(MILES_REPO, MILES_BRANCH),
        }
    )


REVISIONS = json.loads(_revisions())


def _with_tree(image, source, repo, revision, subdir, target, ignore):
    """Returns `image` with `subdir` from a local tree or git checkout placed at `target`."""
    if source:
        return image.add_local_dir(Path(source, subdir), target, ignore=ignore)
    return image.run_commands(
        f"git clone --filter=blob:none --no-checkout {repo} /tmp/tree "
        f"&& git -C /tmp/tree checkout --quiet {revision} "
        f"&& mv {Path('/tmp/tree', subdir)} {target} && rm -rf /tmp/tree"
    )


IGNORE = ["**/__pycache__", "**/*.pyc", "**/*.so", "_version.py"]
TREES = [
    (
        SGLANG_SOURCE,
        SGLANG_REPO,
        REVISIONS["sglang"],
        "python/sglang",
        SGLANG_OVERLAY,
        IGNORE,
    ),
    (
        MILES_SOURCE,
        MILES_REPO,
        REVISIONS["miles"],
        "",
        MILES_OVERLAY,
        [".git", *IGNORE, "docs/**", "charts/**", "tests/**"],
    ),
]
image = (
    modal.Image.from_registry(MILES_IMAGE)
    .run_commands(PIP_EXTRAS, f"rm -rf {SGLANG_CACHE}")
    .env({"E2E_REVISIONS": json.dumps(REVISIONS)})
)
# Clones are image build steps and must precede local mounts.
for tree in sorted(TREES, key=lambda entry: entry[0] is not None):
    image = _with_tree(image, *tree)
image = (
    image.add_local_file(
        Path(__file__).with_name("seeded_reward.py"), f"{REWARD_DIR}/seeded_reward.py"
    )
    .add_local_file(
        Path(__file__).with_name("lora_slot_check.py"),
        f"{LORA_CHECK_DIR}/lora_slot_check.py",
    )
    .add_local_python_source("configs")
)

# Overlay commands for Stitch EnginePool containers; preserves image-built SGLang extensions.
ENGINE_COMMANDS = [
    PIP_EXTRAS,
    f"git clone --filter=blob:none --no-checkout {SGLANG_REPO} /tmp/sglang "
    f"&& git -C /tmp/sglang checkout --quiet {REVISIONS['sglang']} "
    f"&& cp -a /tmp/sglang/python/sglang/. {SGLANG}/ && rm -rf /tmp/sglang",
    f"git clone --filter=blob:none --no-checkout {MILES_REPO} /tmp/miles "
    f"&& git -C /tmp/miles checkout --quiet {REVISIONS['miles']} "
    f"&& python3 -m pip install --no-deps --no-build-isolation /tmp/miles/packages/miles-gpu-delta "
    f"&& rm -rf /tmp/miles",
]

app = modal.App("stitch-standalone-e2e", image=image)
checkpoints = modal.Volume.from_name("miles-checkpoints")
data = modal.Volume.from_name("gpu-delta-tests")
sglang_cache = modal.Volume.from_name("sglang-cache", create_if_missing=True, version=2)
EXPERIMENTAL_OPTIONS = {"exclude_reserved_capacity": True}
NODE = dict(
    cpu=CPUS,
    memory=1048576,
    ephemeral_disk=2097152,
    timeout=4 * 3600,
    volumes={CHECKPOINTS: checkpoints, DATA: data, SGLANG_CACHE: sglang_cache},
    experimental_options=EXPERIMENTAL_OPTIONS,
)


@app.function(gpu="B200:8", **NODE)
@modal.clustered(size=1)
def run_b200(
    name: str,
    fully_async: bool,
    num_rollout: int,
    resume_at: int,
    codec: str,
) -> dict:
    return _run(name, CONFIGS[name], fully_async, num_rollout, resume_at, codec)


@app.function(gpu="B300:8", **NODE)
@modal.clustered(size=1)
def run_b300(
    name: str,
    fully_async: bool,
    num_rollout: int,
    resume_at: int,
    codec: str,
) -> dict:
    return _run(name, CONFIGS[name], fully_async, num_rollout, resume_at, codec)


@app.local_entrypoint()
def main(
    config: str,
    fully_async: bool = False,
    num_rollout: int = NUM_ROLLOUT,
    resume_at: int = 0,
    codec: str = "",
    out: str = "",
):
    run = {"B200": run_b200, "B300": run_b300}[CONFIGS[config].gpu]
    result = run.remote(config, fully_async, num_rollout, resume_at, codec)
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("revisions", "run_dir")}, indent=1))
    for version, metrics in sorted(
        result["syncs"].items(), key=lambda item: int(item[0])
    ):
        print(f"v{version}: {json.dumps(metrics)}")
    check = result["check"]
    print(
        f"bit-exact check at v{_last_version(fully_async, num_rollout)}: "
        f"{json.dumps(check)[:2000]}"
    )
    if (
        result.get("error")
        or check["differ"]
        or check["only_one"]
        or not check["tensors"]
    ):
        raise SystemExit(f"e2e FAILED: {result.get('error') or 'engines differ'}")
    for rank, counts in enumerate(result.get("lora_slots", [])):
        if (
            not counts["written"]
            or counts["mismatch"]
            or counts["unwritten_nonzero"]
            or counts["written_outside_regions"]
        ):
            raise SystemExit(f"e2e FAILED: rank {rank} lora slot mismatch: {counts}")
    print("e2e passed")


def _engine_gpus(config: Config) -> str:
    return ",".join(str(ENGINE_GPU_START + gpu) for gpu in range(config.engine_gpus))


def _last_version(fully_async: bool, num_rollout: int) -> int:
    """train.py syncs after every step except the last; train_async.py syncs after every step."""
    return num_rollout if fully_async else num_rollout - 1


def _run(
    name: str,
    config: Config,
    fully_async: bool,
    num_rollout: int,
    resume_at: int,
    codec: str,
) -> dict:
    run_dir = Path(
        DATA, "e2e", name, f"{datetime.now():%m%d-%H%M%S}-{os.urandom(2).hex()}"
    )
    logs = run_dir / "logs"
    logs.mkdir(parents=True)
    extra_env = {"GPU_DELTA_CODEC": codec} if codec else {}
    effective = (
        Config(**{**config.__dict__, "env": {**config.env, **extra_env}})
        if extra_env
        else config
    )
    result = {
        "config": name,
        "codec": codec or "default",
        "revisions": install_overlays(),
        "run_dir": str(run_dir),
        "fully_async": fully_async,
        "host": _host(),
    }
    engines: list[Engine] = []

    def start_engine(log: str) -> Engine:
        engine = Engine(
            f"{CHECKPOINTS}/{effective.rollout_checkpoint}",
            effective,
            _engine_gpus(effective),
            ENGINE_PORT,
            logs / log,
        )
        engines.append(engine)
        engine.wait()
        engine.warm_up()
        return engine

    try:
        engine = start_engine("engine.log")
        args = _train_args(effective, run_dir, num_rollout)
        if resume_at:
            first = f"{SAVE}/first"
            train(
                effective,
                logs / "first.log",
                _train_args(
                    effective,
                    run_dir,
                    resume_at + 3,
                    save=first,
                    save_interval=resume_at + 1,
                ),
                fully_async,
            )
            result["first_syncs"] = syncs(logs / "first.log")
            engine.stop()
            engine = start_engine("engine-resumed.log")
            if effective.served_lora:
                args += (
                    f"--lora-adapter-path {first}/torch_dist/iter_{resume_at:07d}/adapter "
                    "--no-load-optim "
                )
            else:
                args += (
                    f"--load {first}/torch_dist --ckpt-step {resume_at} "
                    "--no-load-optim --no-load-rng "
                )
        train(effective, logs / "train.log", args, fully_async)
        result["syncs"] = syncs(logs / "train.log")
        delta_state = engine.state()
        last = _last_version(fully_async, num_rollout)
        if effective.served_lora:
            (version_dir,) = update_dir(effective, run_dir).glob(
                f"{LORA_ADAPTER}_*_v{last}"
            )
            engine.post(
                "/generate",
                {
                    "text": "The river",
                    "lora_path": LORA_ADAPTER,
                    "sampling_params": {"max_new_tokens": 1},
                },
            )
            result["lora_slots"] = engine.check_lora_slot(
                LORA_ADAPTER, str(version_dir)
            )
            result["weight_version"] = engine.weight_version()
        engine.stop()
        reference = Engine(
            f"{CHECKPOINTS}/{effective.rollout_checkpoint}"
            if effective.served_lora
            else str(
                in_checkpoint_dtypes(
                    Path(f"{SAVE}/hf/step_{last - 1}"),
                    Path(CHECKPOINTS, effective.rollout_checkpoint),
                )
            ),
            effective,
            _engine_gpus(effective),
            ENGINE_PORT,
            logs / "reference.log",
        )
        engines.append(reference)
        reference.wait()
        reference_state = reference.state()
        (run_dir / "state.json").write_text(
            json.dumps({"delta": delta_state, "reference": reference_state}, indent=1)
        )
        result["check"] = compare(delta_state, reference_state)
    except Exception as error:
        result["error"] = repr(error)
        result.setdefault("syncs", syncs(logs / "train.log"))
        result.setdefault(
            "check", {"gpus": 0, "tensors": 0, "differ": [], "only_one": []}
        )
    finally:
        for engine in engines:
            engine.stop()
        (run_dir / "result.json").write_text(json.dumps(result, indent=1))
        data.commit()
        sglang_cache.commit()
    return result


def _host() -> dict:
    """Host CPU and PCIe specs so timings across containers stay comparable."""
    cpu = re.search(r"model name\s*: (.+)", Path("/proc/cpuinfo").read_text())
    pcie = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=pcie.link.gen.max,pcie.link.width.max",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
    ).stdout.split("\n")[0]
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.split("\n")[0]
    return {
        "gpu": gpu,
        "cpu": cpu[1] if cpu else None,
        "cpus": os.cpu_count(),
        "pcie": pcie,
    }


def install_overlays() -> dict:
    """Replaces image SGLang and Miles sources with our trees while keeping compiled extensions."""
    with tempfile.TemporaryDirectory() as stash:
        products = [
            Path(path).relative_to(SGLANG)
            for pattern in SGLANG_BUILD_PRODUCTS
            for path in glob(f"{SGLANG}/{pattern}")
        ]
        for product in products:
            (Path(stash) / product).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f"{SGLANG}/{product}", Path(stash) / product)
        shutil.rmtree(SGLANG)
        shutil.copytree(SGLANG_OVERLAY, SGLANG)
        for product in products:
            shutil.copy2(Path(stash) / product, f"{SGLANG}/{product}")
    for directory in MILES_DIRS:
        shutil.rmtree(f"{MILES}/{directory}", ignore_errors=True)
        shutil.copytree(f"{MILES_OVERLAY}/{directory}", f"{MILES}/{directory}")
    for path in Path(MILES_OVERLAY).glob("*.py"):
        shutil.copy2(path, f"{MILES}/{path.name}")
    gpu_delta_pkg = Path(MILES, "packages", "miles-gpu-delta")
    if gpu_delta_pkg.is_dir():
        subprocess.run(
            [
                "python3",
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-build-isolation",
                "-e",
                str(gpu_delta_pkg),
            ],
            check=True,
        )
    return json.loads(os.environ["E2E_REVISIONS"])


class Engine:
    """One SGLang server on `gpus`, logging to `log`."""

    def __init__(
        self, model_path: str, config: Config, gpus: str, port: int, log: Path
    ):
        self.url, self.log = f"http://127.0.0.1:{port}", log
        command = [
            "python3",
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_path,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            *shlex.split(config.engine_args),
        ]
        env = {**os.environ, **config.env, "CUDA_VISIBLE_DEVICES": gpus}
        if config.served_lora:
            site = Path(LORA_CHECK_DIR, "sitecustomize.py")
            if not site.exists():
                site.write_text(LORA_CHECK_SITE)
            env["PYTHONPATH"] = f"{LORA_CHECK_DIR}:{env.get('PYTHONPATH', '')}".rstrip(
                ":"
            )
            env.setdefault("SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION", "0")
        with log.open("w") as out:
            self.process = subprocess.Popen(
                command,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

    def wait(self, timeout: float = 3600) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(
                    f"engine exited {self.process.returncode}, see {self.log}"
                )
            try:
                with urllib.request.urlopen(f"{self.url}/health", timeout=5) as reply:
                    if reply.status == 200:
                        return
            except OSError:
                pass
            time.sleep(5)
        raise TimeoutError(f"engine not ready after {timeout} s, see {self.log}")

    def warm_up(self) -> None:
        """Triggers lazy kernel builds before rollouts begin."""
        self._post(
            "/generate",
            {
                "text": ["Hello"] * 16,
                "sampling_params": {"temperature": 1.0, "max_new_tokens": 16},
            },
        )

    def post(self, path: str, body: dict, timeout: float = 1800):
        """Posts JSON to an engine endpoint and returns the parsed JSON body."""
        return self._post(path, body, timeout=timeout)

    def check_lora_slot(self, name: str, path: str, tag: str = "") -> list[dict]:
        """Checks every rank's served LoRA slot against SGLang's own install of `path`."""
        for stale in glob("/tmp/lora_slot_check_rank*.json"):
            os.unlink(stale)
        check_name = f"__check__{tag}:{name}" if tag else f"__check__{name}"
        self._post("/load_lora_adapter", {"lora_name": check_name, "lora_path": path})
        files = sorted(
            glob("/tmp/lora_slot_check_rank*.json"),
            key=lambda file: int(re.search(r"rank(\d+)", file)[1]),
        )
        assert files, "lora_slot_check is not installed in the engine"
        return [json.loads(Path(file).read_text()) for file in files]

    def weight_version(self) -> str:
        """Returns the engine's current weight_version from /model_info."""
        with urllib.request.urlopen(f"{self.url}/model_info", timeout=60) as reply:
            return json.loads(reply.read())["weight_version"]

    def _post(self, path: str, body: dict, timeout: float = 1800):
        import urllib.error

        request = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.loads(reply.read())
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="replace")[:2000]
            raise RuntimeError(f"SGLang {path}: HTTP {err.code} {detail}") from None

    def state(self) -> dict[str, dict[str, str]]:
        """Every tensor's SHA-256 checksum on each GPU, keyed by TP rank."""
        return tp_states(
            self._post("/weights_checker", {"action": "kernel_state_checksum"})["ranks"]
        )

    def stop(self) -> None:
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=120)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)


_MODEL_CUTS: dict[str, tuple[str, dict[str, object]]] = {
    "deepseek-v4.1-7layer": (
        "deepseek-v4.1",
        {"nlayers": 7, "compress_ratios": "[0,0,2,2,1,1,1]"},
    ),
    "glm5.3-flash-5layer": (
        "glm5.3-flash",
        {"nlayers": 5, "first_k_dense_replace": 3},
    ),
}


def _model_args_cli(model_type: str | None) -> str:
    if model_type is None:
        return ""
    from miles.utils.external_utils.model_args_utils import load_model_args

    base, kwargs = _MODEL_CUTS.get(model_type, (model_type, {}))
    return " ".join(
        shlex.quote(token) for token in load_model_args(base, **kwargs).split()
    )


def train(
    config: Config, log: Path, train_args: str, fully_async: bool, cpus: int = CPUS // 4
) -> None:
    """Runs Miles on a Ray cluster over the first `config.train_gpus` GPUs."""
    gpus = config.train_gpus
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(map(str, range(gpus)))}
    head, cluster = "127.0.0.1", {}
    start = ["ray", "start", "--head", "--num-gpus", str(gpus), "--disable-usage-stats"]
    if config.train_nodes > 1:
        head = modal.experimental.get_cluster_info().container_ipv4_ips[0]
        start += [f"--node-ip-address={head}", f"--port={RAY_PORT}"]
        cluster = {"GLOO_SOCKET_IFNAME": _interface(head)}
    subprocess.run(start, env=env, check=True)
    if config.train_nodes > 1:
        _wait_for_nodes(config.train_nodes)

    pythonpath = ":".join(
        filter(None, [MILES, MEGATRON_PATH, REWARD_DIR, os.environ.get("PYTHONPATH")])
    )
    runtime_env = {
        "env_vars": {
            **config.env,
            "PYTHONUNBUFFERED": "1",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "OMP_NUM_THREADS": str(max(1, cpus // gpus)),
            "PYTHONPATH": pythonpath,
            "MASTER_ADDR": head,
            "no_proxy": ",".join(sorted({"127.0.0.1", head})),
            **cluster,
        }
    }
    command = (
        f"ray job submit --runtime-env-json {shlex.quote(json.dumps(runtime_env))} -- "
        f"python3 {MILES}/{'train_async.py' if fully_async else 'train.py'} "
        f"{_model_args_cli(config.megatron_model_type)} "
        f"{train_args}{'--fully-async ' if fully_async else ''}"
    )
    try:
        with log.open("w") as out:
            subprocess.run(
                command,
                shell=True,
                cwd=MILES,
                env=env,
                stdout=out,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=TRAIN_TIMEOUT,
            )
    finally:
        subprocess.run(["ray", "stop", "--force"], env=env)


def _wait_for_nodes(nodes: int) -> None:
    import ray

    ray.init(address="auto")
    try:
        while sum(node["Alive"] for node in ray.nodes()) < nodes:
            time.sleep(5)
    finally:
        ray.shutdown()


def _interface(address: str) -> str:
    import psutil

    for name, addresses in psutil.net_if_addrs().items():
        if any(entry.address == address for entry in addresses):
            return name
    raise RuntimeError(f"no interface holds {address}")


def _train_args(
    config: Config,
    run_dir: Path,
    num_rollout: int,
    save: str = SAVE,
    save_interval: int | None = None,
) -> str:
    return (
        f"{recipe_args(config, run_dir)}--num-rollout {num_rollout} "
        f"--rollout-external-engine-addrs 127.0.0.1:{ENGINE_PORT} --router miles "
        f"--rollout-num-gpus {config.engine_gpus} --rollout-num-gpus-per-engine {config.engine_gpus} "
        f"--save {save}/torch_dist --save-hf {save}/hf/step_{{rollout_id}} "
        f"--save-interval {save_interval or num_rollout - 1} --no-save-optim "
    )


SEEDED_ROLLOUT = (
    "--custom-rm-path seeded_reward.seeded_random_reward "
    "--rollout-batch-size 4 --n-samples-per-prompt 4 "
    "--rollout-max-response-len 512 --rollout-temperature 1 --global-batch-size 16 "
)
POLICY_LOSS = (
    "--advantage-estimator grpo --entropy-coef 0.00 --eps-clip 0.2 --eps-clip-high 0.28 "
    "--use-tis --tis-clip-low 0.5 --tis-clip 2.0 "
)


def update_dir(config: Config, run_dir: Path) -> Path:
    """Directory where Miles writes adapter versions (served LoRA) or gpu-delta publications."""
    return run_dir / ("adapters" if config.served_lora else "deltas")


def recipe_args(
    config: Config,
    run_dir: Path,
    rollout: str = SEEDED_ROLLOUT,
    loss: str = POLICY_LOSS,
) -> str:
    """Shared Miles training arguments independent of engine delivery and save cadence."""
    te_precision = ""
    if config.te_precision_config is not None:
        path = run_dir / "te_precision.yaml"
        path.write_text(config.te_precision_config)
        te_precision = f"--te-precision-config-file {path} "
    return (
        f"--hf-checkpoint {CHECKPOINTS}/{config.rollout_checkpoint}/ "
        f"--ref-load {CHECKPOINTS}/{config.trainer_checkpoint} "
        f"--prompt-data {DATA}/datasets/dapo-math-17k/dapo-math-17k.jsonl "
        "--input-key prompt --label-key label --apply-chat-template --rollout-shuffle "
        f"{rollout}{loss}"
        "--optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 "
        "--adam-beta1 0.9 --adam-beta2 0.98 "
        f"{'--update-weight-transfer-mode disk-lora' if config.served_lora else f'--update-weight-transfer-mode custom --custom-weight-transfer-protocol-path {GPU_DELTA_PROTOCOL_PATH}'} "
        f"--update-weight-disk-dir {update_dir(config, run_dir)} "
        f"--actor-num-nodes {config.train_nodes} --actor-num-gpus-per-node {config.train_gpus} "
        f"--num-gpus-per-node {config.train_gpus} "
        f"{te_precision}{config.train_args}"
    )


def syncs(log: Path) -> dict[int, dict]:
    """Extracts weight-update perf metrics logged per step by Miles."""
    found: dict[int, dict] = {}
    if not log.exists():
        return found
    for match in re.finditer(r"perf (\d+): (\{.*\})", log.read_text(errors="replace")):
        try:
            metrics = ast.literal_eval(match[2])
        except (SyntaxError, ValueError):
            continue
        weight_update = {
            key.removeprefix("perf/").removeprefix("update_weights_"): value
            for key, value in metrics.items()
            if "update_weights" in key or "finalize_and_resume_engines" in key
        }
        if weight_update:
            found[int(match[1])] = weight_update
    return found


def server_args(engine_args: str) -> dict[str, str]:
    """Parses CLI `--flag value...` tokens into SGLangEndpoint's dict format."""
    args: dict[str, str] = {}
    flag = ""
    for word in shlex.split(engine_args):
        if word.startswith("--"):
            flag, args[word] = word, ""
        else:
            args[flag] = f"{args[flag]} {word}".strip()
    return args


def _hf_weight_files(checkpoint: Path) -> list[Path]:
    index = checkpoint / "model.safetensors.index.json"
    if index.is_file():
        return sorted(
            {
                checkpoint / name
                for name in json.loads(index.read_text())["weight_map"].values()
            }
        )
    return sorted(checkpoint.glob("*.safetensors"))


def in_checkpoint_dtypes(save: Path, checkpoint: Path) -> Path:
    """Casts saved floats to `checkpoint`'s dtypes and fills in any unexported base tensors."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    floats = {"F32": torch.float32, "BF16": torch.bfloat16, "F16": torch.float16}
    checkpoint_files = _hf_weight_files(checkpoint)
    canonical = {}
    for path in checkpoint_files:
        with safe_open(path, "pt") as f:
            canonical.update((name, f.get_slice(name).get_dtype()) for name in f.keys())
    target = save.with_name(f"{save.name}-checkpoint-dtypes")
    target.mkdir()
    present: set[str] = set()
    for path in save.iterdir():
        if path.name == "model.safetensors.index.json":
            continue
        casts = {}
        if path.suffix == ".safetensors":
            with safe_open(path, "pt") as f:
                keys = list(f.keys())
                present.update(keys)
                for name in keys:
                    dtype, wanted = f.get_slice(name).get_dtype(), canonical.get(name)
                    if dtype != wanted and dtype in floats and wanted in floats:
                        casts[name] = floats[wanted]
                if casts:
                    tensors = {name: f.get_tensor(name) for name in keys}
                    metadata = f.metadata()
        if not casts:
            (target / path.name).symlink_to(path)
            continue
        save_file(
            {name: t.to(casts.get(name, t.dtype)) for name, t in tensors.items()},
            target / path.name,
            metadata,
        )
    index_path = save / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map: dict[str, str] = dict(index.get("weight_map", {}))
        total_size = int(index.get("metadata", {}).get("total_size", 0))
    else:
        weight_map = {}
        total_size = 0
        for path in sorted(target.glob("*.safetensors")):
            with safe_open(path, "pt") as f:
                for name in f.keys():
                    weight_map[name] = path.name
                    total_size += f.get_tensor(name).nbytes
    extra_idx = 0
    for source in checkpoint_files:
        with safe_open(source, "pt") as f:
            missing = {
                name: f.get_tensor(name) for name in f.keys() if name not in present
            }
        if not missing:
            continue
        extra_idx += 1
        shard_name = f"model-base-{extra_idx:05d}.safetensors"
        save_file(missing, target / shard_name)
        for name, tensor in missing.items():
            weight_map[name] = shard_name
            present.add(name)
            total_size += tensor.nbytes
    if index_path.is_file() or extra_idx > 0:
        (target / "model.safetensors.index.json").write_text(
            json.dumps(
                {"metadata": {"total_size": total_size}, "weight_map": weight_map},
                indent=2,
            )
        )
    return target


def tp_states(ranks: list[dict]) -> dict[str, dict[str, str]]:
    """Groups a `weights_checker` `state_checksum` reply by TP rank."""
    return {
        f"tp{rank['parallelism_info'][0]['tp_rank']}": rank["checksums"]
        for rank in ranks
    }


def _base(checksums: dict) -> dict:
    """Filters out SGLang's LoRA adapter slot buffers so base weights compare directly."""
    return {
        name: checksum
        for name, checksum in checksums.items()
        if name.rpartition(".")[2] not in LORA_SLOTS
        and not name.endswith(("_lora_a_weights", "_lora_b_weights"))
    }


def compare(delta: dict, reference: dict) -> dict:
    """Returns per-GPU differing or missing tensors between two state checksum dicts."""
    differ, only_one = [], []
    for gpu in sorted(delta.keys() | reference.keys()):
        a, b = _base(delta.get(gpu, {})), _base(reference.get(gpu, {}))
        only_one += [f"{gpu} {name}" for name in sorted(a.keys() ^ b.keys())]
        differ += [
            f"{gpu} {name}"
            for name in sorted(a.keys() & b.keys())
            if a[name] != b[name]
        ]
    return {
        "gpus": len(delta),
        "tensors": sum(len(_base(checksums)) for checksums in delta.values()),
        "differ": differ,
        "only_one": only_one,
    }
