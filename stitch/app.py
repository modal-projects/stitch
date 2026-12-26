"""One run's app on Modal, built from STITCH_RUN: control service and engine pool."""

import dataclasses
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import threading
import time
from pathlib import Path

import modal

from stitch.control import ControlService, Failed, Refused
from stitch.engine import AdapterStage, ControlClient, EngineContainer
from stitch.run import RunConfig, is_whole_node_gpu
from stitch.sglang import SGLang, resolve_for_gpu
from stitch.solver import Solver

PORT = 8000
ADAPTERS_PRIVATE_MOUNT = "/stitch-adapters"
logger = logging.getLogger(__name__)
_handler = logging.StreamHandler()
_handler.setFormatter(
    logging.Formatter("%(asctime)s %(name)s %(levelname)s %(message)s")
)
logging.getLogger("stitch").addHandler(_handler)
logging.getLogger("stitch").setLevel(logging.INFO)
logging.getLogger("stitch").propagate = False

config = RunConfig.from_json(os.environ["STITCH_RUN"])
ENV = {"STITCH_RUN": os.environ["STITCH_RUN"]}
# Engines only read run Volumes; read-only mounts reload without committing first.
# The versions and adapters Volumes always use Modal VolumeFS v2 for fast writes and parallel reads.
versions_mount = (
    config.mount_of(config.versions) if config.versions is not None else None
)
adapters_mount = (
    config.mount_of(config.adapters) if config.adapters is not None else None
)
v2_mounts = {m for m in (versions_mount, adapters_mount) if m is not None}
volumes = {
    mount: modal.Volume.from_name(
        name, **({"version": 2} if mount in v2_mounts else {})
    ).with_mount_options(read_only=True)
    for mount, name in config.volumes.items()
}
versions_volume = volumes[versions_mount] if versions_mount is not None else None
adapters_volume = (
    modal.Volume.from_name(config.adapters_volume, version=2).with_mount_options(
        read_only=True
    )
    if config.adapters_volume is not None
    else None
)
COMPILE_CACHE_MOUNT = "/compile-cache"
compile_cache_volume = (
    modal.Volume.from_name(config.compile_cache, create_if_missing=True, version=2)
    if config.compile_cache
    else None
)
# Mount the adapters Volume privately so local copies live at config.adapters without holding Volume FDs.
engine_volumes = {
    mount: vol
    for mount, vol in volumes.items()
    if mount != adapters_mount or mount == versions_mount
}
if adapters_volume is not None:
    engine_volumes[ADAPTERS_PRIVATE_MOUNT] = adapters_volume
if compile_cache_volume:
    engine_volumes[COMPILE_CACHE_MOUNT] = compile_cache_volume


def _base_image(image_ref: str) -> modal.Image:
    """Resolve either a prebuilt Modal Image ID (`im-...`) or a container registry tag."""
    if image_ref.startswith("im-"):
        return modal.Image.from_id(image_ref)
    return modal.Image.from_registry(image_ref)


image = (
    _base_image(config.image)
    .run_commands(
        *config.image_commands,
        "python3 -m pip install --no-deps autoinference-utils==0.3.0",
        # autoinference-utils launches SGLang via `python`; ensure it points at the active python3.
        "python -c 'import sglang' || ln -sf \"$(command -v python3)\" /usr/local/bin/python",
        "python -c 'import sglang'",
    )
    .add_local_python_source("stitch")
)
app = modal.App(config.app_name, image=image)


@app.cls(
    cpu=1,
    memory=2048,
    min_containers=0,
    max_containers=1,
    scaledown_window=600,
    timeout=math.ceil(2 * config.clocks.barrier),
    env=ENV,
)
@modal.concurrent(max_inputs=1000)
class Control:
    @modal.enter()
    def enter(self):
        store = modal.Dict.from_name("stitch-control-state", create_if_missing=True)
        initial = store.get(config.run_id)
        self.service = ControlService(
            config.clocks,
            state=initial,
            on_state=lambda snapshot: store.__setitem__(config.run_id, snapshot),
        )
        self.pool = modal.Server.from_name(config.app_name, "EnginePool")
        count = None
        if config.pool.autoscale:
            # A restarted service continues from the count it last set.
            count = self.pool.autoscaler.settings().max_containers
        self.solver = Solver(
            config.pool.min_containers, config.pool.max_containers, count
        )
        threading.Thread(target=self._size_pool, daemon=True).start()

    @modal.method()
    def open(
        self,
        engine_id: str,
        version: int,
        start_id: str | None,
        adapters_seq: int = 0,
        adapters_id: str | None = None,
        gpu: str | None = None,
    ) -> dict:
        return self.service.open(
            engine_id,
            version,
            start_id,
            adapters_seq=adapters_seq,
            adapters_id=adapters_id,
            gpu=gpu,
        )

    @modal.method()
    def next(
        self,
        engine_id: str,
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
        return self.service.next(
            engine_id,
            version,
            seen,
            start_id,
            busy=busy,
            adapters_seq=adapters_seq,
            adapters_id=adapters_id,
            adapters_seen=adapters_seen,
            adapters_seen_id=adapters_seen_id,
            gpu=gpu,
        )

    @modal.method()
    def served(self, engine_id: str, version: int, stats: dict, start_id: str) -> dict:
        return self.service.served(engine_id, version, stats, start_id)

    @modal.method()
    def adapters_synced(
        self,
        engine_id: str,
        seq: int,
        adapters_id: str,
        start_id: str | None,
        errors: dict[str, str] | None = None,
    ) -> dict:
        return self.service.adapters_synced(
            engine_id, seq, adapters_id, start_id, errors=errors
        )

    @modal.method()
    def fail(self, engine_id: str, version: int) -> None:
        self.service.fail(engine_id, version)

    @modal.method()
    def report_load(self, engine_id: str, load: dict) -> None:
        self.service.report_load(engine_id, load)

    @modal.method()
    def leave(self, engine_id: str) -> None:
        self.service.leave(engine_id)

    @modal.method()
    def run_config(self) -> str:
        return os.environ["STITCH_RUN"]

    @modal.method()
    def status(self) -> dict:
        return self.service.status()

    @modal.asgi_app(requires_proxy_auth=True)
    def api(self):
        from fastapi import FastAPI, HTTPException

        web, service = FastAPI(), self.service

        @web.get("/info")
        def info() -> dict:
            return {
                "inference_url": self.pool.get_url(),
                "capabilities": {
                    "gpu_delta": config.versions is not None,
                    "lora": config.versions is not None,
                    "adapters": config.adapters is not None,
                    "lora_codecs": ["safetensors", "bpxz0002"],
                },
            }

        @web.post("/start")
        def start(body: dict) -> dict:
            try:
                reply = service.start(int(body["version"]), body.get("publication"))
            except Refused as error:
                raise HTTPException(409, str(error)) from None
            return {
                "inference_url": self.pool.get_url(),
                **reply,
            }

        @web.post("/versions")
        def versions(body: dict) -> dict:
            try:
                return service.publish(
                    int(body["version"]),
                    int(body["base_version"]),
                    int(body["start"]),
                    body["start_id"],
                    body.get("publication"),
                )
            except Refused as error:
                raise HTTPException(409, str(error)) from None
            except Failed as error:
                raise HTTPException(422, str(error)) from None

        @web.post("/adapters")
        def adapters(body: dict) -> dict:
            try:
                return service.publish_adapter(
                    path=body.get("path"),
                    lora_name=body.get("lora_name"),
                    weight_version=body.get("weight_version"),
                    withdrawn=bool(body.get("withdrawn", False)),
                    start_version=int(body.get("start", -1)),
                    start_id=body.get("start_id", ""),
                )
            except Refused as error:
                raise HTTPException(409, str(error)) from None
            except Failed as error:
                raise HTTPException(422, str(error)) from None

        @web.post("/steps")
        def steps(body: dict) -> dict:
            self.solver.observe_step(
                time.monotonic(),
                float(body["seconds"]),
                float(body["waited"]),
                int(body["consumed"]),
            )
            return {}

        @web.post("/load")
        def load(body: dict) -> dict:
            if "produced" in body:
                self.solver.observe_load(
                    time.monotonic(),
                    int(body["produced"]),
                    float(body.get("held") or 0.0),
                    body.get("lifetime"),
                )
            if (current := service.load()) is None:
                if service.serving() == 0:
                    return {"capacity": 0, "running": 0, "queued": 0}
                return {"capacity": None, "running": None, "queued": None}
            return {
                "capacity": current["slots"],
                "running": current["running"],
                "queued": current["queued"],
            }

        @web.get("/status")
        def status(
            start: int | None = None,
            start_id: str | None = None,
            head: int | None = None,
            publication: str | None = None,
        ) -> dict:
            try:
                reply = service.status(
                    start,
                    start_id,
                    head,
                    None if publication is None else json.loads(publication),
                )
            except Refused as error:
                raise HTTPException(409, str(error)) from None
            if self.solver.decision is not None:
                reply["solver"] = self.solver.decision._asdict()
            return reply

        return web

    def _size_pool(self) -> None:
        """Keeps the run's engine count, or auto mode's, dropping min_containers to 0 while idle."""
        asked: dict[str, int] = {}
        solved = -math.inf
        while True:
            away = self.service.is_idle()
            now = time.monotonic()
            if now - solved >= 60:
                self.solver.decide(now, self.service.serving(), self.service.load())
                solved = now
            if (count := self.solver.count) is None:
                settings = {"min_containers": 0 if away else config.pool.min_containers}
            else:
                settings = {
                    "min_containers": 0 if away else count,
                    "max_containers": count,
                }
            changed = {
                key: value for key, value in settings.items() if asked.get(key) != value
            }
            if changed:
                self.pool.autoscaler.update(**changed)
                asked |= changed
            time.sleep(config.clocks.wait)


# XDG_CACHE_HOME covers FlashInfer and CuTe DSL kernel caches.
CACHE_FOLDERS = {
    "SGLANG_CACHE_DIR": "sglang",
    "TRITON_CACHE_DIR": "triton",
    "TORCHINDUCTOR_CACHE_DIR": "inductor",
    "CUDA_CACHE_PATH": "nv",
    "XDG_CACHE_HOME": "xdg",
    "TILELANG_CACHE_DIR": "tilelang",
    "DG_JIT_CACHE_DIR": "deep_gemm",
}
LOCAL_COMPILE_CACHE = Path("/root/compile-cache")


def compile_cache_key(
    image_name: str,
    image_commands: list[str],
    gpu: str,
    checkpoint: str,
) -> str:
    """Stable archive key combining base image, overlay commands, GPU model, and checkpoint name."""
    parts = [image_name, gpu, Path(checkpoint).name]
    if image_commands:
        digest = hashlib.sha256("\n".join(image_commands).encode()).hexdigest()[:12]
        parts.insert(1, digest)
    return "__".join(re.sub(r"[^A-Za-z0-9._-]", "_", part) for part in parts)


def _detect_gpu() -> tuple[str, int]:
    """Returns `(gpu_name, gpu_count)` for this container via `nvidia-smi`."""
    lines = [
        line.strip()
        for line in subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        if line.strip()
    ]
    if not lines:
        raise RuntimeError("nvidia-smi reported no GPUs")
    return lines[0], len(lines)


class CompileCache:
    """Stores compiled kernels as one archive per image/overlay/GPU/model on a shared Volume."""

    def __init__(
        self,
        volume: modal.Volume,
        gpu: str | None = None,
        checkpoint: str | None = None,
    ):
        if gpu is None:
            gpu, _ = _detect_gpu()
        resolved_checkpoint = config.checkpoint if checkpoint is None else checkpoint
        name = compile_cache_key(
            config.image, config.image_commands, gpu, resolved_checkpoint
        )
        self.volume, self.archive = volume, Path(COMPILE_CACHE_MOUNT, f"{name}.tar")
        self.restored = 0

    def restore(self) -> dict[str, str]:
        """Unpacks the archive onto local disk and returns the cache env vars."""
        LOCAL_COMPILE_CACHE.mkdir(parents=True, exist_ok=True)
        if self.archive.is_file():
            try:
                subprocess.run(
                    ["tar", "-xf", str(self.archive), "-C", str(LOCAL_COMPILE_CACHE)],
                    check=True,
                )
            except subprocess.CalledProcessError:
                logger.warning("the compile cache was not restored", exc_info=True)
        self.restored = _file_count(LOCAL_COMPILE_CACHE)
        return {
            variable: str(LOCAL_COMPILE_CACHE / folder)
            for variable, folder in CACHE_FOLDERS.items()
        }

    def save(self) -> None:
        """Atomically writes back the archive when this engine compiled additional kernels."""
        try:
            if _file_count(LOCAL_COMPILE_CACHE) == self.restored:
                return
            partial = self.archive.with_name(
                f"{self.archive.name}.{os.environ['MODAL_TASK_ID']}"
            )
            subprocess.run(
                ["tar", "-cf", str(partial), "-C", str(LOCAL_COMPILE_CACHE), "."],
                check=True,
            )
            partial.rename(self.archive)
            self.volume.commit()
        except Exception:
            logger.warning("the compile cache was not saved", exc_info=True)


def _file_count(folder: Path) -> int:
    return sum(len(files) for _, _, files in os.walk(folder))


def _node(cls):
    """Wraps a whole-node engine (4 A10 or 8 other GPUs) as a single-node cluster."""
    if not is_whole_node_gpu(config.pool.gpu):
        return cls
    return modal.clustered(size=1)(cls)


@app.server(
    gpu=config.pool.gpu,
    port=PORT,
    startup_timeout=config.pool.startup_timeout,
    min_containers=config.pool.min_containers,
    # Auto mode starts at its minimum, and the control service adjusts the count from there.
    max_containers=config.pool.min_containers
    if config.pool.autoscale
    else config.pool.max_containers,
    buffer_containers=config.pool.buffer_containers,
    target_concurrency=config.pool.target_concurrency,
    scaleup_window=config.pool.scaleup_window,
    scaledown_window=config.pool.scaledown_window,
    exit_grace_period=config.pool.exit_grace_period,
    routing_region=config.pool.routing_region,
    compute_region=config.pool.compute_region,
    cpu=config.pool.cpu,
    memory=config.pool.memory,
    ephemeral_disk=config.pool.ephemeral_disk,
    secrets=(
        [modal.Secret.from_name(name) for name in config.pool.secrets]
        if config.pool.secrets
        else None
    ),
    volumes=engine_volumes,
    env=ENV,
    experimental_options=config.server_options,
)
@_node
class EnginePool:
    @modal.enter()
    def enter(self):
        gpu_name, gpu_count = _detect_gpu()
        logger.info("scheduled on %dx %s", gpu_count, gpu_name)
        engine_config, checkpoint = resolve_for_gpu(
            config.engine, config.checkpoint, gpu_name, gpu_count
        )
        cache = (
            CompileCache(compile_cache_volume, gpu=gpu_name, checkpoint=checkpoint)
            if compile_cache_volume
            else None
        )
        engine = SGLang(
            checkpoint,
            version=-1,
            port=PORT,
            config=dataclasses.replace(
                engine_config,
                env={**(cache.restore() if cache else {}), **engine_config.env},
            ),
            startup_timeout=config.pool.startup_timeout,
            engine_id=os.environ["MODAL_TASK_ID"],
        )
        control = ControlClient(Control(), os.environ["MODAL_TASK_ID"], config.clocks)
        adapter_stage = None
        if config.adapters is not None and adapters_volume is not None:
            rel = Path(config.adapters).relative_to(config.mount_of(config.adapters))
            adapter_stage = AdapterStage(
                local_root=Path(config.adapters),
                volume_root=Path(ADAPTERS_PRIVATE_MOUNT) / rel,
                reload=adapters_volume.reload,
            )
        self.container = EngineContainer(
            engine,
            control,
            Path(config.versions) if config.versions is not None else None,
            versions_volume.reload if versions_volume is not None else None,
            adapter_stage=adapter_stage,
            gpu=gpu_name,
        )
        self.container.enter()
        if cache:
            threading.Thread(target=cache.save, daemon=True).start()

    @modal.exit()
    def exit(self):
        self.container.exit()
