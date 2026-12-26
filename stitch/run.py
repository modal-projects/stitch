"""A run's config, and creating or stopping the run's app on Modal."""

import dataclasses
import json
import os
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import modal

from stitch.client import StitchClient
from stitch.control import Clocks
from stitch.sglang import GpuOverride, SGLangConfig, _merge_server_args


def gpu_specs(gpu: str | list[str]) -> tuple[str, ...]:
    """Validates `PoolConfig.gpu` and returns the ordered Modal GPU spec strings."""
    if isinstance(gpu, str):
        raw = [gpu]
    elif isinstance(gpu, list):
        raw = gpu
    else:
        raise TypeError(f"gpu must be str or list[str], got {type(gpu).__name__}")
    if not raw:
        raise ValueError("gpu must not be empty")
    specs: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise TypeError(f"each gpu entry must be str, got {type(item).__name__}")
        spec = item.strip()
        if not spec:
            raise ValueError("gpu entry must not be blank")
        gpu_type, sep, count_str = spec.partition(":")
        if not gpu_type.strip():
            raise ValueError(f"invalid gpu spec: {item!r}")
        if sep:
            try:
                count = int(count_str)
            except ValueError:
                raise ValueError(f"invalid gpu count in {item!r}") from None
            if count <= 0 or count_str != str(count):
                raise ValueError(f"invalid gpu count in {item!r}")
        specs.append(spec)
    return tuple(specs)


def is_whole_node_gpu(gpu: str | list[str]) -> bool:
    """True iff every GPU spec in `gpu` requests a full node (4 A10 or 8 other GPUs) with no `+`."""
    for spec in gpu_specs(gpu):
        gpu_type, _, count = spec.upper().partition(":")
        if "+" in gpu_type:
            return False
        base = gpu_type.rstrip("!")
        if int(count or 1) != (4 if base == "A10" else 8):
            return False
    return True


@dataclass(frozen=True)
class PoolConfig:
    """The engines' Modal Server: hardware and scaling settings."""

    gpu: str | list[str]
    cpu: float | None = None
    memory: int | None = None
    ephemeral_disk: int | None = None
    min_containers: int = 1
    max_containers: int | None = None
    buffer_containers: int | None = None
    target_concurrency: float | None = None
    scaleup_window: int | None = None
    scaledown_window: int | None = None
    # Covers checkpoint load plus catch-up across publications.
    startup_timeout: int = 3600
    exit_grace_period: int = 3600
    # Keep rollout client, Modal proxy and engines in the same region to minimize RTT.
    routing_region: str = "us-east"
    compute_region: str | list[str] | None = None
    experimental_options: dict[str, str | bool | int] = field(default_factory=dict)
    secrets: list[str] = field(default_factory=list)
    autoscale: bool = False

    def __post_init__(self):
        gpu_specs(self.gpu)
        if self.ephemeral_disk is not None and self.ephemeral_disk <= 0:
            raise ValueError(
                f"ephemeral_disk must be positive, got {self.ephemeral_disk!r}"
            )
        if self.scaleup_window is not None and self.scaleup_window < 0:
            raise ValueError(
                f"scaleup_window must be non-negative, got {self.scaleup_window!r}"
            )
        for name in self.secrets:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"secret name must be a non-blank str, got {name!r}")


@dataclass(frozen=True)
class RunConfig:
    """Immutable configuration for one deployed Stitch run."""

    run_id: str
    image: str
    volumes: dict[str, str]
    checkpoint: str
    engine: SGLangConfig
    pool: PoolConfig
    versions: str | None = None
    adapters: str | None = None
    image_commands: list[str] = field(default_factory=list)
    compile_cache: str | None = "stitch-compile-cache"
    lora_codecs: list[str] = field(default_factory=lambda: ["safetensors", "bpxz0002"])
    clocks: Clocks = Clocks()

    def __post_init__(self):
        if self.versions is None and self.adapters is None:
            raise ValueError("at least one of versions or adapters must be set")
        if self.adapters is not None:
            if self.engine.attention_dp:
                raise ValueError(
                    "adapters are not supported with attention DP (SGLang requires pinned adapters under attention DP)"
                )
            for key, override in self.engine.gpu_overrides.items():
                overridden = dataclasses.replace(
                    self.engine,
                    server_args=_merge_server_args(
                        self.engine.server_args, override.args
                    ),
                )
                if overridden.attention_dp:
                    raise ValueError(
                        f"adapters are not supported with attention DP (gpu_overrides[{key!r}] enables attention DP)"
                    )

    @property
    def app_name(self) -> str:
        return f"stitch-{self.run_id}"

    @property
    def versions_volume(self) -> str | None:
        """The Volume the trainer commits each version to and the engines reload: STITCH_VERSIONS_VOLUME."""
        return (
            None
            if self.versions is None
            else self.volumes[self.mount_of(self.versions)]
        )

    @property
    def adapters_volume(self) -> str | None:
        """The Volume the trainer commits multi-LoRA adapters to: STITCH_ADAPTERS_VOLUME."""
        return (
            None
            if self.adapters is None
            else self.volumes[self.mount_of(self.adapters)]
        )

    @property
    def server_options(self) -> dict[str, str | bool | int]:
        """Modal's KV-aware router options, pinning requests to the engine's DP ranks."""
        options = {"kv_aware_routing": True, **self.pool.experimental_options}
        ranks = self.engine.dp_ranks
        if ranks > 1:
            given = options.setdefault("kv_aware_routing_dp_size", ranks)
            if given != ranks:
                raise ValueError(
                    f"kv_aware_routing_dp_size {given} is not the engine's {ranks} DP ranks"
                )
        return options

    def mount_of(self, path: str) -> str:
        """The mount in `volumes` that `path` is under."""
        mounts = [mount for mount in self.volumes if Path(path).is_relative_to(mount)]
        if not mounts:
            raise ValueError(
                f"{path} is under none of the run's volumes {sorted(self.volumes)}"
            )
        return max(mounts, key=len)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "RunConfig":
        fields = json.loads(text)
        engine_fields = dict(fields["engine"])
        if "gpu_overrides" in engine_fields:
            engine_fields["gpu_overrides"] = {
                key: GpuOverride(**override)
                for key, override in engine_fields["gpu_overrides"].items()
            }
        return cls(
            **{
                **fields,
                "engine": SGLangConfig(**engine_fields),
                "pool": PoolConfig(**fields["pool"]),
                "clocks": Clocks(**fields["clocks"]),
            }
        )


@dataclass(frozen=True)
class Run:
    url: str
    app_name: str

    def client(self, **kwargs) -> StitchClient:
        """Returns a `StitchClient` bound to this run's Control API URL."""
        return StitchClient(self.url, **kwargs)

    def info(self) -> dict:
        """Returns pool endpoints (e.g. `inference_url`)."""
        return self.client().info()

    def status(
        self,
        *,
        start: int | None = None,
        start_id: str | None = None,
        head: int | None = None,
        publication: dict | None = None,
    ) -> dict:
        """The head, how many engines serve each version, per-engine status, and GPUs."""
        if start is None and start_id is None and head is None and publication is None:
            return modal.Cls.from_name(self.app_name, "Control")().status.remote()
        return self.client().status(
            start=start, start_id=start_id, head=head, publication=publication
        )

    def start(
        self,
        version: int = 0,
        *,
        kind: str = "gpu_delta",
        **extra,
    ) -> dict:
        """Starts or resumes the run via the Control API."""
        return self.client().start(version, kind=kind, **extra)

    def publish_version(
        self,
        version: int,
        *,
        start: int,
        start_id: str,
        publication: dict | None = None,
        base_version: int | None = None,
    ) -> dict:
        """Publishes a full-weight delta or single-LoRA version and waits for the barrier."""
        return self.client().publish_version(
            version,
            start=start,
            start_id=start_id,
            publication=publication,
            base_version=base_version,
        )

    def publish_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        weight_version: str | None = None,
        withdrawn: bool = False,
        start: int = -1,
        start_id: str | None = None,
    ) -> dict:
        """Publishes or withdraws one multi-LoRA adapter (inflight or snapshot) and waits for the barrier."""
        return self.client().publish_adapter(
            path=path,
            lora_name=lora_name,
            weight_version=weight_version,
            withdrawn=withdrawn,
            start=start,
            start_id=start_id,
        )

    def withdraw_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        start: int = -1,
        start_id: str | None = None,
    ) -> dict:
        """Withdraws (unloads) one multi-LoRA adapter across serving engines."""
        return self.client().withdraw_adapter(
            path=path,
            lora_name=lora_name,
            start=start,
            start_id=start_id,
        )

    def stop(
        self,
        *,
        clear_state: bool = True,
        environment: str | None = None,
    ) -> None:
        """Stops the run's app; a run already stopped stays stopped."""
        stop_run(
            self.app_name.removeprefix("stitch-"),
            clear_state=clear_state,
            environment=environment,
        )


def stop_run(
    run_id: str,
    *,
    clear_state: bool = True,
    environment: str | None = None,
) -> None:
    """Stops the Modal app `stitch-<run_id>` and optionally clears persisted control state."""
    app_name = f"stitch-{run_id}"
    try:
        app = modal.App.lookup(app_name, environment_name=environment)
        app.stop()
    except modal.exception.NotFoundError:
        pass
    if clear_state:
        try:
            store = modal.Dict.from_name(
                "stitch-control-state",
                environment_name=environment,
            )
            store.pop(run_id, None)
        except (KeyError, modal.exception.NotFoundError):
            pass
        except modal.exception.Error as error:
            warnings.warn(
                f"could not remove stitch-control-state entry for {app_name}: {error}",
                stacklevel=2,
            )


def create_run(config: RunConfig) -> Run:
    """Deploys the run's app, or reuses an identical deployment; a different config needs a new run_id."""
    checkpoint_volume = config.volumes[config.mount_of(config.checkpoint)]
    if (
        config.versions_volume is not None
        and config.versions_volume == checkpoint_volume
    ):
        warnings.warn(
            f"versions and the checkpoint share the Volume {checkpoint_volume}: reloading that Volume "
            "evicts the checkpoint page cache (~0.08 s/GB), delaying the first version. Put versions "
            "on a separate Volume.",
            stacklevel=2,
        )
    if (
        config.adapters_volume is not None
        and config.adapters_volume == checkpoint_volume
    ):
        warnings.warn(
            f"adapters and the checkpoint share the Volume {checkpoint_volume}: reloading that Volume "
            "evicts the checkpoint page cache. Put adapters on a separate Volume.",
            stacklevel=2,
        )
    control = modal.Cls.from_name(config.app_name, "Control")()
    try:
        deployed = control.run_config.remote()
    except modal.exception.NotFoundError:
        deployed = None
    if deployed is None:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "modal",
                "deploy",
                "-m",
                "stitch.app",
                "--name",
                config.app_name,
            ],
            env={**os.environ, "STITCH_RUN": config.to_json()},
            check=True,
        )
    elif deployed != config.to_json():
        raise ValueError(
            f"run {config.run_id} is deployed with another config; a new config is a new run id"
        )
    return Run(
        url=control.api.get_web_url(),
        app_name=config.app_name,
    )
