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

from stitch.control import Clocks
from stitch.sglang import SGLangConfig


@dataclass(frozen=True)
class PoolConfig:
    """The engines' Modal Server: hardware and scaling settings."""

    gpu: str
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
        if self.ephemeral_disk is not None and self.ephemeral_disk <= 0:
            raise ValueError(
                f"ephemeral_disk must be positive (MiB), got {self.ephemeral_disk!r}"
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
    versions: str
    engine: SGLangConfig
    pool: PoolConfig
    adapters: str | None = None
    image_commands: list[str] = field(default_factory=list)
    compile_cache: str | None = "stitch-compile-cache"
    clocks: Clocks = Clocks()

    def __post_init__(self):
        if self.adapters is not None and self.engine.attention_dp:
            raise ValueError(
                "adapters are not supported with attention DP (SGLang requires pinned adapters under attention DP)"
            )

    @property
    def app_name(self) -> str:
        return f"stitch-{self.run_id}"

    @property
    def versions_volume(self) -> str:
        """The Volume the trainer commits each version to and the engines reload: STITCH_VERSIONS_VOLUME."""
        return self.volumes[self.mount_of(self.versions)]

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
        return cls(
            **{
                **fields,
                "engine": SGLangConfig(**fields["engine"]),
                "pool": PoolConfig(**fields["pool"]),
                "clocks": Clocks(**fields["clocks"]),
            }
        )


@dataclass(frozen=True)
class Run:
    url: str
    app_name: str

    def status(self) -> dict:
        """The head, how many engines serve each version, and how many are catching up."""
        return modal.Cls.from_name(self.app_name, "Control")().status.remote()

    def stop(self) -> None:
        """Stops the run's app; a run already stopped stays stopped."""
        try:
            app = modal.App.lookup(self.app_name)
        except modal.exception.NotFoundError:
            app = None
        if app is not None:
            app.stop()
        # Clean up persisted control state for this run if present.
        try:
            store = modal.Dict.from_name("stitch-control-state")
            store.pop(self.app_name.removeprefix("stitch-"), None)
        except modal.exception.NotFoundError:
            pass
        except modal.exception.Error as error:
            warnings.warn(
                f"could not remove stitch-control-state entry for {self.app_name}: {error}",
                stacklevel=2,
            )


def create_run(config: RunConfig) -> Run:
    """Deploys the run's app, or reuses an identical deployment; a different config needs a new run_id."""
    checkpoint_volume = config.volumes[config.mount_of(config.checkpoint)]
    if config.versions_volume == checkpoint_volume:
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
