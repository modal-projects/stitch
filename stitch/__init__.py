"""Stitch: autoscaled Modal inference engines following a trainer's weights."""

from stitch.client import (
    AdapterRejectedError,
    ModeConflictError,
    StitchClient,
    StitchError,
)
from stitch.control import Clocks
from stitch.run import PoolConfig, Run, RunConfig, create_run, stop_run
from stitch.sglang import GpuOverride, SGLangConfig
from stitch.sync import (
    GpuDeltaSync,
    GpuDeltaSyncSession,
    LoraSync,
    LoraSyncSession,
    MultiLoraSync,
)
from stitch.trainer import commit_volume, stage_adapter_dir, upload_dir

__all__ = [
    "AdapterRejectedError",
    "Clocks",
    "GpuDeltaSync",
    "GpuDeltaSyncSession",
    "GpuOverride",
    "LoraSync",
    "LoraSyncSession",
    "ModeConflictError",
    "MultiLoraSync",
    "PoolConfig",
    "Run",
    "RunConfig",
    "SGLangConfig",
    "StitchClient",
    "StitchError",
    "commit_volume",
    "create_run",
    "stage_adapter_dir",
    "stop_run",
    "upload_dir",
]
