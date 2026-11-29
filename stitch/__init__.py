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
from stitch.trainer import stage_adapter_dir

__all__ = [
    "AdapterRejectedError",
    "Clocks",
    "GpuOverride",
    "ModeConflictError",
    "PoolConfig",
    "Run",
    "RunConfig",
    "SGLangConfig",
    "StitchClient",
    "StitchError",
    "create_run",
    "stage_adapter_dir",
    "stop_run",
]
