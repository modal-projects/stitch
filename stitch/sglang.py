"""SGLang as Stitch's engine: one server in this container, synced through Miles gpu-delta."""

import asyncio
import contextlib
import dataclasses
import json
import logging
import re
import secrets
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

PAUSE_MODES = ("in_place", "retract")

_GPU_FAMILY_RE = re.compile(
    r"\b(GB300|GB200|B300|B200|B100|H200|H100|A100|A10G|A10|L40S|L40|L4|T4|V100)\b",
    re.IGNORECASE,
)
_A100_MEM_RE = re.compile(r"\b(40|80)GB\b", re.IGNORECASE)


class SGLangError(RuntimeError):
    """Non-2xx or unsuccessful reply from an SGLang HTTP endpoint, carrying the HTTP status when known."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class GpuOverride:
    """Per-GPU adjustments applied at engine startup based on the scheduled GPU."""

    args: dict[str, str | bool | None] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    checkpoint: str | None = None


def normalize_gpu_name(gpu_name: str) -> str:
    """Normalizes an `nvidia-smi` GPU name (e.g. `'NVIDIA B300 SXM6 AC'`) to its family (`'B300'`)."""
    cleaned = gpu_name.strip()
    if match := _GPU_FAMILY_RE.search(cleaned):
        return match.group(1).upper()
    stripped = re.sub(r"^(?:NVIDIA|TESLA)\s+", "", cleaned, flags=re.IGNORECASE)
    return (stripped.split()[0] if stripped else cleaned).upper()


def _merge_server_args(
    server_args: dict[str, str],
    overrides: dict[str, str | bool | None],
) -> dict[str, str]:
    """Merges flag overrides into `server_args`, handling both `--flag val` and `--flag=val`."""
    merged = dict(server_args)
    for raw_key, value in overrides.items():
        if "=" in raw_key:
            flag, eq_val = raw_key.split("=", 1)
        else:
            flag, eq_val = raw_key, None
        for existing in [k for k in merged if k == flag or k.startswith(f"{flag}=")]:
            del merged[existing]
        if value is None or value is False:
            continue
        if value is True:
            merged[flag] = "" if eq_val is None else eq_val
        elif isinstance(value, str):
            merged[flag] = eq_val if eq_val is not None and value == "" else value
        else:
            raise TypeError(
                f"GpuOverride.args[{raw_key!r}] must be str, bool, or None, got {type(value).__name__}"
            )
    return merged


@dataclass(frozen=True)
class SGLangConfig:
    """How each engine runs SGLang."""

    server_args: dict[str, str]
    env: dict[str, str] = field(default_factory=dict)
    pause_mode: str = "in_place"
    gpu_overrides: dict[str, GpuOverride] = field(default_factory=dict)

    def __post_init__(self):
        if self.pause_mode not in PAUSE_MODES:
            raise ValueError(
                f"pause mode {self.pause_mode!r} is not one of {PAUSE_MODES}"
            )
        seen: dict[str, str] = {}
        for key, override in self.gpu_overrides.items():
            if not isinstance(key, str) or not key.strip():
                raise ValueError(
                    f"gpu_overrides key must be a non-blank string, got {key!r}"
                )
            if not isinstance(override, GpuOverride):
                raise TypeError(
                    f"gpu_overrides[{key!r}] must be GpuOverride, got {type(override).__name__}"
                )
            norm = key.strip().lower()
            if norm in seen:
                raise ValueError(
                    f"duplicate case-insensitive gpu_overrides keys {seen[norm]!r} and {key!r}"
                )
            seen[norm] = key

    @property
    def dp_ranks(self) -> int:
        """The engine's DP ranks as SGLang counts them: replicas times attention-DP groups."""
        return self._replicas * self._attention_groups

    @property
    def attention_dp(self) -> bool:
        """Whether SGLang runs attention DP, as Miles decides it."""
        return self._attention_groups > 1 or (
            "--enable-dp-attention" in self.server_args and self._replicas > 1
        )

    @property
    def _replicas(self) -> int:
        args = self.server_args
        return int(args.get("--dp-size", args.get("--data-parallel-size", "1")))

    @property
    def _attention_groups(self) -> int:
        args = self.server_args
        return int(
            args.get("--attn-dp-size", args.get("--attention-data-parallel-size", "1"))
        )


def resolve_for_gpu(
    config: SGLangConfig,
    checkpoint: str,
    gpu_name: str,
    gpu_count: int,
) -> tuple[SGLangConfig, str]:
    """Resolves `config` and `checkpoint` for a container's scheduled GPU.

    Lookup order in `config.gpu_overrides` (all case-insensitive):
    1. Exact raw `gpu_name` (e.g. `"NVIDIA B300 SXM6 AC"`)
    2. `f"{family}:{gpu_count}"` (e.g. `"B300:4"`)
    3. `family` (e.g. `"B300"`)
    """
    if not config.gpu_overrides:
        return config, checkpoint
    by_key = {k.strip().lower(): v for k, v in config.gpu_overrides.items()}
    raw = gpu_name.strip().lower()
    family = normalize_gpu_name(gpu_name).lower()
    candidates = [raw]
    if family == "a100" and (mem := _A100_MEM_RE.search(gpu_name)):
        variant = f"a100-{mem.group(1)}gb"
        candidates.extend((f"{variant}:{gpu_count}", variant))
    candidates.extend((f"{family}:{gpu_count}", family))

    override = None
    for candidate in candidates:
        if candidate in by_key:
            override = by_key[candidate]
            break
    if override is None:
        return config, checkpoint
    resolved_config = dataclasses.replace(
        config,
        server_args=_merge_server_args(config.server_args, override.args),
        env={**config.env, **override.env},
    )
    resolved_checkpoint = (
        override.checkpoint if override.checkpoint is not None else checkpoint
    )
    return resolved_config, resolved_checkpoint


class _Receiver:
    """Adapter exposing SGLang's local admin POST endpoint to Miles' async gpu-delta client."""

    def __init__(self, sglang: "SGLang"):
        self.sglang = sglang

    async def _make_request(self, endpoint: str, payload: dict) -> dict:
        return await asyncio.to_thread(self.sglang._post, f"/{endpoint}", payload)


class SGLang:
    """Serves a checkpoint; admin endpoints require a per-container key held only here."""

    def __init__(
        self,
        checkpoint: str,
        version: int,
        port: int,
        config: SGLangConfig,
        startup_timeout: int,
        engine_id: str,
    ):
        self.version, self.config, self.engine_id = version, config, engine_id
        self.admin_key = secrets.token_urlsafe(32)
        self._multi_lora_warmup_lock = threading.Lock()
        self._multi_lora_warmed = False
        from autoinference_utils.endpoint import SGLangEndpoint

        self.endpoint = SGLangEndpoint(
            model_path=checkpoint,
            worker_port=port,
            extra_server_args={
                # Match Miles' tokenizer backend default; autoinference-utils would choose fastokens.
                "--tokenizer-backend": "huggingface",
                **config.server_args,
                "--weight-version": str(version),
                "--admin-api-key": self.admin_key,
            },
            health_timeout=startup_timeout,
            log_requests_level=-1,
            watch=False,
        )
        # Compress replies since egress is billed per byte; config.env can override.
        extra_env = {"SGLANG_ENABLE_RESPONSE_COMPRESSION": "1"}
        if "--enable-lora" in config.server_args:
            # Health-check generation runs a base-model request that can evict a resident LoRA slot.
            extra_env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "0"
        self.endpoint.extra_env = {**extra_env, **config.env}

    def start(self) -> None:
        self.endpoint.start()

    def warm_up(self) -> None:
        """Triggers lazy kernel compilation before the engine opens to rollout traffic."""
        body = {
            "text": ["Hello"] * 16,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": 16},
        }
        self._post("/generate", body)

    def _warm_up_lora(self, lora_name: str) -> None:
        """Triggers lazy Triton LoRA kernel compilation once after the engine's first LoRA sync."""
        body = {
            "text": ["Hello"] * 16,
            "lora_path": lora_name,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": 16},
        }
        self._post("/generate", body)

    def watch(self) -> None:
        """Ends the container if SGLang exits or fails health checks for 60 s."""
        self.endpoint.watch(failure_timeout=60)

    def sync(self, versions: Path, publication: dict, version: int) -> dict:
        """Applies `publication` under `versions` (LoRA adapter or gpu-delta chain) and labels `version`."""
        if publication.get("kind") == "lora":
            lora_path = str(versions / publication["path"])
            first_load = self.version < 0
            t0 = time.monotonic()
            reply = self._post(
                "/update_lora_adapter",
                {
                    "lora_name": publication["lora_name"],
                    "lora_path": lora_path,
                    "weight_version": str(version),
                    "pause_mode": self.config.pause_mode,
                    "pinned": self.config.attention_dp,
                },
            )
            update_lora_s = time.monotonic() - t0
            if first_load:
                self._warm_up_lora(publication["lora_name"])
            self.version = version
            return {
                "kind": "lora",
                "update_lora_s": update_lora_s,
                **(reply.get("timings") or {}),
            }

        from miles_gpu_delta.trainer.session import (
            activate_engine,
            committed_endpoint,
            publication_chain,
        )

        info = self._post("/get_gpu_delta_info", {"engine_id": self.engine_id})
        participants = [row["identity"] for row in info["participants"]]
        committed = committed_endpoint(info, participants, publication["plan_digest"])
        chain = publication_chain(versions, publication, committed)
        if not chain:
            raise RuntimeError(f"weights are already at {committed}")
        receiver = _Receiver(self)
        reply = None
        for index, step in enumerate(chain):
            label = str(version) if index == len(chain) - 1 else None
            reply = asyncio.run(
                activate_engine(
                    receiver,
                    step,
                    participants,
                    uuid.uuid4().hex,
                    label,
                    None,
                    pause_mode=self.config.pause_mode,
                )
            )
        self.version = version
        return {"publications": len(chain), **reply["timings"]}

    def _max_device_loras(self) -> int:
        raw = self.config.server_args.get("--max-device-loras")
        if raw is None:
            raw = self.config.server_args.get("--max-loras-per-batch")
        if raw is None:
            return 1
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 1

    def _warm_up_multi_lora(self, lora_name: str, lora_path: str) -> None:
        """Triggers lazy multi-LoRA mixed-batch (num_loras=2) Triton JIT once per engine."""
        if self._multi_lora_warmed or self._max_device_loras() < 2:
            return
        with self._multi_lora_warmup_lock:
            if self._multi_lora_warmed:
                return
            self._multi_lora_warmed = True
        alias = "__stitch_jit_warmup__"
        alias_loaded = False
        try:
            self._post(
                "/load_lora_adapter",
                {"lora_name": alias, "lora_path": lora_path},
            )
            alias_loaded = True
            self._post(
                "/generate",
                {
                    "text": ["Hello", "Hello"],
                    "lora_path": [lora_name, alias],
                    "sampling_params": {"temperature": 1.0, "max_new_tokens": 4},
                },
            )
        except Exception:
            logger.warning("multi-LoRA JIT warmup skipped", exc_info=True)
        finally:
            if alias_loaded:
                with contextlib.suppress(Exception):
                    self._post("/unload_lora_adapter", {"lora_name": alias})

    def update_lora(self, lora_name: str, lora_path: str, weight_version: str) -> dict:
        """Applies or re-points one multi-LoRA adapter in place via /update_lora_adapter."""
        reply = self._post(
            "/update_lora_adapter",
            {
                "lora_name": lora_name,
                "lora_path": lora_path,
                "weight_version": weight_version,
                "pause_mode": self.config.pause_mode,
                "pinned": False,
            },
        )
        self._warm_up_multi_lora(lora_name, lora_path)
        return reply

    def unload_lora(self, lora_name: str) -> dict:
        """Removes one multi-LoRA adapter from the engine catalog and GPU slots."""
        return self._post("/unload_lora_adapter", {"lora_name": lora_name})

    def load(self) -> dict:
        """Requests running and queued over the ranks, and slots: below --max-running-requests when memory caps them."""
        loads = json.loads(self._get("/v1/loads?include=core"))["loads"]
        return {
            "running": sum(load["num_running_reqs"] for load in loads),
            "queued": sum(load["num_waiting_reqs"] for load in loads),
            "slots": sum(load["max_running_requests"] for load in loads),
        }

    def busy(self) -> bool:
        """Whether any DP rank currently has running or waiting requests."""
        loads = json.loads(self._get("/v1/loads?include=core"))["loads"]
        return any(
            load["num_running_reqs"] > 0 or load["num_waiting_reqs"] > 0
            for load in loads
        )

    def abort_all(self) -> None:
        """Ends every request in flight with finish_reason abort."""
        self._post("/abort_request", {"abort_all": True}, timeout=60)

    def stop(self) -> None:
        """Lets in-flight requests finish, then stops SGLang."""
        self.endpoint.stop()

    def _get(self, path: str) -> str:
        with urllib.request.urlopen(
            f"{self.endpoint.base_url}{path}", timeout=30
        ) as reply:
            return reply.read().decode()

    def _post(self, path: str, body: dict, timeout: float | None = None) -> dict:
        request = urllib.request.Request(
            f"{self.endpoint.base_url}{path}",
            data=json.dumps(body).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.admin_key}",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                data = reply.read()
        except urllib.error.HTTPError as error:
            raise SGLangError(
                f"SGLang {path}: HTTP {error.code} {error.read().decode()[:2000]}",
                status=error.code,
            ) from None
        result = json.loads(data) if data.startswith((b"{", b"[")) else {}
        if isinstance(result, dict) and result.get("success") is False:
            raise SGLangError(f"SGLang {path}: {result.get('message')}")
        return result
