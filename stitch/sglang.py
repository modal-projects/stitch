"""SGLang as Stitch's engine: one server in this container, synced through Miles gpu-delta."""

import asyncio
import json
import secrets
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path

PAUSE_MODES = ("in_place", "retract")


class SGLangError(RuntimeError):
    """Non-2xx or unsuccessful reply from an SGLang HTTP endpoint, carrying the HTTP status when known."""

    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class SGLangConfig:
    """How each engine runs SGLang."""

    server_args: dict[str, str]
    env: dict[str, str] = field(default_factory=dict)
    pause_mode: str = "in_place"

    def __post_init__(self):
        if self.pause_mode not in PAUSE_MODES:
            raise ValueError(
                f"pause mode {self.pause_mode!r} is not one of {PAUSE_MODES}"
            )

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

        from miles.backends.training_utils.weight_update.protocols.gpu_delta.session import (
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

    def update_lora(self, lora_name: str, lora_path: str, weight_version: str) -> dict:
        """Applies or re-points one multi-LoRA adapter in place via /update_lora_adapter."""
        return self._post(
            "/update_lora_adapter",
            {
                "lora_name": lora_name,
                "lora_path": lora_path,
                "weight_version": weight_version,
                "pause_mode": self.config.pause_mode,
                "pinned": False,
            },
        )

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
