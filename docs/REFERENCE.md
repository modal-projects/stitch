# Stitch Reference

Detailed HTTP Control API, Volume v2 adapter layout, and module architecture for Stitch `v0.2.0`.

## HTTP Control API

All Control API endpoints require Modal Proxy Auth (`Modal-Key` + `Modal-Secret` or `Authorization: Bearer <id>.<secret>`). `StitchClient` reads `MODAL_PROXY_TOKEN`, `MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET`, `MODAL_KEY` / `MODAL_SECRET`, or `MILES_ROLLOUT_EXTERNAL_API_KEY` (`id.secret` or `id:secret`) automatically when not passed explicitly.

| Route | `StitchClient` Method | Request Body / Params | Response / Errors |
| --- | --- | --- | --- |
| `GET /info` | `client.info()` | — | `{"inference_url": "...", "capabilities": {"gpu_delta", "lora", "adapters", "lora_codecs"}}` |
| `GET /status` | `client.status(...)` | optional `start`, `start_id`, `head`, `publication` | `head`, `adapters_active`, `adapters_seq`, `inflight_adapters`, `serving`, `catching_up`, `gpus`, `engines`, optional `solver` |
| `POST /start` | `client.start(...)` | `{"version": int, "publication": dict?}` | `{"inference_url", "start_id", ...status}`; `409` on kind/version conflict |
| `POST /versions` | `client.publish_version(...)` | `{"version", "base_version", "start", "start_id", "publication"?}` | Barrier stats per engine; `409` wrong start/base, `422` all engines failed |
| `POST /adapters` | `client.publish_adapter(...)` / `withdraw_adapter(...)` | `{"path", "lora_name", "weight_version", "withdrawn", "start", "start_id"}` | `{"seq", "path", "lora_name", "weight_version", "withdrawn", "seconds", "engines"}`; `409` conflict/invalid args, `422` adapter rejected |
| `POST /steps` | `client.report_steps(...)` | `{"seconds", "waited", "consumed"}` | `{}` (feeds trainer-paced elastic autoscaler) |
| `POST /load` | `client.report_load(...)` | optional `{"produced", "held", "lifetime"}` | `{"capacity", "running", "queued"}` |

## Volume v2 Adapter Directory Layout

`stage_adapter_dir` writes adapters into the exact Modal Volume v2 layout expected by `AdapterStage`:

```text
<adapters_root>/
  <adapter_id>/
    sampler_weights/
      # Immutable physical version directories (stage_adapter_dir writes .v{version:06d}-{tag})
      .v000001-9f8e7d6c/
        adapter_config.json
        adapter_model.safetensors
      .v000002-a1b2c3d4/
        adapter_config.json
        adapter_model.safetensors

      # Optional snapshot symlinks (e.g. Miles checkpoint symlinks -> physical .<name>.<cid> dir)
      snap1 -> .snap1.c1a2b3
      .snap1.c1a2b3/
        adapter_config.json
        adapter_model.safetensors
```

Engines mount the adapters Volume privately (`/stitch-adapters`, read-only), resolve any symlink to its physical path under the Volume root, and copy staged directories onto local disk at `<config.adapters>/<rel_physical_dir>` so SGLang never holds Volume file descriptors open during `volume.reload()`. Inflight adapters (`lora_name` + `weight_version` set) are tracked in Control's persisted `inflight_adapters` map and applied via `/update_lora_adapter`; snapshots (`lora_name=None`) are staged locally with zero SGLang RPC.

## Codebase Layout

- **`stitch/control.py`** — Pure-Python `ControlService` state machine (trainer `/start`, `/versions` & `/adapters` barriers, `/status` with per-engine and GPU telemetry, busy-aware `is_idle()`).
- **`stitch/client.py`** — Stdlib HTTP `StitchClient` and typed exceptions (`StitchError`, `ModeConflictError`, `AdapterRejectedError`).
- **`stitch/engine.py`** — Generic `Engine` protocol, `AdapterStage` (Volume v2 -> local disk), `ControlClient`, and `EngineContainer` lifecycle.
- **`stitch/sglang.py`** — `SGLang` engine, `GpuOverride` / `resolve_for_gpu`, `gpu-delta` and LoRA sync integration.
- **`stitch/solver.py`** — Trainer-paced autoscaling solver (`/steps` + `/load` -> target `min_containers`).
- **`stitch/run.py` / `stitch/app.py`** — `RunConfig`, `PoolConfig`, `Run`, `create_run`, `stop_run`, Modal `Control` + `EnginePool` deployment, KV-aware routing, and `CompileCache`.
- **`stitch/sync.py`** — Trainer-agnostic high-level sync SDK (`GpuDeltaSync`, `LoraSync`, `MultiLoraSync`) with automatic Volume v2 `commit()` / off-Modal `batch_upload()` and multi-node barriers.
- **`stitch/lora.py`** — Reusable `PinnedStagingBuffer`, zero-copy `writev` safetensors writer, and `BPXZ0002` compressed keyframe + byte-plane delta codec (supporting `zstandard` and Python 3.14 `compression.zstd`).
- **`stitch/trainer.py`** — Volume primitives (`commit_volume`, `upload_dir`, `is_mounted_volume_path`, `stage_adapter_dir`) and Miles compat re-exports (`stitch/compat/miles.py`).
- **`stitch/cli.py`** — `stitch status` and `stitch stop` operator CLI.
