# Stitch Reference

Detailed HTTP Control API, Volume v2 adapter layout, and module architecture for Stitch `v0.1.0`.

## HTTP Control API

All Control API endpoints require Modal Proxy Auth (`Modal-Key` + `Modal-Secret` or `Authorization: Bearer <id>.<secret>`). `StitchClient` reads `MODAL_PROXY_TOKEN`, `MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET`, `MODAL_KEY` / `MODAL_SECRET`, or `MILES_ROLLOUT_EXTERNAL_API_KEY` (`id.secret` or `id:secret`) automatically when not passed explicitly.

| Route | `StitchClient` Method | Request Body / Params | Response / Errors |
| --- | --- | --- | --- |
| `GET /info` | `client.info()` | — | `{"inference_url": "..."}` |
| `GET /status` | `client.status(...)` | optional `start`, `start_id`, `head`, `publication` | `head`, `mode`, `adapters_mode`, `adapters_seq`, `serving`, `catching_up`, `gpus`, `engines`, optional `solver` |
| `POST /start` | `client.start(...)` | `{"version": int, "publication": dict?}` | `{"inference_url", "start_id", ...status}`; `409` on mode/kind/version conflict |
| `POST /versions` | `client.publish_version(...)` | `{"version", "base_version", "start", "start_id", "publication"?}` | Barrier stats per engine; `409` wrong start/base, `422` all engines failed |
| `POST /adapters` | `client.publish_adapter(...)` / `withdraw_adapter(...)` | `{"path", "mode", "withdrawn", "start", "start_id"}` | `{"seq", "path", "withdrawn", "seconds", "engines"}`; `409` conflict, `422` adapter rejected |
| `POST /steps` | `client.report_steps(...)` | `{"seconds", "waited", "consumed"}` | `{}` (feeds trainer-paced elastic autoscaler) |
| `POST /load` | `client.report_load(...)` | optional `{"produced", "held", "lifetime"}` | `{"capacity", "running", "queued"}` |

## Volume v2 Adapter Directory Layout

`stage_adapter_dir` writes adapters into the exact Modal Volume v2 layout expected by `AdapterStage`:

```text
<adapters_root>/
  <adapter_id>/
    sampler_weights/
      # mode="in_place" (mutable symlink -> immutable versioned dir)
      latest -> .v000002-a1b2c3d4
      .v000001-9f8e7d6c/
        adapter_config.json
        adapter_model.safetensors
        version.json            # {"version": 1, "adapter": "<adapter_id>"}
      .v000002-a1b2c3d4/
        adapter_config.json
        adapter_model.safetensors
        version.json            # {"version": 2, "adapter": "<adapter_id>"}

      # mode="snapshot" (immutable versioned dir per step)
      1/
        adapter_config.json
        adapter_model.safetensors
        version.json            # {"version": 1, "adapter": "<adapter_id>"}
```

Engines mount the adapters Volume privately (`/stitch-adapters`, read-only) and copy staged directories onto local disk at `config.adapters` so SGLang never holds Volume file descriptors open during `volume.reload()`.

## Codebase Layout

- **`stitch/control.py`** — Pure-Python `ControlService` state machine (trainer `/start`, `/versions` & `/adapters` barriers, `/status` with per-engine and GPU telemetry, busy-aware `is_idle()`).
- **`stitch/client.py`** — Stdlib HTTP `StitchClient` and typed exceptions (`StitchError`, `ModeConflictError`, `AdapterRejectedError`).
- **`stitch/engine.py`** — Generic `Engine` protocol, `AdapterStage` (Volume v2 -> local disk), `ControlClient`, and `EngineContainer` lifecycle.
- **`stitch/sglang.py`** — `SGLang` engine, `GpuOverride` / `resolve_for_gpu`, `gpu-delta` and LoRA sync integration.
- **`stitch/solver.py`** — Trainer-paced autoscaling solver (`/steps` + `/load` -> target `min_containers`).
- **`stitch/run.py` / `stitch/app.py`** — `RunConfig`, `PoolConfig`, `Run`, `create_run`, `stop_run`, Modal `Control` + `EnginePool` deployment, KV-aware routing, and `CompileCache`.
- **`stitch/trainer.py`** — `commit_versions`, `upload_versions`, `commit_adapters`, and `stage_adapter_dir`.
- **`stitch/cli.py`** — `stitch status` and `stitch stop` operator CLI.
