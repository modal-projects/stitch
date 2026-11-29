# Stitch

Autoscaled SGLang inference pools on Modal that follow a Miles trainer's weight updates through lossless `gpu-delta` publications.

## Architecture

- **`stitch/control.py`** — Pure-Python `ControlService` state machine (trainer `/start`, `/versions` barrier, `/status` recovery; engine `open`, `next`, `served`, `fail`, `leave`; busy-aware `is_idle()`).
- **`stitch/engine.py`** — Generic `Engine` protocol, `ControlClient`, and `EngineContainer` lifecycle (`start → warm_up → open → watch → listen/follow`). Treats publications as opaque dicts.
- **`stitch/sglang.py`** — `SGLang` implementation of `Engine`, delegating `gpu-delta` chain walks and activation to Miles (`committed_endpoint`, `publication_chain`, `activate_engine`).
- **`stitch/run.py` / `stitch/app.py`** — `RunConfig` / `PoolConfig` and Modal deployment (`Control` + `EnginePool` with KV-aware DP routing and overlay-keyed `CompileCache`).
- **`stitch/trainer.py`** — `commit_versions` post-write hook committing `STITCH_VERSIONS_VOLUME` once per trainer node.

## Pile 1 Support Matrix (FFT `gpu-delta` + Merged LoRA)

| Model | Serving format | Supported | Notes |
|---|---|---|---|
| Qwen3.6-35B-A3B | NVFP4, BF16 | Yes | Full model + external DFlash2 drafter |
| Qwen3.8-27B | BF16 | Yes | Dense full model |
| GLM-5.3-Flash | NVFP4 | Yes | FFT + `--lora-merge-for-rollout` |
| DeepSeek-V4.1 | NVFP4 | Yes | Pass `--no-enable-decoder-swa-bounded-replay` on engines |
| Muse Spark | BF16 | Yes | FFT + `--lora-merge-for-rollout`; `--language-model-only` |
| FP8 FFT | FP8 | No | Deferred (Hopper block-FP8 format not supported by `gpu-delta`) |

## Tests

```bash
uv run pytest tests/stitch
```
