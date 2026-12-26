# Stitch Trainer Integration Guide

Stitch is trainer-agnostic: any PyTorch trainer (Loom, Miles, veRL, TorchTitan, or a custom loop) can publish weights to a Stitch inference pool without copying or changing SGLang or Stitch internals.

All three high-level sync classes share the same bucketed streaming shape:

```python
with sync.publish(version) as pub:
    for bucket in iter_owned_buckets():
        pub.submit_bucket(bucket)
```

Each rank emits **only the canonical HuggingFace tensors it owns** (e.g., `1/DP` of dense FSDP/ZeRO parameters, and local experts only with zero EP `all_gather`). Stitch handles compression, Volume v2 commit or off-Modal `batch_upload`, multi-node synchronization, and the rollout barrier.

## 1. Full-Weight Training (`GpuDeltaSync`)

Full-weight sync uses `miles-gpu-delta` (`GpuDeltaPublisher`): SWAR Triton XOR/zero-count, GAP-Zstd compression, 3-stage 256 MiB host streaming, and NUMA-parallel SHA-256.

```python
from stitch import GpuDeltaSync

sync = GpuDeltaSync(
    control_url=os.environ["STITCH_CONTROL_URL"],
    hf_checkpoint="/checkpoints/Muse-Glimmer-1.5-30B",
    versions_dir="/versions/run-1",          # mounted Modal Volume v2, or local scratch if off-Modal
    versions_volume="stitch-versions",
    versions_prefix="run-1",                 # remote path under the Volume when using batch_upload
    process_group=gloo_pg,                   # None for single-GPU
)

inference_url = sync.start(iter_owned_buckets, version=0)

for step in range(1, num_steps + 1):
    train_step()
    with sync.publish(step) as pub:
        for bucket in iter_owned_buckets():
            pub.submit_bucket(bucket)
```

Single-GPU HuggingFace `nn.Module` trainers can use the 1-line helper:

```python
sync.publish_module(step, model)
```

**Ownership contract:**
- Tensor names and shapes must match the canonical HuggingFace checkpoint (`sync.plan`). For MoE models with stacked 3D routed experts (Qwen3.5-MoE, Qwen4-MoE), `miles-gpu-delta` expands stacked experts into per-expert names (`...experts.{e}.{gate,up,down}_proj.weight`) so each EP rank emits only its local experts with zero EP `all_gather`.
- Every tensor in `sync.plan` must be emitted by **exactly one** rank per step.
- The rolling baseline advances **only after** Stitch's `/versions` barrier returns `200 OK`; if publishing fails, the previous baseline remains intact.

## 2. Single-LoRA Training (`LoraSync`)

`LoraSync` stages GPU tensors through a reusable `PinnedStagingBuffer`, writes rank-sharded PEFT adapters via zero-copy `writev`, and compresses consecutive steps with `BPXZ0002` (byte-plane zigzag delta + Zstd, with automatic keyframe fallback):

```python
from stitch import LoraSync

sync = LoraSync(
    control_url=os.environ["STITCH_CONTROL_URL"],
    versions_dir="/versions/run-lora",
    versions_volume="stitch-versions",
    codec="bpxz",          # or "safetensors"
    process_group=gloo_pg,
)
inference_url = sync.start(version=0)

with sync.publish(step, adapter_config=peft_config) as pub:
    for bucket in iter_owned_lora_buckets():
        pub.submit_bucket(bucket)
```

## 3. Multi-LoRA / Multi-Tenant Serving (`MultiLoraSync`)

Deploy the Stitch pool with `RunConfig(adapters="/adapters/run-1", versions=None, ...)` (no `versions` Volume required for adapters-only runs), then publish or withdraw adapters independently:

```python
from stitch import MultiLoraSync

sync = MultiLoraSync(
    control_url=os.environ["STITCH_CONTROL_URL"],
    adapters_dir="/adapters/run-1",
    adapters_volume="stitch-adapters",
    codec="bpxz",
    process_group=gloo_pg,
)
inference_url = sync.start()

with sync.publish_adapter(
    "tenant-a",
    step,
    adapter_config=peft_config,
    lora_name="tenant-a@@inflight",
) as pub:
    for bucket in iter_owned_lora_buckets("tenant-a"):
        pub.submit_bucket(bucket)

# Immutable snapshot (staged on engines with zero SGLang RPC):
with sync.publish_adapter("tenant-a", step, adapter_config=peft_config, snapshot=True) as pub:
    ...

sync.withdraw_adapter("tenant-a", lora_name="tenant-a@@inflight")
```

## 4. On-Modal vs. Off-Modal Trainers

- **On-Modal trainer** (Modal Volume v2 mounted at `versions_dir` / `adapters_dir`): `upload_mode="auto"` detects the mounted Volume and runs `modal.Volume.commit()` on `LOCAL_RANK == 0` of each node, followed by a `dist.barrier()` before rank 0 notifies Control.
  - **Tip for large (>4 GiB) FFT payloads:** Writing to local NVMe (e.g. `versions_dir="/tmp/stitch-versions"`) with `upload_mode="batch_upload"` and `versions_prefix="<run-rel>"` uploads shards in parallel over gRPC instead of flushing sequentially through FUSE `commit()`, cutting multi-GB FFT sync latency substantially.
- **Off-Modal trainer** (AWS, CoreWeave, SLURM, GCP, etc.): `upload_mode="auto"` detects a regular local directory and uploads each version directory via Modal's `batch_upload(force=True)` using `versions_prefix` / `adapters_prefix`. Set `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` for Volume uploads and `MODAL_PROXY_TOKEN` (or `MODAL_PROXY_TOKEN_ID` + `MODAL_PROXY_TOKEN_SECRET`) for Control API auth.

## 5. Rollout Requests & TITO

Point your rollout client at `sync.inference_url`:
- **Token-In Token-Out (TITO):** Call SGLang's `/generate` with `input_ids` and `return_logprob=True` to receive exact sampled `output_ids` and per-token rollout logprobs without re-tokenization drift.
- **OpenAI API:** `/v1/chat/completions` is exposed at the same `inference_url` (use `model="<lora_name>"` in multi-LoRA mode).
- **Autoscaler feedback:** Call `sync.report_steps(seconds, waited, consumed)` after each optimizer step and `sync.report_load(produced, held=..., lifetime=...)` from the rollout controller when `PoolConfig(autoscale=True)` is enabled.
