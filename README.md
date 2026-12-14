# Stitch

Autoscaled inference and rollout pools on Modal that follow one or more trainers over **Modal Volume v2**—no cross-datacenter RDMA, zero container-to-container egress, `in_place` or `retract` weight updates, trainer-paced autoscaling, and GPU fallback.

## Serving Modes

| Mode | Weight Transport | Best For |
| --- | --- | --- |
| **FFT (`gpu-delta`)** | Lossless delta chains over Volume v2 (fused XOR + Zstd) | Full-weight RL (Miles / Dojo) or `--lora-merge-for-rollout` (`in_place` or `retract`) |
| **Single-LoRA (`disk-lora`)** | Self-contained PEFT/BPXZ adapter versions committed on Volume v2 (`commit_versions`, or `upload_versions` off-Modal) | Single-trainer native LoRA RL (supports attention DP, `in_place` or `retract`) |
| **Multi-LoRA (`adapters`)** | Unified pool supporting **inflight** (`lora_name` + `weight_version`, ms in-place updates & KV reuse) and **snapshot** (`lora_name=None`, immutable lazy-loaded paths) simultaneously | Shared multi-tenant pools: mix active RL tenants (inflight) with frozen eval/rollback checkpoints (snapshot) on one pool, with per-tenant `422` isolation |

---

## Setup & Auth

### 1. Install & Modal CLI
```bash
uv add "stitch @ git+https://github.com/modal-projects/stitch@v0.1.1"
modal setup
```

### 2. Create a Modal Volume v2
Stitch requires **Volume v2** (`--version=2`) for fast fan-out reads and zero egress:
```bash
modal volume create --version=2 stitch-versions-v2
# Optional: separate volume for multi-LoRA pools
modal volume create --version=2 stitch-adapters-v2
```

### 3. Create a Modal Proxy Auth Token
Every Stitch Control and Inference endpoint is protected by **Modal Proxy Auth** (separate from your regular Modal API token):
1. Create a proxy auth token via the Modal CLI (or in the dashboard under **Settings → Proxy Auth Tokens**):
   ```bash
   modal workspace proxy-tokens create --name stitch
   # If workspace RBAC is enabled, allow the token for your Modal environment:
   # modal workspace proxy-tokens allow <wk-...> <environment>
   ```
2. Export it where your trainer or client runs:
   ```bash
   # Used by StitchClient and `stitch` CLI (`MODAL_PROXY_TOKEN_ID` / `MODAL_PROXY_TOKEN_SECRET` also work)
   export MODAL_PROXY_TOKEN="wk-....ws-..."

   # Used by Miles (`wk-<id>.ws-<secret>` or `wk-<id>:ws-<secret>` both work)
   export MILES_ROLLOUT_EXTERNAL_API_KEY="$MODAL_PROXY_TOKEN"
   ```
3. Quick sanity check once a run is deployed:
   ```bash
   curl -H "Authorization: Bearer $MODAL_PROXY_TOKEN" \
        https://<your-stitch-control-url>/info
   ```

> **Pinned engine/trainer branches:** `v0.1.1` pairs with `modal-projects/sglang@stitch` and `modal-projects/miles@stitch` on top of `radixark/miles:dev-202612130946` (with `nvidia-libnvcomp-cu13==6.0.0.12` installed on trainer and engine images for `gpu-delta`).

---

## 1. Use with External Miles

Use this path when your Miles trainer runs outside Modal (Nebius, AWS, CoreWeave, Slurm) or on a separate Modal Cluster.

### Step 1: Launch the Stitch rollout pool on Modal
```python
from stitch import GpuOverride, PoolConfig, RunConfig, SGLangConfig, create_run

run = create_run(
    RunConfig(
        run_id="qwen36-rl-01",
        image="radixark/miles:dev-202612130946",  # or your Modal image ID (`im-...`) with sglang:stitch
        volumes={
            "/checkpoints": "miles-checkpoints",
            "/versions": "stitch-versions-v2",
        },
        checkpoint="/checkpoints/qwen3-6-35b-a3b-release-nvfp4-miles",
        versions="/versions/qwen36-rl-01",
        engine=SGLangConfig(
            pause_mode="in_place",  # or "retract"
            server_args={"--tp-size": "1", "--mem-fraction-static": "0.85"},
            gpu_overrides={
                "B300:1": GpuOverride(args={"--mem-fraction-static": "0.90"}),
                "H200": GpuOverride(checkpoint="/checkpoints/qwen3-6-35b-a3b-release-bf16"),
            },
        ),
        pool=PoolConfig(
            gpu=["B300:1", "B200:1", "H200:1"],
            min_containers=1,
            max_containers=8,
            autoscale=True,  # paces pool size to trainer step rate; scales to 0 when idle
            secrets=["hf-token"],
        ),
    )
)
print("control url:", run.url)
```

`CompileCache` is enabled by default (`compile_cache="stitch-compile-cache"`) to persist compiler caches across cold boots.

### Step 2: Point Miles at the Stitch pool

Pass the single `run.url` to Miles via `--rollout-external-url` (Miles discovers the inference pool URL automatically via `GET /info`):

- **On-Modal trainer mounting `stitch-versions-v2` at `/versions` (recommended for both FFT `gpu-delta` and `disk-lora` — 3–5× faster than `batch_upload`):**
  Point `--update-weight-disk-dir /versions/qwen36-rl-01` and use `--custom-update-weight-post-write-path stitch.trainer.commit_versions` so `LOCAL_RANK 0` commits directly on the mounted Volume.
- **Off-Modal trainer (no mounted Volume)** — stages locally and pushes to Volume v2 via `batch_upload`:
  ```bash
  export MODAL_TOKEN_ID="ak-..."                 # Modal API auth for Volume upload (or run `modal setup`)
  export MODAL_TOKEN_SECRET="as-..."
  export MILES_ROLLOUT_EXTERNAL_API_KEY="wk-....ws-..."
  export STITCH_VERSIONS_VOLUME="stitch-versions-v2"
  export STITCH_VERSIONS_PREFIX="qwen36-rl-01"

  # Add to your Miles launch flags:
  --rollout-external-url "$STITCH_CONTROL_URL" \
  --update-weight-transfer-mode gpu-delta \              # or `disk-lora` for native unmerged LoRA
  --update-weight-disk-dir /tmp/stitch-versions \
  --custom-update-weight-post-write-path stitch.trainer.upload_versions
  ```

---

## 2. Use with Modal Dojo

In `modal-dojo`, disaggregated Stitch rollouts are built into `MilesRecipe`:

1. Configure proxy auth once via `modal-dojo set-proxy-auth` (stored in `~/.modal-dojo.toml`), or export `MODAL_PROXY_TOKEN` / `MILES_ROLLOUT_EXTERNAL_API_KEY` (`wk-<id>.ws-<secret>`).
2. Set `colocate = False` and `stitch = True` on your recipe (see `Qwen3_8_27B_Miles_LoRA_Recipe` in `modal-dojo`):
   ```python
   class MyRecipe(MilesRecipe):
       colocate: bool = False
       stitch: bool = True
       rollout_num_gpus: int | None = 8
       rollout_num_gpus_per_engine: int = 4
       # Optional:
       # stitch_autoscale: bool = True
       # stitch_max_engines: int = 8
   ```
Dojo automatically creates Volume v2 mounts, reuses the trainer's built `MODAL_IMAGE_ID` without rebuilding, picks `disk-lora` vs. `gpu-delta`, and tears down the companion Stitch app when the run closes.

---

## 3. Multi-LoRA & Custom Integrators

A single `kind="adapters"` pool serves **inflight** adapters (live logical LoRA names updated in place via `/update_lora_adapter`) and **snapshot** adapters (immutable paths staged onto local disk with zero SGLang RPC and loaded lazily via `lora_backfill_paths`) simultaneously:

```python
from stitch import PoolConfig, RunConfig, SGLangConfig, StitchClient, create_run, stage_adapter_dir

run = create_run(
    RunConfig(
        run_id="multi-lora-pool-01",
        image="radixark/miles:dev-202612130946",
        volumes={"/checkpoints": "miles-checkpoints", "/versions": "stitch-versions-v2", "/adapters": "stitch-adapters-v2"},
        checkpoint="/checkpoints/qwen3-6-35b-a3b-release-bf16",
        versions="/versions/multi-lora-pool-01",
        adapters="/adapters/multi-lora-pool-01",
        engine=SGLangConfig(server_args={"--tp-size": "1", "--enable-lora": "", "--max-loras-per-batch": "8", "--max-lora-rank": "32"}),
        pool=PoolConfig(gpu=["B200:1", "H200:1"], min_containers=2),
    )
)

client = StitchClient(run.url)
start_id = client.start(-1, kind="adapters")["start_id"]  # idempotent across trainers; 409 on conflict

# Inflight update: stages physical dir and calls SGLang /update_lora_adapter (HTTP 422 isolates bad adapters)
rel_path = stage_adapter_dir("/adapters/multi-lora-pool-01", "tenant-a", version=1, source_dir="/tmp/peft_export", commit_volume="stitch-adapters-v2")
client.publish_adapter(path=rel_path, lora_name="tenant-a@@inflight", weight_version="1", start=-1, start_id=start_id)

# Snapshot stage on the same pool (lora_name=None): stages physical dir locally with zero SGLang RPC
snap_path = stage_adapter_dir("/adapters/multi-lora-pool-01", "tenant-b", version=1, source_dir="/tmp/peft_snap", commit_volume="stitch-adapters-v2")
client.publish_adapter(path=snap_path, start=-1, start_id=start_id)
```

> Multi-LoRA pools disallow attention DP (`--dp-size > 1` with attention DP) because adapters are pinned under attention DP. For the full HTTP Control API, error codes, and Volume v2 adapter directory layout, see [docs/REFERENCE.md](docs/REFERENCE.md).

---

## CLI

```bash
stitch status qwen36-rl-01           # show mode, head, serving engines, and GPUs (--json supported)
stitch stop qwen36-rl-01             # stop Modal app stitch-qwen36-rl-01 and clear state (--keep-state to keep)
```

## Development

```bash
uv run --frozen pytest tests/stitch/
uv run --frozen ruff check stitch/ tests/
```
