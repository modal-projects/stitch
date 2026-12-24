"""E2E model configs: checkpoints, Miles training args, and SGLang engine args."""

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Config:
    """One model's checkpoints, hardware layout, and train/serve launch flags."""

    gpu: str
    rollout_checkpoint: str
    trainer_checkpoint: str
    megatron_model_type: str
    train_args: str
    engine_args: str
    env: dict[str, str] = field(default_factory=dict)
    te_precision_config: str | None = None
    train_gpus: int = 4
    train_nodes: int = 1
    engine_gpus: int = 4
    # LoRA adapter served and synced by disk-lora; otherwise full weights by gpu-delta.
    served_lora: bool = False


GLM5_ENV = {
    "SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD": "0",
    "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": "large",
    "NVSHMEM_DISABLE_NCCL": "1",
}
_CUTEDSL_W4A16_ENV = {
    "SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16": "1",
    "SGLANG_FLASHINFER_MOE_FUSED_FINALIZE": "0",
}
NVFP4_ENV = _CUTEDSL_W4A16_ENV | {
    "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG": "1",
    "NVTE_NVFP4_DISABLE_2D_QUANTIZATION": "1",
    "NVTE_NVFP4_DISABLE_RHT": "1",
    "NVTE_NVFP4_DISABLE_STOCHASTIC_ROUNDING": "1",
    "NVTE_USE_FAST_MATH": "0",
    "NVTE_NVFP4_4OVER6": "all",
    "NVTE_NVFP4_4OVER6_E4M3_USE_256": "none",
    "NVTE_NVFP4_4OVER6_ERR_MODE": "MSE",
    "NVTE_NVFP4_4OVER6_ERR_USE_FAST_MATH": "1",
}
# Pure BF16 trainer; 4over6 on weights with E4M3 scales up to 256 matches V4.1 MXFP4 experts.
DSV41_NVFP4_ENV = _CUTEDSL_W4A16_ENV | {"NVTE_NVFP4_4OVER6": "weights"}
BF16_TRAINER_NVFP4_ENV = {
    k: v for k, v in NVFP4_ENV.items() if k != "OPEN_TRAINING_NVFP4_FAKE_QAT_FLAG"
}
# Online updates refuse the load-time mHC split, and the NVFP4 ignore list names unfused wq_a/wkv.
DSV41_ENV = {
    "SGLANG_OPT_DEEPGEMM_HC_PRENORM": "0",
    "SGLANG_OPT_FUSE_WQA_WKV": "0",
}
# Online updates refuse the TP-sharded K3 MoE front (it keeps a copy of router/latent rows),
# and KDA 1-token /health generation JIT-compiles per DP rank slower than the router's 5s timeout.
KIMI_K3_NVFP4_ENV = DSV41_NVFP4_ENV | {
    "SGLANG_K3_SHARDED_MOE": "0",
    "SGLANG_K3_AR_FUSION": "0",
    "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "0",
}
_KIMI_K3_SERVE = (
    "--trust-remote-code --mem-fraction-static 0.65 --max-running-requests 64 "
    "--max-mamba-cache-size 256 --cuda-graph-bs-decode 1 2 4 8 16 "
    "--disable-shared-experts-fusion "
)
KIMI_K3_NVFP4_ENGINE = (
    "--enable-dp-lm-head --quantization modelopt_fp4 --moe-runner-backend flashinfer_cutedsl "
    + _KIMI_K3_SERVE
)
_DSV41_FULL_PREFILL = "--no-enable-decoder-swa-bounded-replay "
DSV41_NVFP4_ENGINE = (
    "--enable-dp-lm-head --quantization modelopt_fp4 --moe-runner-backend flashinfer_cutedsl "
    "--dsv4-attn-backend flashmla " + _DSV41_FULL_PREFILL
)

# CPU-offload Adam for 4-GPU configs whose optimizer outgrows GPU memory.
_CPU_ADAM = "--optimizer-cpu-offload --overlap-cpu-optimizer-d2h-h2d "

_GLM5_TRAIN = (
    "--megatron-to-hf-mode raw --dsa-impl megatron --dsa-kernel-backend cudnn "
    "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 "
    "--context-parallel-size 4 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--use-dynamic-batch-size --max-tokens-per-gpu 2048 --data-pad-size-multiplier 1024 "
    "--log-probs-chunk-size 16384 "
    "--transformer-impl transformer_engine --bf16 --qkv-format thd "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 "
    "--use-precision-aware-optimizer "
    "--attention-softmax-in-fp32 --moe-router-use-torch-mm --attention-backend flash "
    "--cp-comm-type allgather --moe-enable-deepep --moe-token-dispatcher-type flex "
    + _CPU_ADAM
)
_TE_BF16 = (
    "configs:\n  bf16:\n    transformer_engine_config_type: TEQuantizationParams\n"
    "    training_recipe: {}\nmatchers:\n  default_bf16:\n    type: glob\n    enabled: true\n"
    '    pattern: "*"\n    config: bf16\n'
)
_GLM5_NVFP4_TRAIN = (
    "--no-gradient-accumulation-fusion --miles-dsa-topk-backend flashinfer "
    "--extra-high-precision-layers-hf .shared_experts. "
    "--extra-high-precision-layers-megatron .shared_experts.linear_fc1 .shared_experts.linear_fc2 "
)
_DSV41_TRAIN = (
    "--megatron-to-hf-mode raw --dsv4-impl miles --model-name deepseekv41 --qkv-format bshd "
    "--moe-router-freeze-gate --freeze-e-score-correction-bias "
    "--tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--micro-batch-size 1 --max-tokens-per-gpu 2048 "
    "--transformer-impl transformer_engine --bf16 "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 "
    "--grad-reduce-in-bf16 --moe-router-dtype fp32 "
)
_DSV41_STREAMED_ADAM = (
    "--stream-optimizer-state-to-disk --stream-optimizer-state-page-cache-mb 8192 "
)
_GLM53_FLASH_TRAIN = (
    "--megatron-to-hf-mode raw --model-name glm5_next --qkv-format thd "
    "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--micro-batch-size 1 --max-tokens-per-gpu 8192 "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 "
    "--accumulate-allreduce-grads-in-fp32 --use-precision-aware-optimizer " + _CPU_ADAM
)
_KIMI_K3_TRAIN = (
    "--megatron-to-hf-mode raw --model-name kimi_k3 "
    "--tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--use-dynamic-batch-size --max-tokens-per-gpu 512 --log-probs-chunk-size 512 "
    "--bf16 --attention-dropout 0.0 --hidden-dropout 0.0 "
    "--accumulate-allreduce-grads-in-fp32 --use-precision-aware-optimizer "
    "--use-distributed-optimizer --no-check-for-nan-in-loss-and-grad "
    "--extra-high-precision-layers-hf .shared_experts. "
    "--extra-high-precision-layers-megatron .shared_experts.linear_fc1 .shared_experts.linear_fc2 "
    + _CPU_ADAM
)


def dp_attention(gpus: int, experts: bool = True) -> str:
    """One engine over `gpus` GPUs with DP attention and optional EP."""
    sizes = f"--tp-size {gpus} --attn-dp-size {gpus} "
    return sizes + (f"--ep-size {gpus} --moe-a2a-backend none " if experts else "")


MUSE_SPARK_BF16_ENGINE = (
    dp_attention(8)
    + "--enable-dp-lm-head --dtype bfloat16 --kv-cache-dtype bfloat16 --language-model-only "
)

_GLM5_ENGINE = (
    "--moe-dense-tp-size 1 "
    "--enable-dp-lm-head --enable-fp32-lm-head --disable-shared-experts-fusion "
    "--attention-backend dsa --dsa-decode-backend flashmla_kv --dsa-prefill-backend flashmla_sparse "
    "--kv-cache-dtype fp8_e4m3 --page-size 64 "
    "--cuda-graph-max-bs-decode 256 --max-running-requests 512 --chunked-prefill-size 8192 "
    "--watchdog-timeout 3600 "
)
_GLM5_MTP = "--speculative-algorithm EAGLE --speculative-eagle-topk 1 "
GLM5_NVFP4_ENGINE = (
    _GLM5_ENGINE
    + "--moe-runner-backend flashinfer_cutedsl --dsa-topk-backend flashinfer "
    + _GLM5_MTP
    + "--speculative-num-steps 3 --speculative-num-draft-tokens 4 "
    "--speculative-moe-runner-backend triton --speculative-moe-a2a-backend none "
    "--speculative-draft-model-quantization unquant "
)
GLM53_FLASH_NVFP4_ENGINE = (
    "--enable-dp-lm-head --moe-runner-backend flashinfer_cutedsl "
    "--dsa-prefill-backend tilelang --dsa-decode-backend tilelang --kv-cache-dtype bfloat16 "
    "--chunked-prefill-size 8192 --disable-radix-cache "
    + _GLM5_MTP
    + "--speculative-num-steps 3 --speculative-num-draft-tokens 4 "
    "--speculative-moe-runner-backend triton --speculative-moe-a2a-backend none "
    "--speculative-draft-model-quantization unquant "
)

_QWEN3_6_NO_MTP_TRAIN = (
    "--megatron-to-hf-mode raw "
    "--tensor-model-parallel-size 1 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--use-dynamic-batch-size "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 "
    "--use-precision-aware-optimizer "
    "--attention-softmax-in-fp32 --attention-backend flash --moe-token-dispatcher-type flex "
)
_QWEN3_8_TRAIN = (
    "--megatron-to-hf-mode raw "
    "--tensor-model-parallel-size 4 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--use-dynamic-batch-size "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 "
    "--use-precision-aware-optimizer "
    "--attention-softmax-in-fp32 --attention-backend flash "
)
_QWEN3_6_NVFP4_TRAIN = (
    "--extra-high-precision-layers-hf .shared_expert. "
    "--extra-high-precision-layers-megatron .shared_experts.linear_fc1 .shared_experts.linear_fc2 "
)
_QWEN3_5_SERVE = (
    "--mem-fraction-static 0.7 --cuda-graph-max-bs-decode 256 --max-running-requests 256 "
    "--chunked-prefill-size 8192 --watchdog-timeout 3600 "
    "--mamba-radix-cache-strategy extra_buffer "
)
_QWEN3_5_ENGINE = (
    _QWEN3_5_SERVE
    + "--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 "
    "--speculative-num-draft-tokens 3 "
)
_QWEN3_6_NVFP4_ENGINE = (
    "--moe-runner-backend flashinfer_cutedsl "
    "--speculative-moe-runner-backend triton --speculative-moe-a2a-backend none "
)
_ONE_NODE = dict(train_gpus=8, engine_gpus=1)
_ONE_NODE_TOKENS = "--max-tokens-per-gpu 16384 "

_QWEN4_TRAIN = (
    "--megatron-to-hf-mode raw --model-name qwen4_exp --qkv-format thd "
    "--linear-attention-backend flashqla "
    "--custom-model-provider-path miles_plugins.models.qwen3_8_next.model_provider.get_qwen3_8_next_model_provider "
    "--tensor-model-parallel-size 1 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--micro-batch-size 1 --max-tokens-per-gpu 8192 "
    "--attention-dropout 0.0 --hidden-dropout 0.0 --attention-softmax-in-fp32 "
    "--accumulate-allreduce-grads-in-fp32 "
)
_QWEN4_SERVE = (
    "--trust-remote-code --tp-size 2 --ep-size 2 "
    "--linear-attn-prefill-backend flashinfer "
    "--chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.7 "
    "--watchdog-timeout 3600 "
)
_QWEN4_ENV = {
    "HF_MODULES_CACHE": "/tmp/hf_modules",
    "SGLANG_DISABLE_MULTIMEM_AG": "1",
    "TORCHINDUCTOR_COMPILE_THREADS": "1",
}

_MUSE_SPARK_TRAIN = (
    "--tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 "
    "--context-parallel-size 4 --cp-comm-type a2a --expert-model-parallel-size 4 "
    "--expert-tensor-parallel-size 1 --qkv-format thd --attention-backend flash "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--use-dynamic-batch-size --max-tokens-per-gpu 4096 --log-probs-chunk-size 4096 "
    "--use-distributed-optimizer "
)

_MUSE_GLIMMER_TRAIN = (
    "--tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 "
    "--context-parallel-size 1 --qkv-format thd --attention-backend flash "
    "--recompute-granularity full --recompute-method uniform --recompute-num-layers 1 "
    "--micro-batch-size 1 --max-tokens-per-gpu 8192 "
    "--accumulate-allreduce-grads-in-fp32 --use-distributed-optimizer "
)
_MUSE_GLIMMER_SERVE = (
    "--tp-size 1 --language-model-only --dtype bfloat16 --kv-cache-dtype bfloat16 "
    "--chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.7 "
)
_MUSE_GLIMMER_DFLASH = (
    "--speculative-algorithm DFLASH "
    "--speculative-draft-model-path /checkpoints/muse-glimmer-1.5-30b-assistant "
)

_LORA = (
    "--lora-rank 32 --lora-alpha 32 --lr 1e-5 --no-gradient-accumulation-fusion "
    "--target-modules all-linear "
)
_MERGED_LORA = _LORA + "--experts-shared-outer-loras --lora-merge-for-rollout "

CONFIGS: dict[str, Config] = {
    "glm5.3-cut-nvfp4": Config(
        gpu="B200",
        rollout_checkpoint="glm5-3-bf16-5layer-nvfp4",
        trainer_checkpoint="glm5-3-bf16-5layer_torch_dist",
        megatron_model_type="glm5.2-744B-A40B_5layer",
        train_args=_GLM5_TRAIN + _GLM5_NVFP4_TRAIN,
        engine_args=dp_attention(4) + GLM5_NVFP4_ENGINE + "--mem-fraction-static 0.7 ",
        env=GLM5_ENV | NVFP4_ENV,
        te_precision_config=_TE_BF16,
    ),
    "dsv4.1-cut-nvfp4": Config(
        gpu="B200",
        rollout_checkpoint="deepseek-v4-1-flash-cut7-nvfp4",
        trainer_checkpoint="deepseek-v4-1-flash-cut7-bf16",
        megatron_model_type="deepseek-v4.1-7layer",
        train_args=_DSV41_TRAIN + _DSV41_STREAMED_ADAM,
        engine_args=dp_attention(4) + DSV41_NVFP4_ENGINE + "--mem-fraction-static 0.7 ",
        env=DSV41_ENV | DSV41_NVFP4_ENV,
    ),
    "kimi-k3-cut-nvfp4": Config(
        gpu="B200",
        rollout_checkpoint="kimi-k3-4layer-64experts-nvfp4",
        trainer_checkpoint="kimi-k3-4layer-64experts_torch_dist",
        megatron_model_type="kimi-k3-4layer-64experts",
        train_args=_KIMI_K3_TRAIN,
        engine_args=dp_attention(4) + KIMI_K3_NVFP4_ENGINE,
        env=KIMI_K3_NVFP4_ENV,
    ),
    "glm5.3-flash-cut-nvfp4": Config(
        gpu="B200",
        rollout_checkpoint="glm5-3-flash-cut5-nvfp4",
        trainer_checkpoint="glm5-3-flash-cut5-bf16",
        megatron_model_type="glm5.3-flash-5layer",
        train_args=_GLM53_FLASH_TRAIN,
        engine_args=dp_attention(4)
        + GLM53_FLASH_NVFP4_ENGINE
        + "--mem-fraction-static 0.7 ",
        env=BF16_TRAINER_NVFP4_ENV,
    ),
    "qwen3.6-35b-a3b-bf16-node": Config(
        gpu="B200",
        rollout_checkpoint="qwen3-6-35b-a3b-release-bf16",
        trainer_checkpoint="qwen3-6-35b-a3b_torch_dist",
        megatron_model_type="qwen3.6-35B-A3B",
        train_args=_QWEN3_6_NO_MTP_TRAIN
        + "--expert-model-parallel-size 8 "
        + _ONE_NODE_TOKENS,
        engine_args="--tp-size 1 "
        + _QWEN3_5_ENGINE
        + "--moe-runner-backend flashinfer_trtllm ",
        **_ONE_NODE,
    ),
    "qwen3.6-35b-a3b-nvfp4-node": Config(
        gpu="B200",
        rollout_checkpoint="qwen3-6-35b-a3b-release-nvfp4-miles",
        trainer_checkpoint="qwen3-6-35b-a3b_torch_dist",
        megatron_model_type="qwen3.6-35B-A3B",
        train_args=_QWEN3_6_NO_MTP_TRAIN
        + "--expert-model-parallel-size 8 "
        + _ONE_NODE_TOKENS
        + _QWEN3_6_NVFP4_TRAIN,
        engine_args="--tp-size 1 " + _QWEN3_5_ENGINE + _QWEN3_6_NVFP4_ENGINE,
        env=BF16_TRAINER_NVFP4_ENV,
        **_ONE_NODE,
    ),
    "qwen3.6-35b-a3b-nvfp4-node-dflash2": Config(
        gpu="B200",
        rollout_checkpoint="qwen3-6-35b-a3b-release-nvfp4-miles",
        trainer_checkpoint="qwen3-6-35b-a3b_torch_dist",
        megatron_model_type="qwen3.6-35B-A3B",
        train_args=_QWEN3_6_NO_MTP_TRAIN
        + "--expert-model-parallel-size 8 "
        + _ONE_NODE_TOKENS
        + _QWEN3_6_NVFP4_TRAIN,
        engine_args="--tp-size 1 " + _QWEN3_5_SERVE + "--speculative-algorithm DFLASH "
        "--speculative-draft-model-path /checkpoints/qwen3-6-35b-a3b-dflash2 "
        "--speculative-num-draft-tokens 8 --moe-runner-backend flashinfer_cutedsl ",
        env=BF16_TRAINER_NVFP4_ENV,
        **_ONE_NODE,
    ),
    "qwen3.8-27b-bf16-node": Config(
        gpu="B200",
        rollout_checkpoint="qwen3-8-27b-release-bf16",
        trainer_checkpoint="qwen3-8-27b_torch_dist",
        megatron_model_type="qwen3.8-27B",
        train_args=_QWEN3_8_TRAIN + _ONE_NODE_TOKENS,
        engine_args="--tp-size 1 " + _QWEN3_5_ENGINE,
        **_ONE_NODE,
    ),
    "qwen4-35b-a3b-bf16": Config(
        gpu="B200",
        rollout_checkpoint="qwen4-35b-a3b",
        trainer_checkpoint="qwen4-35b-a3b_torch_dist",
        megatron_model_type="qwen4-35B-A3B",
        train_gpus=4,
        engine_gpus=2,
        train_args=_QWEN4_TRAIN + "--use-precision-aware-optimizer " + _CPU_ADAM,
        engine_args=_QWEN4_SERVE + "--moe-runner-backend flashinfer_trtllm ",
        env=_QWEN4_ENV,
    ),
    "muse-spark-cut-bf16": Config(
        gpu="B300",
        rollout_checkpoint="muse-spark-open-last4-partial-per-expert",
        trainer_checkpoint="muse-spark-open-last4-partial",
        megatron_model_type="muse-spark-last4-partial",
        train_args=_MUSE_SPARK_TRAIN
        + "--stream-optimizer-state-to-disk --stream-optimizer-state-moment-dtype fp32 "
        "--offload-train-disk-chunk-mb 256 --offload-train-disk-dir /tmp/optimizer-state ",
        engine_args=dp_attention(4)
        + "--enable-dp-lm-head --dtype bfloat16 --kv-cache-dtype bfloat16 --language-model-only "
        "--mem-fraction-static 0.8 ",
    ),
    "muse-glimmer-1.5-30b-bf16": Config(
        gpu="B200",
        rollout_checkpoint="muse-glimmer-1.5-30b-bf16",
        trainer_checkpoint="muse-glimmer-1.5-30b-bf16",
        megatron_model_type="muse-glimmer-1.5-30b",
        train_gpus=4,
        engine_gpus=1,
        train_args=_MUSE_GLIMMER_TRAIN + "--use-precision-aware-optimizer " + _CPU_ADAM,
        engine_args=_MUSE_GLIMMER_SERVE,
    ),
    "muse-glimmer-1.5-30b-bf16-dflash2": Config(
        gpu="B200",
        rollout_checkpoint="muse-glimmer-1.5-30b-bf16",
        trainer_checkpoint="muse-glimmer-1.5-30b-bf16",
        megatron_model_type="muse-glimmer-1.5-30b",
        train_gpus=4,
        engine_gpus=1,
        train_args=_MUSE_GLIMMER_TRAIN + "--use-precision-aware-optimizer " + _CPU_ADAM,
        engine_args=_MUSE_GLIMMER_SERVE + _MUSE_GLIMMER_DFLASH,
    ),
}

CONFIGS |= {
    "glm5.3-flash-cut-nvfp4-pp2": replace(
        CONFIGS["glm5.3-flash-cut-nvfp4"],
        train_args=_GLM53_FLASH_TRAIN.replace(
            "--pipeline-model-parallel-size 1 ",
            "--pipeline-model-parallel-size 2 --decoder-first-pipeline-num-layers 3 ",
        ).replace("--expert-model-parallel-size 4 ", "--expert-model-parallel-size 2 "),
    ),
    "glm5.3-flash-cut-nvfp4-bf16-sr": replace(
        CONFIGS["glm5.3-flash-cut-nvfp4"],
        env=BF16_TRAINER_NVFP4_ENV
        | {"OPEN_TRAINING_BF16_STOCHASTIC_ROUNDING_FLAG": "1"},
    ),
    # Absorbed DSA never runs kv_b_proj as a linear, so it takes no adapter.
    "glm5.3-flash-cut-nvfp4-merged-lora": replace(
        CONFIGS["glm5.3-flash-cut-nvfp4"],
        train_args=CONFIGS["glm5.3-flash-cut-nvfp4"].train_args
        + _MERGED_LORA
        + "--exclude-modules '*.self_attn.kv_b_proj' ",
    ),
    # LoRA Adam state fits on GPU; no disk streaming needed.
    "dsv4.1-cut-nvfp4-merged-lora": replace(
        CONFIGS["dsv4.1-cut-nvfp4"],
        train_args=_DSV41_TRAIN + _MERGED_LORA,
    ),
    "muse-spark-cut-bf16-merged-lora": replace(
        CONFIGS["muse-spark-cut-bf16"],
        train_args=_MUSE_SPARK_TRAIN + _MERGED_LORA,
    ),
    "kimi-k3-cut-nvfp4-merged-lora": replace(
        CONFIGS["kimi-k3-cut-nvfp4"],
        train_args=_KIMI_K3_TRAIN + _MERGED_LORA,
    ),
}

_EXPERT_LORA = _LORA + "--experts-shared-outer-loras "


def _lora_engine(slots: int = 2, experts: bool = True, targets: str = "all") -> str:
    """SGLang serving LoRA with `slots` device adapters (2 avoids base/adapter eviction)."""
    flags = (
        f"--enable-lora --max-lora-rank 32 --max-device-loras {slots} "
        f"--lora-target-modules {targets} --lora-backend triton "
    )
    return flags + (
        "--experts-shared-outer-loras --lora-use-virtual-experts " if experts else ""
    )


_QWEN3_6_LORA_TRAIN = (
    _QWEN3_6_NO_MTP_TRAIN
    + "--expert-model-parallel-size 8 "
    + _ONE_NODE_TOKENS
    + _EXPERT_LORA
    + _CPU_ADAM
)
_GLM53_FLASH_LORA_TARGETS = (
    "q_proj k_proj v_proj o_proj b_proj f_a_proj f_b_proj g_a_proj g_b_proj q_a_proj q_b_proj "
    "kv_a_proj_with_mqa gate_proj up_proj gate_up_proj down_proj"
)
_DSV41_LORA_TARGETS = (
    "attn.wq_a attn.wq_b attn.wkv attn.wo_a attn.wo_b experts.w1 experts.w2 experts.w3"
)
_KIMI_K3_LORA_TARGETS = (
    "o_proj q_a_proj kv_a_proj_with_mqa gate_proj up_proj down_proj "
    "block_sparse_moe.experts.w1 block_sparse_moe.experts.w2 block_sparse_moe.experts.w3"
)

CONFIGS["qwen3.6-35b-a3b-bf16-node-lora"] = replace(
    CONFIGS["qwen3.6-35b-a3b-bf16-node"],
    train_args=_QWEN3_6_LORA_TRAIN,
    engine_args="--tp-size 1 "
    + _QWEN3_5_SERVE
    + "--moe-runner-backend triton "
    + _lora_engine(2),
    served_lora=True,
)
CONFIGS["qwen3.6-35b-a3b-bf16-node-lora-dp8"] = replace(
    CONFIGS["qwen3.6-35b-a3b-bf16-node-lora"],
    engine_args=dp_attention(8)
    + "--enable-dp-lm-head "
    + _QWEN3_5_SERVE
    + "--moe-runner-backend triton "
    + _lora_engine(2),
    engine_gpus=8,
)
# NVFP4 expert LoRA runs on the Marlin MoE runner.
CONFIGS["qwen3.6-35b-a3b-nvfp4-node-lora"] = replace(
    CONFIGS["qwen3.6-35b-a3b-nvfp4-node"],
    train_args=_QWEN3_6_LORA_TRAIN,
    engine_args="--tp-size 1 "
    + _QWEN3_5_SERVE
    + "--moe-runner-backend marlin "
    + _lora_engine(2),
    env={},
    served_lora=True,
)
CONFIGS["qwen3.8-27b-bf16-node-lora"] = replace(
    CONFIGS["qwen3.8-27b-bf16-node"],
    train_args=_QWEN3_8_TRAIN + _ONE_NODE_TOKENS + _LORA + _CPU_ADAM,
    engine_args="--tp-size 1 " + _QWEN3_5_SERVE + _lora_engine(2, experts=False),
    served_lora=True,
)
CONFIGS["glm5.3-flash-cut-bf16-lora"] = replace(
    CONFIGS["glm5.3-flash-cut-nvfp4"],
    rollout_checkpoint="glm5-3-flash-cut5-bf16",
    train_args=_GLM53_FLASH_TRAIN
    + _EXPERT_LORA
    + "--exclude-modules '*.self_attn.kv_b_proj' ",
    engine_args=dp_attention(4) + "--enable-dp-lm-head --moe-runner-backend triton "
    "--dsa-prefill-backend tilelang --dsa-decode-backend tilelang --kv-cache-dtype bfloat16 "
    "--chunked-prefill-size 8192 --disable-radix-cache --mem-fraction-static 0.7 "
    + _lora_engine(2, targets=_GLM53_FLASH_LORA_TARGETS),
    env={},
    served_lora=True,
)
CONFIGS["glm5.3-flash-cut-bf16-lora-pp2"] = replace(
    CONFIGS["glm5.3-flash-cut-bf16-lora"],
    train_args=CONFIGS["glm5.3-flash-cut-bf16-lora"]
    .train_args.replace(
        "--pipeline-model-parallel-size 1 ",
        "--pipeline-model-parallel-size 2 --decoder-first-pipeline-num-layers 3 ",
    )
    .replace("--expert-model-parallel-size 4 ", "--expert-model-parallel-size 2 "),
)
CONFIGS["dsv4.1-cut-bf16-lora"] = replace(
    CONFIGS["dsv4.1-cut-nvfp4"],
    rollout_checkpoint="deepseek-v4-1-flash-cut7-bf16",
    train_args=_DSV41_TRAIN + _EXPERT_LORA,
    engine_args="--tp-size 4 --ep-size 4 --moe-a2a-backend none --attention-backend dsv4 "
    "--moe-runner-backend triton --mem-fraction-static 0.7 "
    + _DSV41_FULL_PREFILL
    + _lora_engine(2, targets=_DSV41_LORA_TARGETS),
    env=DSV41_ENV | {"SGLANG_DSV4_FP4_EXPERTS": "0"},
    served_lora=True,
)
CONFIGS["dsv4.1-cut-bf16-lora-dp4"] = replace(
    CONFIGS["dsv4.1-cut-bf16-lora"],
    engine_args=dp_attention(4)
    + "--enable-dp-lm-head --attention-backend dsv4 --moe-runner-backend triton "
    "--mem-fraction-static 0.7 "
    + _DSV41_FULL_PREFILL
    + _lora_engine(2, targets=_DSV41_LORA_TARGETS),
)
CONFIGS["qwen4-35b-a3b-bf16-lora"] = replace(
    CONFIGS["qwen4-35b-a3b-bf16"],
    train_args=_QWEN4_TRAIN
    + "--lora-rank 32 --lora-alpha 32 --lr 1e-5 --no-gradient-accumulation-fusion "
    "--target-modules attn,mlp --experts-shared-outer-loras ",
    engine_args=_QWEN4_SERVE + "--moe-runner-backend triton " + _lora_engine(2),
    served_lora=True,
)
# Kimi-K3 non-merged LoRA serves the same NVFP4 checkpoint on the Marlin MoE runner.
CONFIGS["kimi-k3-cut-nvfp4-lora"] = replace(
    CONFIGS["kimi-k3-cut-nvfp4"],
    train_args=_KIMI_K3_TRAIN + _EXPERT_LORA,
    engine_args="--tp-size 4 --ep-size 1 --quantization modelopt_fp4 --moe-runner-backend marlin "
    + _KIMI_K3_SERVE
    + _lora_engine(2, targets=_KIMI_K3_LORA_TARGETS),
    env={"SGLANG_K3_AR_FUSION": "0"},
    served_lora=True,
)
CONFIGS["muse-glimmer-1.5-30b-bf16-lora"] = replace(
    CONFIGS["muse-glimmer-1.5-30b-bf16"],
    train_args=_MUSE_GLIMMER_TRAIN + _LORA,
    engine_args=_MUSE_GLIMMER_SERVE + _lora_engine(2, experts=False),
    served_lora=True,
)
CONFIGS["muse-glimmer-1.5-30b-bf16-lora-dflash2"] = replace(
    CONFIGS["muse-glimmer-1.5-30b-bf16-lora"],
    engine_args=_MUSE_GLIMMER_SERVE
    + _MUSE_GLIMMER_DFLASH
    + _lora_engine(2, experts=False),
)
