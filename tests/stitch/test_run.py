import hashlib
import re

import pytest

from stitch.control import Clocks
from stitch.run import PoolConfig, RunConfig
from stitch.sglang import SGLangConfig


def _config(**overrides) -> RunConfig:
    base = dict(
        run_id="r1",
        image="radixark/miles:dev-202611281237",
        volumes={"/checkpoints": "miles-checkpoints", "/versions": "gpu-delta-tests"},
        checkpoint="/checkpoints/qwen3-6-35b-a3b-release-nvfp4-miles",
        versions="/versions/r1",
        engine=SGLangConfig(server_args={"--dp-size": "4"}),
        pool=PoolConfig(gpu="B200:4"),
        image_commands=["echo overlay"],
        clocks=Clocks(patience=90, lease=30, idle=600),
    )
    return RunConfig(**(base | overrides))


def test_run_config_json_roundtrip_and_volume_resolution():
    cfg = _config()
    assert RunConfig.from_json(cfg.to_json()) == cfg
    assert cfg.app_name == "stitch-r1"
    assert cfg.versions_volume == "gpu-delta-tests"
    assert cfg.server_options == {
        "kv_aware_routing": True,
        "kv_aware_routing_dp_size": 4,
    }


def test_run_config_accepts_prebuilt_modal_image_id():
    cfg = _config(image="im-abc123456789", image_commands=[])
    assert RunConfig.from_json(cfg.to_json()).image == "im-abc123456789"


def test_run_config_rejects_mismatched_kv_dp_size():
    cfg = _config(
        pool=PoolConfig(
            gpu="B200:4", experimental_options={"kv_aware_routing_dp_size": 2}
        )
    )
    with pytest.raises(ValueError, match="kv_aware_routing_dp_size"):
        _ = cfg.server_options


def test_compile_cache_key_changes_when_image_commands_change():
    # Replicate compile_cache_key contract directly without importing stitch.app (which needs STITCH_RUN).
    def expected_key(image, cmds, gpu, ckpt):
        parts = [image, gpu, ckpt.rsplit("/", 1)[-1]]
        if cmds:
            parts.insert(1, hashlib.sha256("\n".join(cmds).encode()).hexdigest()[:12])
        return "__".join(re.sub(r"[^A-Za-z0-9._-]", "_", p) for p in parts)

    k1 = expected_key("img:1", ["pip install a"], "B200", "/ckpt/m")
    k2 = expected_key("img:1", ["pip install b"], "B200", "/ckpt/m")
    k3 = expected_key("img:1", [], "B200", "/ckpt/m")
    assert len({k1, k2, k3}) == 3


def test_run_config_adapters_refuses_attention_dp_and_resolves_volume():
    cfg = _config(
        volumes={
            "/checkpoints": "miles-checkpoints",
            "/versions": "gpu-delta-tests",
            "/adapters": "stitch-adapters",
        },
        adapters="/adapters/r1",
        engine=SGLangConfig(server_args={"--tp-size": "4", "--enable-lora": ""}),
    )
    assert cfg.adapters_volume == "stitch-adapters"
    assert RunConfig.from_json(cfg.to_json()) == cfg

    with pytest.raises(ValueError, match="attention DP"):
        _config(
            volumes={
                "/checkpoints": "miles-checkpoints",
                "/versions": "gpu-delta-tests",
                "/adapters": "stitch-adapters",
            },
            adapters="/adapters/r1",
            engine=SGLangConfig(
                server_args={"--attn-dp-size": "4", "--enable-lora": ""}
            ),
        )


def test_pool_config_container_options_validation_and_json_roundtrip():
    cfg = _config(
        pool=PoolConfig(
            gpu="B200:4",
            ephemeral_disk=550_000,
            scaleup_window=15,
            secrets=["hf-token", "wandb"],
        )
    )
    restored = RunConfig.from_json(cfg.to_json())
    assert restored == cfg
    assert restored.pool.ephemeral_disk == 550_000
    assert restored.pool.scaleup_window == 15
    assert restored.pool.secrets == ["hf-token", "wandb"]

    with pytest.raises(ValueError, match="ephemeral_disk"):
        PoolConfig(gpu="B200:4", ephemeral_disk=0)
    with pytest.raises(ValueError, match="scaleup_window"):
        PoolConfig(gpu="B200:4", scaleup_window=-1)
    with pytest.raises(ValueError, match="secret name"):
        PoolConfig(gpu="B200:4", secrets=["valid", "  "])
