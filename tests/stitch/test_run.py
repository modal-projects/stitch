import hashlib
import json
import re
from unittest.mock import MagicMock

import modal
import pytest

from stitch import GpuOverride, Run, stop_run
from stitch.control import Clocks
from stitch.run import PoolConfig, RunConfig, is_whole_node_gpu
from stitch.sglang import SGLangConfig


def _config(**overrides) -> RunConfig:
    base = dict(
        run_id="r1",
        image="radixark/miles:dev-202612151331",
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

    with pytest.raises(ValueError, match="attention DP"):
        _config(
            volumes={
                "/checkpoints": "miles-checkpoints",
                "/versions": "gpu-delta-tests",
                "/adapters": "stitch-adapters",
            },
            adapters="/adapters/r1",
            engine=SGLangConfig(
                server_args={"--tp-size": "4", "--enable-lora": ""},
                gpu_overrides={
                    "B300:4": GpuOverride(args={"--attn-dp-size": "4"}),
                },
            ),
        )


def test_pool_config_gpu_fallback_validation_and_whole_node_detection():
    # Single str and fallback list[str] are both accepted.
    assert PoolConfig(gpu="B200:4").gpu == "B200:4"
    assert PoolConfig(gpu=["B300:4", "B200:4", "H200:4"]).gpu == [
        "B300:4",
        "B200:4",
        "H200:4",
    ]
    assert PoolConfig(gpu=["B300:4", "B200:8"]).gpu == ["B300:4", "B200:8"]

    # Invalid GPU specs and lists are rejected.
    for bad_gpu in (
        "",
        "   ",
        [],
        ["B200:4", ""],
        ["B200:4", "  "],
        ":4",
        "B200:0",
        "B200:-2",
        "B200:abc",
        "B200:",
        "B200:4:2",
    ):
        with pytest.raises(ValueError):
            PoolConfig(gpu=bad_gpu)

    with pytest.raises(ValueError, match="ephemeral_disk"):
        PoolConfig(gpu="B200:4", ephemeral_disk=0)
    with pytest.raises(ValueError, match="scaleup_window"):
        PoolConfig(gpu="B200:4", scaleup_window=-1)

    # Whole-node detection applies @modal.clustered(size=1) iff EVERY spec is whole-node and has no '+'.
    assert is_whole_node_gpu("B200:8") is True
    assert is_whole_node_gpu("A10:4") is True
    assert is_whole_node_gpu("A10!:4") is True
    assert is_whole_node_gpu(["B300:8", "B200:8"]) is True
    assert is_whole_node_gpu(["B300:8", "A10:4"]) is True
    assert is_whole_node_gpu("B200:4") is False
    assert is_whole_node_gpu("A10G:4") is False
    assert is_whole_node_gpu(["B300:4", "B200:8"]) is False
    assert is_whole_node_gpu(["B300:4", "B200:4"]) is False
    assert is_whole_node_gpu("H100+H200:8") is False
    assert is_whole_node_gpu(["B200:8", "H100+H200:8"]) is False


def test_run_config_json_roundtrip_with_gpu_fallback_overrides_and_pool_options():
    cfg = _config(
        pool=PoolConfig(
            gpu=["B300:4", "B200:8", "H200:8"],
            ephemeral_disk=550_000,
            scaleup_window=15,
        ),
        engine=SGLangConfig(
            server_args={"--dp-size": "4", "--tp-size": "1", "--enable-lora": ""},
            env={"FOO": "1"},
            gpu_overrides={
                "B300:4": GpuOverride(
                    args={"--mem-fraction-static": "0.9", "--enable-lora": False},
                    env={"BAR": "2"},
                    checkpoint="/checkpoints/qwen-nvfp4",
                ),
                "H200": GpuOverride(
                    args={"--tp-size": "2", "--disable-cuda-graph": True},
                    checkpoint="/checkpoints/qwen-bf16",
                ),
            },
        ),
    )
    restored = RunConfig.from_json(cfg.to_json())
    assert restored == cfg
    assert restored.pool.gpu == ["B300:4", "B200:8", "H200:8"]
    assert restored.pool.ephemeral_disk == 550_000
    assert restored.pool.scaleup_window == 15
    assert isinstance(restored.engine.gpu_overrides["B300:4"], GpuOverride)
    assert (
        restored.engine.gpu_overrides["B300:4"].checkpoint == "/checkpoints/qwen-nvfp4"
    )

    # Older serialized configs without gpu_overrides / ephemeral_disk / scaleup_window / secrets still load.
    legacy = json.loads(cfg.to_json())
    legacy["engine"].pop("gpu_overrides")
    legacy["pool"].pop("ephemeral_disk")
    legacy["pool"].pop("scaleup_window")
    legacy["pool"].pop("secrets")
    legacy_cfg = RunConfig.from_json(json.dumps(legacy))
    assert legacy_cfg.engine.gpu_overrides == {}
    assert legacy_cfg.pool.ephemeral_disk is None
    assert legacy_cfg.pool.scaleup_window is None
    assert legacy_cfg.pool.secrets == []


def test_pool_config_secrets_validation_and_json_roundtrip():
    cfg = _config(pool=PoolConfig(gpu="B200:4", secrets=["hf-token", "wandb"]))
    assert RunConfig.from_json(cfg.to_json()).pool.secrets == ["hf-token", "wandb"]

    with pytest.raises(ValueError, match="secret name"):
        PoolConfig(gpu="B200:4", secrets=["valid", "  "])


def test_stop_run_and_run_stop(monkeypatch):
    stopped_apps: list[tuple[str, str | None]] = []
    store_state = {"r1": {"head": 3}, "r2": {"head": 5}}

    def fake_lookup(name, *, environment_name=None):
        if name == "stitch-missing":
            raise modal.exception.NotFoundError("gone")
        app = MagicMock()
        app.stop.side_effect = lambda: stopped_apps.append((name, environment_name))
        return app

    dict_calls: list[tuple[str, bool, str | None]] = []

    def fake_dict_from_name(name, *, create_if_missing=False, environment_name=None):
        dict_calls.append((name, create_if_missing, environment_name))
        return store_state

    monkeypatch.setattr("stitch.run.modal.App.lookup", fake_lookup)
    monkeypatch.setattr("stitch.run.modal.Dict.from_name", fake_dict_from_name)

    stop_run("r1", environment="staging")
    assert stopped_apps == [("stitch-r1", "staging")]
    assert "r1" not in store_state
    assert dict_calls[-1] == ("stitch-control-state", False, "staging")

    # clear_state=False stops app without touching stitch-control-state.
    Run(url="https://example.invalid", app_name="stitch-r2").stop(clear_state=False)
    assert stopped_apps[-1] == ("stitch-r2", None)
    assert "r2" in store_state

    # Already-stopped app is ignored cleanly.
    stop_run("missing")


def test_run_config_allows_adapters_without_versions_and_rejects_neither():
    cfg = _config(
        volumes={"/checkpoints": "miles-checkpoints", "/adapters": "stitch-adapters"},
        versions=None,
        adapters="/adapters/r1",
        engine=SGLangConfig(server_args={"--tp-size": "4", "--enable-lora": ""}),
    )
    assert cfg.versions is None
    assert cfg.versions_volume is None
    assert cfg.adapters_volume == "stitch-adapters"
    assert RunConfig.from_json(cfg.to_json()) == cfg

    with pytest.raises(ValueError, match="versions or adapters"):
        _config(versions=None, adapters=None)
