import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from stitch.sglang import (
    GpuOverride,
    SGLang,
    SGLangConfig,
    normalize_gpu_name,
    resolve_for_gpu,
)


def test_sglang_config_dp_ranks_and_attention_dp():
    cfg = SGLangConfig(
        server_args={"--dp-size": "2", "--attn-dp-size": "4"},
        pause_mode="in_place",
    )
    assert cfg.dp_ranks == 8
    assert cfg.attention_dp is True

    cfg2 = SGLangConfig(server_args={"--data-parallel-size": "4"})
    assert cfg2.dp_ranks == 4
    assert cfg2.attention_dp is False

    with pytest.raises(ValueError, match="pause mode"):
        SGLangConfig(server_args={}, pause_mode="abort")


def test_sglang_sync_delegates_to_miles_session_and_labels_only_last(
    monkeypatch, tmp_path
):
    activated: list[tuple[dict, str | None, str]] = []

    fake_session = types.ModuleType(
        "miles.backends.training_utils.weight_update.protocols.gpu_delta.session"
    )
    fake_session.committed_endpoint = lambda info, participants, digest: (None, 0)
    fake_session.publication_chain = lambda root, pub, committed: [
        {"manifest": "s/v1/manifest.json", "target_version": 1},
        {"manifest": "s/v2/manifest.json", "target_version": 2},
    ]

    async def fake_activate(
        receiver, step, participants, session_id, label, timeout, pause_mode=None
    ):
        activated.append((step, label, pause_mode))
        return {"timings": {"pause_s": 0.015, "prepare_s": 0.4}}

    fake_session.activate_engine = fake_activate
    for mod in (
        "miles",
        "miles.backends",
        "miles.backends.training_utils",
        "miles.backends.training_utils.weight_update",
        "miles.backends.training_utils.weight_update.protocols",
        "miles.backends.training_utils.weight_update.protocols.gpu_delta",
    ):
        monkeypatch.setitem(sys.modules, mod, types.ModuleType(mod))
    monkeypatch.setitem(
        sys.modules,
        "miles.backends.training_utils.weight_update.protocols.gpu_delta.session",
        fake_session,
    )

    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang(
        "/ckpt",
        version=-1,
        port=8000,
        config=SGLangConfig(server_args={}, pause_mode="retract"),
        startup_timeout=60,
        engine_id="eng-1",
    )
    monkeypatch.setattr(
        engine,
        "_post",
        lambda path, body, timeout=None: {
            "participants": [{"identity": {"rank_id": 0}}]
        },
    )

    stats = engine.sync(Path(tmp_path), {"plan_digest": "abc"}, 2)
    assert engine.version == 2
    assert stats == {"publications": 2, "pause_s": 0.015, "prepare_s": 0.4}
    assert [
        (step["target_version"], label, mode) for step, label, mode in activated
    ] == [
        (1, None, "retract"),
        (2, "2", "retract"),
    ]


def test_sglang_busy_reads_loads(monkeypatch):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang("/ckpt", -1, 8000, SGLangConfig(server_args={}), 60, "e1")
    monkeypatch.setattr(
        engine,
        "_get",
        lambda path: json.dumps(
            {"loads": [{"num_running_reqs": 0, "num_waiting_reqs": 0}]}
        ),
    )
    assert engine.busy() is False
    monkeypatch.setattr(
        engine,
        "_get",
        lambda path: json.dumps(
            {"loads": [{"num_running_reqs": 0, "num_waiting_reqs": 2}]}
        ),
    )
    assert engine.busy() is True


def test_sglang_load_sums_ranks(monkeypatch):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang("/ckpt", -1, 8000, SGLangConfig(server_args={}), 60, "e1")
    monkeypatch.setattr(
        engine,
        "_get",
        lambda path: json.dumps(
            {
                "loads": [
                    {
                        "num_running_reqs": 6,
                        "num_waiting_reqs": 1,
                        "max_running_requests": 8,
                    },
                    {
                        "num_running_reqs": 7,
                        "num_waiting_reqs": 3,
                        "max_running_requests": 8,
                    },
                ]
            }
        ),
    )
    assert engine.load() == {"running": 13, "queued": 4, "slots": 16}


def test_sglang_sync_lora_posts_update_lora_adapter(monkeypatch, tmp_path):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang(
        "/ckpt",
        version=-1,
        port=8000,
        config=SGLangConfig(
            server_args={"--enable-lora": "", "--attn-dp-size": "4"},
            pause_mode="in_place",
        ),
        startup_timeout=60,
        engine_id="eng-lora",
    )
    assert engine.endpoint.extra_env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] == "0"

    posted: list[tuple[str, dict]] = []

    def fake_post(path, body, timeout=None):
        posted.append((path, body))
        if path == "/update_lora_adapter":
            return {"success": True, "timings": {"prepare_s": 0.12, "switch_s": 0.02}}
        return {"success": True}

    monkeypatch.setattr(engine, "_post", fake_post)
    stats = engine.sync(
        Path(tmp_path),
        {"kind": "lora", "lora_name": "miles_lora", "path": "miles_lora_tag_v3"},
        3,
    )
    assert engine.version == 3
    assert stats["kind"] == "lora"
    assert stats["update_lora_s"] >= 0.0
    assert stats["prepare_s"] == 0.12
    assert stats["switch_s"] == 0.02
    assert posted == [
        (
            "/update_lora_adapter",
            {
                "lora_name": "miles_lora",
                "lora_path": str(Path(tmp_path) / "miles_lora_tag_v3"),
                "weight_version": "3",
                "pause_mode": "in_place",
                "pinned": True,
            },
        ),
        (
            "/generate",
            {
                "text": ["Hello"] * 16,
                "lora_path": "miles_lora",
                "sampling_params": {"temperature": 1.0, "max_new_tokens": 16},
            },
        ),
    ]
    # Subsequent updates skip the one-time LoRA kernel warmup.
    posted.clear()
    engine.sync(
        Path(tmp_path),
        {"kind": "lora", "lora_name": "miles_lora", "path": "miles_lora_tag_v4"},
        4,
    )
    assert [path for path, _ in posted] == ["/update_lora_adapter"]


def test_sglang_health_gen_env_scoped_to_lora_and_overridable(monkeypatch):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    fft = SGLang("/ckpt", -1, 8000, SGLangConfig(server_args={}), 60, "e-fft")
    assert "SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION" not in fft.endpoint.extra_env

    override = SGLang(
        "/ckpt",
        -1,
        8000,
        SGLangConfig(
            server_args={"--enable-lora": ""},
            env={"SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION": "1"},
        ),
        60,
        "e-ovr",
    )
    assert (
        override.endpoint.extra_env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] == "1"
    )


def test_sglang_update_and_unload_lora(monkeypatch):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang(
        "/ckpt",
        -1,
        8000,
        SGLangConfig(server_args={"--enable-lora": ""}, pause_mode="in_place"),
        60,
        "e-mlora",
    )
    posted: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        engine,
        "_post",
        lambda path, body, timeout=None: posted.append((path, body)) or {},
    )
    engine.update_lora("m1/sampler_weights/latest", "/adapters/m1/v2", "2")
    engine.unload_lora("m1/sampler_weights/latest")
    assert posted == [
        (
            "/update_lora_adapter",
            {
                "lora_name": "m1/sampler_weights/latest",
                "lora_path": "/adapters/m1/v2",
                "weight_version": "2",
                "pause_mode": "in_place",
                "pinned": False,
            },
        ),
        ("/unload_lora_adapter", {"lora_name": "m1/sampler_weights/latest"}),
    ]


def test_sglang_multi_lora_mixed_batch_jit_warmup_runs_once_and_unloads_alias(
    monkeypatch,
):
    monkeypatch.setattr("autoinference_utils.endpoint.SGLangEndpoint", MagicMock())
    engine = SGLang(
        "/ckpt",
        -1,
        8000,
        SGLangConfig(
            server_args={"--enable-lora": "", "--max-loras-per-batch": "8"},
            pause_mode="in_place",
        ),
        60,
        "e-mlora-jit",
    )
    posted: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        engine,
        "_post",
        lambda path, body, timeout=None: (
            posted.append((path, body)) or {"success": True}
        ),
    )
    engine.update_lora("m1@@inflight", "/adapters/m1/v1", "1")
    assert [path for path, _ in posted] == [
        "/update_lora_adapter",
        "/load_lora_adapter",
        "/generate",
        "/unload_lora_adapter",
    ]
    assert posted[2][1]["lora_path"] == ["m1@@inflight", "__stitch_jit_warmup__"]
    assert posted[3][1] == {"lora_name": "__stitch_jit_warmup__"}

    # Subsequent updates skip the one-time multi-LoRA mixed-batch warmup.
    posted.clear()
    engine.update_lora("m2@@inflight", "/adapters/m2/v1", "1")
    assert [path for path, _ in posted] == ["/update_lora_adapter"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NVIDIA B300 SXM6 AC", "B300"),
        ("NVIDIA B200", "B200"),
        ("NVIDIA H200", "H200"),
        ("NVIDIA H200 SXM", "H200"),
        ("NVIDIA H100 80GB HBM3", "H100"),
        ("NVIDIA A100-SXM4-80GB", "A100"),
        ("NVIDIA A10G", "A10G"),
        ("NVIDIA A10", "A10"),
        ("NVIDIA L40S", "L40S"),
        ("Tesla T4", "T4"),
        ("NVIDIA GB200", "GB200"),
    ],
)
def test_normalize_gpu_name(raw, expected):
    assert normalize_gpu_name(raw) == expected


def test_resolve_for_gpu_lookup_order_flags_env_and_checkpoint():
    base = SGLangConfig(
        server_args={
            "--tp-size": "4",
            "--tp": "1",
            "--mem-fraction-static=0.80": "",
            "--enable-cuda-graph": "",
            "--max-running-requests": "64",
        },
        env={"BASE": "1", "SHARED": "base"},
        gpu_overrides={
            "nvidia b300 sxm6 ac": GpuOverride(
                args={"--tp-size": "1", "--custom-raw": True},
                env={"SHARED": "raw"},
                checkpoint="/ckpt/b300-raw",
            ),
            "B300:4": GpuOverride(
                args={
                    "--tp-size": "2",
                    "--mem-fraction-static": "0.92",
                    "--enable-cuda-graph": False,
                    "--max-running-requests": None,
                    "--disable-cuda-graph": True,
                    "--kv-cache-dtype=fp8_e4m3": True,
                },
                env={"SHARED": "b300-4", "EXTRA": "yes"},
                checkpoint="/ckpt/b300-nvfp4",
            ),
            "b300": GpuOverride(
                args={"--tp-size": "8"},
            ),
            "H200": GpuOverride(
                args={"--tp-size=4": "", "--mem-fraction-static": None},
                env={"H200_OPT": "1"},
            ),
            "A100-80GB:4": GpuOverride(
                args={"--tp-size": "4"},
                checkpoint="/ckpt/a100-80g",
            ),
        },
    )

    # 1. Exact raw gpu_name beats family:count and family (case-insensitive).
    cfg_raw, ckpt_raw = resolve_for_gpu(base, "/ckpt/base", "NVIDIA B300 SXM6 AC", 4)
    assert cfg_raw.server_args["--tp-size"] == "1"
    assert cfg_raw.server_args["--custom-raw"] == ""
    assert cfg_raw.env == {"BASE": "1", "SHARED": "raw"}
    assert ckpt_raw == "/ckpt/b300-raw"

    # 2. family:count beats family; tests merging/replacing/removing --flag val, --flag=val, bool, None.
    cfg_fc, ckpt_fc = resolve_for_gpu(base, "/ckpt/base", "NVIDIA B300", 4)
    assert cfg_fc.server_args == {
        "--tp-size": "2",
        "--tp": "1",
        "--mem-fraction-static": "0.92",
        "--disable-cuda-graph": "",
        "--kv-cache-dtype": "fp8_e4m3",
    }
    assert cfg_fc.env == {"BASE": "1", "SHARED": "b300-4", "EXTRA": "yes"}
    assert ckpt_fc == "/ckpt/b300-nvfp4"

    # 3. Falls back to family when family:count doesn't match.
    cfg_fam, ckpt_fam = resolve_for_gpu(base, "/ckpt/base", "NVIDIA B300", 8)
    assert cfg_fam.server_args["--tp-size"] == "8"
    assert ckpt_fam == "/ckpt/base"

    # 4. H200 family match with --flag=val and removing --flag=val from base.
    cfg_h200, ckpt_h200 = resolve_for_gpu(base, "/ckpt/base", "NVIDIA H200", 8)
    assert cfg_h200.server_args["--tp-size"] == "4"
    assert "--mem-fraction-static" not in cfg_h200.server_args
    assert "--mem-fraction-static=0.80" not in cfg_h200.server_args
    assert cfg_h200.env == {"BASE": "1", "SHARED": "base", "H200_OPT": "1"}
    assert ckpt_h200 == "/ckpt/base"

    # 5. A100 memory variant matching.
    _, ckpt_a100 = resolve_for_gpu(base, "/ckpt/base", "NVIDIA A100-SXM4-80GB", 4)
    assert ckpt_a100 == "/ckpt/a100-80g"

    # 6. Unmatched GPU returns original config and checkpoint unchanged.
    cfg_none, ckpt_none = resolve_for_gpu(
        base, "/ckpt/base", "NVIDIA H100 80GB HBM3", 8
    )
    assert cfg_none == base
    assert ckpt_none == "/ckpt/base"


def test_sglang_config_rejects_invalid_or_duplicate_gpu_overrides():
    with pytest.raises(ValueError, match="duplicate"):
        SGLangConfig(
            server_args={},
            gpu_overrides={"B300": GpuOverride(), "b300": GpuOverride()},
        )
    with pytest.raises(ValueError, match="non-blank"):
        SGLangConfig(server_args={}, gpu_overrides={"  ": GpuOverride()})
