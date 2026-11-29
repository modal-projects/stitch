import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from stitch.sglang import SGLang, SGLangConfig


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
