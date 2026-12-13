import json
from unittest.mock import MagicMock

import modal

from stitch.cli import format_status, main
from stitch.client import StitchError


def test_format_status_renders_summary_and_engines():
    text = format_status(
        "r1",
        {
            "head": -1,
            "adapters_active": True,
            "adapters_seq": 4,
            "inflight_adapters": {
                "m1@@inflight": {
                    "path": "m1/sampler_weights/.v1.c1",
                    "weight_version": "1",
                }
            },
            "serving": {"-1": 2},
            "catching_up": 1,
            "gpus": {"NVIDIA B200": 2},
            "engines": [
                {
                    "id": "e1",
                    "state": "serving",
                    "gpu": "NVIDIA B200",
                    "busy": True,
                    "version": -1,
                    "adapters_seq": 4,
                },
                {
                    "id": "e2",
                    "state": "catching_up",
                    "gpu": "NVIDIA H200",
                    "busy": False,
                    "version": -1,
                    "adapters_seq": 2,
                },
            ],
        },
    )
    assert "run: r1" in text
    assert "mode: adapters" in text
    assert "adapters_seq: 4" in text
    assert "serving: 2" in text
    assert "catching_up: 1" in text
    assert "NVIDIA B200 x2" in text
    assert "e1  serving  gpu=NVIDIA B200" in text
    assert "busy=yes" in text
    assert "e2  catching_up  gpu=NVIDIA H200" in text


def test_cli_status_with_control_url_and_json(monkeypatch, capsys):
    payload = {
        "head": 3,
        "adapters_active": False,
        "adapters_seq": 0,
        "inflight_adapters": {},
        "serving": {"3": 1},
        "catching_up": 0,
        "gpus": {"NVIDIA B300": 1},
        "engines": [],
    }
    urls: list[str] = []

    class _FakeClient:
        def __init__(self, url):
            urls.append(url)

        def status(self):
            return payload

    monkeypatch.setattr("stitch.cli.StitchClient", _FakeClient)

    assert main(["status", "demo", "--control-url", "https://ctrl.example"]) == 0
    out = capsys.readouterr().out
    assert urls == ["https://ctrl.example"]
    assert "run: demo" in out
    assert "mode: weights" in out

    assert (
        main(["status", "demo", "--control-url", "https://ctrl.example", "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out) == payload


def test_cli_status_uses_modal_rpc_when_control_url_omitted(monkeypatch, capsys):
    cls_calls: list[tuple[str, str, str | None]] = []

    def fake_from_name(app_name, cls_name, *, environment_name=None):
        cls_calls.append((app_name, cls_name, environment_name))
        inst = MagicMock()
        inst.status.remote.return_value = {"head": 0, "serving": {}, "gpus": {}}
        return lambda: inst

    monkeypatch.setattr("stitch.cli.modal.Cls.from_name", fake_from_name)

    assert main(["status", "demo", "--env", "staging"]) == 0
    assert cls_calls == [("stitch-demo", "Control", "staging")]
    assert "run: demo" in capsys.readouterr().out


def test_cli_stop_and_error_handling(monkeypatch, capsys):
    calls: list[tuple[str, bool, str | None]] = []

    def fake_stop(run_id, *, clear_state=True, environment=None):
        calls.append((run_id, clear_state, environment))

    monkeypatch.setattr("stitch.cli.stop_run", fake_stop)

    assert main(["stop", "demo"]) == 0
    assert calls[-1] == ("demo", True, None)
    assert "stopped stitch-demo" in capsys.readouterr().out

    assert main(["stop", "demo", "--keep-state", "--env", "prod"]) == 0
    assert calls[-1] == ("demo", False, "prod")
    assert "(kept state)" in capsys.readouterr().out

    # Errors return exit code 1 cleanly.
    monkeypatch.setattr(
        "stitch.cli.StitchClient",
        lambda url: MagicMock(
            status=MagicMock(side_effect=StitchError("unreachable", status_code=503))
        ),
    )
    assert main(["status", "demo", "--control-url", "https://bad.example"]) == 1
    assert "error: unreachable" in capsys.readouterr().err

    def raise_not_found(*args, **kwargs):
        raise modal.exception.NotFoundError("no app")

    monkeypatch.setattr("stitch.cli.modal.Cls.from_name", raise_not_found)
    assert main(["status", "missing"]) == 1
    assert "error:" in capsys.readouterr().err
