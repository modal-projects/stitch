import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from stitch import (
    AdapterRejectedError,
    ModeConflictError,
    Run,
    StitchClient,
    StitchError,
)


def _start_mock_server(handler_fn):
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def _handle(self, method: str):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            status, payload = handler_fn(method, self.path, dict(self.headers), body)
            encoded = (
                json.dumps(payload).encode() if isinstance(payload, dict) else payload
            )
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_port}"


def test_stitch_client_routes_payloads_and_run_convenience_methods(monkeypatch):
    monkeypatch.delenv("MODAL_PROXY_TOKEN", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID", raising=False)
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET", raising=False)
    monkeypatch.delenv("MODAL_KEY", raising=False)
    monkeypatch.delenv("MODAL_SECRET", raising=False)
    monkeypatch.delenv("MILES_ROLLOUT_EXTERNAL_API_KEY", raising=False)

    seen: list[tuple[str, str, dict, dict | None]] = []

    def handler(method, path, headers, body):
        seen.append((method, path, headers, body))
        if path == "/info":
            return 200, {"inference_url": "https://pool.modal.run"}
        if path.startswith("/status"):
            return 200, {
                "head": 1,
                "adapters_active": True,
                "inflight_adapters": {},
                "engines": [],
            }
        if path == "/start":
            return 200, {"start_id": "sid-1", "inference_url": "https://pool.modal.run"}
        if path == "/versions":
            return 200, {"version": body["version"], "engines": {}}
        if path == "/adapters":
            return 200, {
                "seq": 1,
                "path": body["path"],
                "lora_name": body["lora_name"],
                "weight_version": body["weight_version"],
                "withdrawn": body["withdrawn"],
            }
        if path == "/steps":
            return 200, {}
        if path == "/load":
            return 200, {"capacity": 32, "running": 4, "queued": 0}
        return 404, {"detail": "not found"}

    server, url = _start_mock_server(handler)
    try:
        client = StitchClient(url, proxy_key="wk-1", proxy_secret="ws-2")
        assert client.info() == {"inference_url": "https://pool.modal.run"}
        assert client.status()["head"] == 1
        client.status(
            start=-1, start_id="sid-1", head=-1, publication={"kind": "adapters"}
        )
        assert client.start(-1, kind="adapters")["start_id"] == "sid-1"
        client.start(0, kind="lora", lora_name="m", path="v0")
        client.start(0, manifest="s0/v0/manifest.json")
        client.publish_version(
            1, start=0, start_id="sid-1", publication={"manifest": "m1"}
        )
        client.publish_version(5, base_version=2, start=0, start_id="sid-1")
        client.publish_adapter(
            path="a/sampler_weights/.v1.c1",
            lora_name="a@@inflight",
            weight_version="1",
            start_id="sid-1",
        )
        client.withdraw_adapter(lora_name="a@@inflight", start_id="sid-1")
        client.publish_adapter(
            path="b/sampler_weights/.snap1.c1",
            start_id="sid-1",
        )
        client.withdraw_adapter(
            path="b/sampler_weights/.snap1.c1",
            start_id="sid-1",
        )
        with pytest.raises(ValueError, match="start_id"):
            client.publish_adapter(path="a/sampler_weights/.v1.c1")
        assert client.report_steps(1.5, 0.2, 64) == {}
        assert client.report_load(64, held=2.5, lifetime=12.0)["capacity"] == 32
        assert client.report_load()["capacity"] == 32

        # Verify auth headers were sent on every request.
        first_headers = {k.lower(): v for k, v in seen[0][2].items()}
        assert first_headers["modal-key"] == "wk-1"
        assert first_headers["modal-secret"] == "ws-2"
        assert first_headers["authorization"] == "Bearer wk-1.ws-2"

        # Verify request shapes.
        assert (
            seen[2][0] == "GET"
            and "start=-1" in seen[2][1]
            and "start_id=sid-1" in seen[2][1]
        )
        assert seen[3][3] == {
            "version": -1,
            "publication": {"kind": "adapters"},
        }
        assert seen[4][3] == {
            "version": 0,
            "publication": {"kind": "lora", "lora_name": "m", "path": "v0"},
        }
        assert seen[5][3] == {
            "version": 0,
            "publication": {"manifest": "s0/v0/manifest.json"},
        }
        assert seen[6][3] == {
            "version": 1,
            "base_version": 0,
            "start": 0,
            "start_id": "sid-1",
            "publication": {"manifest": "m1"},
        }
        assert seen[7][3] == {
            "version": 5,
            "base_version": 2,
            "start": 0,
            "start_id": "sid-1",
        }
        assert seen[8][3] == {
            "path": "a/sampler_weights/.v1.c1",
            "lora_name": "a@@inflight",
            "weight_version": "1",
            "withdrawn": False,
            "start": -1,
            "start_id": "sid-1",
        }
        assert seen[9][3] == {
            "path": None,
            "lora_name": "a@@inflight",
            "weight_version": None,
            "withdrawn": True,
            "start": -1,
            "start_id": "sid-1",
        }
        assert seen[10][3] == {
            "path": "b/sampler_weights/.snap1.c1",
            "lora_name": None,
            "weight_version": None,
            "withdrawn": False,
            "start": -1,
            "start_id": "sid-1",
        }
        assert seen[11][3] == {
            "path": "b/sampler_weights/.snap1.c1",
            "lora_name": None,
            "weight_version": None,
            "withdrawn": True,
            "start": -1,
            "start_id": "sid-1",
        }
        assert seen[12][3] == {"seconds": 1.5, "waited": 0.2, "consumed": 64}
        assert seen[13][3] == {"produced": 64, "held": 2.5, "lifetime": 12.0}
        assert seen[14][3] == {}

        # Run convenience methods delegate to StitchClient (status() with query args uses HTTP).
        run = Run(url=url, app_name="stitch-r1")
        assert run.info()["inference_url"] == "https://pool.modal.run"
        assert run.status(start=-1)["head"] == 1
        assert run.start(-1, kind="adapters")["start_id"] == "sid-1"
        assert run.publish_version(1, start=0, start_id="sid-1")["version"] == 1
        assert (
            run.publish_adapter(
                path="m/sampler_weights/.v1.c1",
                lora_name="m@@inflight",
                weight_version="1",
                start_id="sid-1",
            )["withdrawn"]
            is False
        )
        assert (
            run.withdraw_adapter(lora_name="m@@inflight", start_id="sid-1")["withdrawn"]
            is True
        )
    finally:
        server.shutdown()
        server.server_close()


def test_stitch_client_typed_errors():
    def handler(method, path, headers, body):
        if path == "/start":
            return 409, {"detail": "already started for adapters"}
        if path == "/adapters":
            return 422, {"detail": "adapter bad@@inflight rejected: rank too large"}
        return 503, {"detail": "temporarily unavailable"}

    server, url = _start_mock_server(handler)
    try:
        client = StitchClient(url)
        with pytest.raises(ModeConflictError) as exc_409:
            client.start(0, kind="lora")
        assert exc_409.value.status_code == 409
        assert "already started for adapters" in exc_409.value.detail

        with pytest.raises(AdapterRejectedError) as exc_422:
            client.publish_adapter(
                path="bad/sampler_weights/.v1.c1",
                lora_name="bad@@inflight",
                weight_version="1",
                start_id="sid-1",
            )
        assert exc_422.value.status_code == 422
        assert "rank too large" in exc_422.value.detail

        with pytest.raises(StitchError) as exc_503:
            client.info()
        assert exc_503.value.status_code == 503
        assert not isinstance(exc_503.value, (ModeConflictError, AdapterRejectedError))
    finally:
        server.shutdown()
        server.server_close()

    # Closed port raises StitchError with status_code=None.
    with pytest.raises(StitchError) as exc_net:
        StitchClient(url, timeout=2.0).info()
    assert exc_net.value.status_code is None


def test_stitch_client_env_auth_header_resolution(monkeypatch):
    for var in (
        "MODAL_PROXY_TOKEN",
        "MODAL_PROXY_TOKEN_ID",
        "MODAL_PROXY_TOKEN_SECRET",
        "MODAL_KEY",
        "MODAL_SECRET",
        "MILES_ROLLOUT_EXTERNAL_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(ValueError, match="both be set"):
        StitchClient("http://example.invalid", proxy_key="only-key")

    monkeypatch.setenv("MODAL_PROXY_TOKEN", "wk-tok.ws-tok")
    c0 = StitchClient("http://example.invalid")
    assert c0._auth_headers == {
        "Modal-Key": "wk-tok",
        "Modal-Secret": "ws-tok",
        "Authorization": "Bearer wk-tok.ws-tok",
    }

    monkeypatch.delenv("MODAL_PROXY_TOKEN")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_ID", "env-k")
    monkeypatch.setenv("MODAL_PROXY_TOKEN_SECRET", "env-s")
    c1 = StitchClient("http://example.invalid")
    assert c1._auth_headers == {
        "Modal-Key": "env-k",
        "Modal-Secret": "env-s",
        "Authorization": "Bearer env-k.env-s",
    }

    monkeypatch.delenv("MODAL_PROXY_TOKEN_ID")
    monkeypatch.delenv("MODAL_PROXY_TOKEN_SECRET")
    monkeypatch.setenv("MODAL_KEY", "dk")
    monkeypatch.setenv("MODAL_SECRET", "ds")
    c_dojo = StitchClient("http://example.invalid")
    assert c_dojo._auth_headers == {
        "Modal-Key": "dk",
        "Modal-Secret": "ds",
        "Authorization": "Bearer dk.ds",
    }

    monkeypatch.delenv("MODAL_KEY")
    monkeypatch.delenv("MODAL_SECRET")
    monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "ak:as")
    c2 = StitchClient("http://example.invalid")
    assert c2._auth_headers == {
        "Modal-Key": "ak",
        "Modal-Secret": "as",
        "Authorization": "Bearer ak.as",
    }

    monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "bk.bs")
    c3 = StitchClient("http://example.invalid")
    assert c3._auth_headers == {
        "Modal-Key": "bk",
        "Modal-Secret": "bs",
        "Authorization": "Bearer bk.bs",
    }
