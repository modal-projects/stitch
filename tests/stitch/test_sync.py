"""Unit tests for trainer-agnostic stitch.sync classes (GpuDeltaSync, LoraSync, MultiLoraSync)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from stitch import GpuDeltaSync, LoraSync, MultiLoraSync


def _start_mock_control(handler_fn):
    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def _handle(self, method: str):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b""
            body = json.loads(raw) if raw else None
            status, payload = handler_fn(method, self.path, body)
            encoded = json.dumps(payload).encode()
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


def test_lora_sync_single_rank_lifecycle_and_upload_modes(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    calls: list[tuple[str, str, dict | None]] = []
    fail_next = [False]

    def handler(method, path, body):
        calls.append((method, path, body))
        if path == "/info":
            return 200, {
                "inference_url": "https://pool.modal.run",
                "capabilities": {
                    "lora": True,
                    "lora_codecs": ["safetensors", "bpxz0002"],
                },
            }
        if path == "/start":
            return 200, {
                "start_id": "sid-lora",
                "inference_url": "https://pool.modal.run",
            }
        if path == "/versions":
            if fail_next[0]:
                fail_next[0] = False
                return 422, {"detail": "rejected"}
            return 200, {"version": body["version"], "engines": {}}
        return 404, {"detail": "not found"}

    uploaded: list[tuple[Path, str, str]] = []

    def fake_upload_dir(local_dir, remote_path, volume_name, **_kw):
        uploaded.append((Path(local_dir), remote_path, volume_name))

    monkeypatch.setattr("stitch.sync.upload_dir", fake_upload_dir)
    monkeypatch.setattr("stitch.sync.is_mounted_volume_path", lambda _p: False)

    server, url = _start_mock_control(handler)
    try:
        versions_dir = tmp_path / "versions"
        sync = LoraSync(
            url,
            versions_dir,
            versions_volume="test-vol",
            versions_prefix="run-1",
            upload_mode="auto",
            codec="safetensors",
            keep=2,
        )
        assert sync.start() == "https://pool.modal.run"
        assert sync.start_id == "sid-lora"
        assert sync.head_version == -1

        cfg = {"peft_type": "LORA", "r": 16, "lora_alpha": 32}
        with sync.publish(1, adapter_config=cfg) as pub:
            pub.submit(
                "layer.0.lora_A.weight", torch.randn(16, 32, dtype=torch.bfloat16)
            )
            pub.submit_bucket(
                [("layer.0.lora_B.weight", torch.zeros(32, 16, dtype=torch.bfloat16))]
            )

        assert sync.head_version == 1
        assert pub.publication == {
            "kind": "lora",
            "lora_name": "stitch_lora",
            "path": "v000001",
        }
        assert (versions_dir / "v000001" / "adapter_model.safetensors").is_file()
        assert (versions_dir / "v000001" / "adapter_config.json").is_file()
        assert uploaded == [(versions_dir / "v000001", "run-1/v000001", "test-vol")]

        # Rejection does not advance head_version.
        fail_next[0] = True
        with pytest.raises(Exception, match="rejected"):
            with sync.publish(2, adapter_config=cfg) as pub2:
                pub2.submit(
                    "layer.0.lora_A.weight", torch.randn(16, 32, dtype=torch.bfloat16)
                )
        assert sync.head_version == 1
    finally:
        server.shutdown()
        server.server_close()


def test_multi_lora_sync_inflight_snapshot_and_withdraw(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    calls: list[tuple[str, str, dict | None]] = []

    def handler(method, path, body):
        calls.append((method, path, body))
        if path == "/info":
            return 200, {
                "inference_url": "https://pool.modal.run",
                "capabilities": {"adapters": True},
            }
        if path == "/start":
            return 200, {
                "start_id": "sid-ml",
                "inference_url": "https://pool.modal.run",
            }
        if path == "/adapters":
            return 200, {"seq": len(calls), **body}
        return 404, {"detail": "not found"}

    committed: list[tuple[str, Path]] = []
    monkeypatch.setattr(
        "stitch.sync._commit_adapters_volume",
        lambda vol, path: committed.append((vol, Path(path))),
    )
    monkeypatch.setattr("stitch.sync.is_mounted_volume_path", lambda _p: True)

    server, url = _start_mock_control(handler)
    try:
        adapters_dir = tmp_path / "adapters"
        sync = MultiLoraSync(
            url,
            adapters_dir,
            adapters_volume="adapters-vol",
            adapters_prefix="r9",
            codec="safetensors",
            keep=2,
        )
        assert sync.start() == "https://pool.modal.run"

        cfg = {"peft_type": "LORA", "r": 8, "lora_alpha": 16}
        with sync.publish_adapter(
            "tenant-a", 1, adapter_config=cfg, lora_name="tenant-a@@inflight"
        ) as pub:
            pub.submit(
                "layer.0.lora_A.weight", torch.randn(8, 16, dtype=torch.bfloat16)
            )

        assert pub.publication is not None
        assert pub.publication["lora_name"] == "tenant-a@@inflight"
        assert pub.publication["weight_version"] == "1"
        assert pub.publication["path"].startswith(
            "tenant-a/sampler_weights/.v000001-"
        )
        assert len(committed) == 1 and committed[0][0] == "adapters-vol"

        # Snapshot publish has lora_name=None, weight_version=None.
        with sync.publish_adapter(
            "tenant-a", 2, adapter_config=cfg, snapshot=True
        ) as snap:
            snap.submit(
                "layer.0.lora_A.weight", torch.randn(8, 16, dtype=torch.bfloat16)
            )
        assert snap.publication["lora_name"] is None
        assert snap.publication["weight_version"] is None

        # Withdraw calls POST /adapters with withdrawn=True.
        sync.withdraw_adapter("tenant-a", lora_name="tenant-a@@inflight")
        last_method, last_path, last_body = calls[-1]
        assert (last_method, last_path) == ("POST", "/adapters")
        assert last_body["withdrawn"] is True
        assert last_body["lora_name"] == "tenant-a@@inflight"
    finally:
        server.shutdown()
        server.server_close()


def test_gpu_delta_sync_lifecycle_and_commit_ordering(tmp_path, monkeypatch):
    """Verify GpuDeltaSync calls publisher.commit() ONLY after /versions succeeds."""
    events: list[str] = []
    fail_versions = [False]

    def handler(method, path, body):
        events.append(f"http:{method}:{path}")
        if path == "/info":
            return 200, {
                "inference_url": "https://pool.modal.run",
                "capabilities": {"gpu_delta": True},
            }
        if path == "/start":
            return 200, {
                "start_id": "sid-gd",
                "inference_url": "https://pool.modal.run",
            }
        if path == "/versions":
            if fail_versions[0]:
                fail_versions[0] = False
                return 422, {"detail": "engine failed"}
            return 200, {"version": body["version"], "engines": {}}
        return 404, {"detail": "not found"}

    class FakePublishCtx:
        def __init__(self, version, on_publish, out_dir):
            self.version = version
            self._on_publish = on_publish
            self._out_dir = out_dir
            self.announcement = None
            self.metrics = None
            self.submitted = []

        def __enter__(self):
            events.append(f"pub:enter:{self.version}")
            return self

        def submit_bucket(self, bucket):
            self.submitted.extend(bucket)

        def submit(self, name, tensor):
            self.submitted.append((name, tensor))

        def __exit__(self, exc_type, exc, tb):
            if exc_type is not None:
                events.append(f"pub:abort:{self.version}")
                return False
            vdir = self._out_dir / f"v{self.version}"
            vdir.mkdir(parents=True, exist_ok=True)
            if self._on_publish:
                self._on_publish(vdir)
            self.announcement = {"manifest": f"s0/v{self.version}/manifest.json"}
            self.metrics = {"encode_s": 0.1}
            events.append(f"pub:seal:{self.version}")
            return False

    class FakePublisher:
        def __init__(self, *, hf_checkpoint, output_dir, on_publish=None, **_kw):
            self._output_dir = Path(output_dir)
            self._on_publish = on_publish
            self._baseline_captured = False
            self.plan = {"w": {"shape": [4, 4]}}

        def initialize(self):
            events.append("pub:init")

        def capture_baseline(self, it_fn):
            self._baseline_captured = True
            events.append("pub:baseline")

        def publish(self, version):
            return FakePublishCtx(version, self._on_publish, self._output_dir)

        def commit(self):
            events.append("pub:commit")

        def close(self):
            events.append("pub:close")

    fake_mod = MagicMock()
    fake_mod.GpuDeltaPublisher = FakePublisher
    monkeypatch.setitem(__import__("sys").modules, "miles_gpu_delta", MagicMock())
    monkeypatch.setitem(
        __import__("sys").modules, "miles_gpu_delta.trainer", MagicMock()
    )
    monkeypatch.setitem(
        __import__("sys").modules, "miles_gpu_delta.trainer.publisher", fake_mod
    )
    monkeypatch.setattr(
        "stitch.sync.commit_volume",
        lambda vol, **_kw: events.append(f"vol:commit:{vol}"),
    )
    monkeypatch.setattr("stitch.sync.is_mounted_volume_path", lambda _p: True)

    server, url = _start_mock_control(handler)
    try:
        sync = GpuDeltaSync(
            url,
            hf_checkpoint="/checkpoints/m",
            versions_dir=tmp_path / "versions",
            versions_volume="v-vol",
            versions_prefix="run-x",
        )
        assert sync.start() == "https://pool.modal.run"

        with sync.publish(1) as pub:
            pub.submit("w", "fake-tensor")

        assert sync.head_version == 1
        assert pub.announcement == {"manifest": "s0/v1/manifest.json"}
        # Critical ordering: volume commit -> HTTP /versions -> publisher.commit()
        assert events.index("vol:commit:v-vol") < events.index("http:POST:/versions")
        assert events.index("http:POST:/versions") < events.index("pub:commit")

        # If /versions fails, publisher.commit() must NOT be called and head_version stays 1.
        events.clear()
        fail_versions[0] = True
        with pytest.raises(Exception, match="engine failed"):
            with sync.publish(2) as pub2:
                pub2.submit("w", "fake-tensor")
        assert "pub:commit" not in events
        assert sync.head_version == 1

        sync.close()
        assert "pub:close" in events
    finally:
        server.shutdown()
        server.server_close()


def test_multi_lora_sync_attach_codec_auto_commit_and_concurrency(tmp_path):
    torch = pytest.importorskip("torch")
    from concurrent.futures import ThreadPoolExecutor

    codecs_advertised = [["safetensors"]]
    announced: list[dict] = []
    commit_calls = [0]
    lock = threading.Lock()

    def handler(method, path, body):
        if path == "/info":
            return 200, {
                "inference_url": "https://pool.modal.run",
                "capabilities": {
                    "adapters": True,
                    "lora_codecs": list(codecs_advertised[0]),
                },
            }
        if path == "/adapters":
            with lock:
                announced.append(body)
            return 200, {"seq": len(announced), "engines": {}}
        return 404, {"detail": "not found"}

    def custom_commit():
        with lock:
            commit_calls[0] += 1

    server, url = _start_mock_control(handler)
    try:
        adapters_dir = tmp_path / "adapters"
        sync = MultiLoraSync(
            url,
            adapters_dir,
            codec="auto",
            bpxz_min_bytes=0,
            commit=custom_commit,
        )
        # Attach to an externally started pool without calling POST /start.
        sync.attach("sid-external", inference_url="https://pool.modal.run")
        caps = sync.refresh_capabilities()
        assert caps["lora_codecs"] == ["safetensors"]
        assert sync.start_id == "sid-external"

        cfg = {"peft_type": "LORA", "r": 4, "lora_alpha": 4}
        with sync.publish_adapter(
            "tenant-a",
            1,
            adapter_config=cfg,
            extra_files={"version.json": b'{"version":1}'},
        ) as pub:
            pub.submit("layer.0.lora_A.weight", torch.randn(4, 16, dtype=torch.bfloat16))
        assert pub.metrics is not None
        assert pub.metrics["codec"] == "safetensors"
        staged_dir = adapters_dir / pub.publication["path"]
        assert (staged_dir / "adapter_model.safetensors").is_file()
        assert not (staged_dir / "adapter_model.safetensors.bpxz").exists()
        assert (staged_dir / "version.json").read_bytes() == b'{"version":1}'
        assert commit_calls[0] == 1

        # Upgrade capabilities to bpxz0002 -> codec="auto" automatically switches to bpxz.
        codecs_advertised[0] = ["safetensors", "bpxz0002"]
        sync.refresh_capabilities()

        # Publish multiple adapters concurrently to verify thread-safe staging & locking.
        def _pub_one(idx: int) -> str:
            aid = f"tenant-{idx}"
            with sync.publish_adapter(aid, 1, adapter_config=cfg) as p:
                p.submit(
                    "layer.0.lora_A.weight",
                    torch.full((4, 16), float(idx), dtype=torch.bfloat16),
                )
            assert p.metrics is not None
            return str(p.metrics["codec"])

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_pub_one, range(4)))
        assert results == ["bpxz"] * 4
        assert commit_calls[0] == 5
        assert len(announced) == 5
        assert all(call["start_id"] == "sid-external" for call in announced)
    finally:
        server.shutdown()
        server.server_close()
