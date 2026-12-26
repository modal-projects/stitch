"""Unit tests for stitch.lora (safetensors writev, PinnedStagingBuffer, BPXZ0002)."""

import json
import struct
import subprocess
import sys

import pytest

from stitch.lora import (
    BPXZ_MAGIC,
    BpxzShardEncoder,
    PinnedStagingBuffer,
    apply_bpxz_delta,
    is_keyframe_lora_dir,
    parse_bpxz_header,
    write_safetensors_file,
    zstd_available,
)


def test_import_stitch_does_not_import_torch_or_numpy():
    code = (
        "import sys, stitch; "
        "assert 'torch' not in sys.modules, 'torch eagerly imported'; "
        "assert 'numpy' not in sys.modules, 'numpy eagerly imported'; "
        "assert hasattr(stitch, 'GpuDeltaSync'); "
        "assert hasattr(stitch, 'LoraSync'); "
        "assert hasattr(stitch, 'MultiLoraSync')"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_write_safetensors_file_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file

    tensors = {
        "layer.0.lora_A.weight": torch.randn(16, 64, dtype=torch.bfloat16),
        "layer.0.lora_B.weight": torch.zeros(64, 16, dtype=torch.bfloat16),
        "layer.1.scale": torch.tensor([1.0, 2.0, 3.0], dtype=torch.float32),
    }
    out = tmp_path / "adapter_model.safetensors"
    write_safetensors_file(out, tensors)

    loaded = load_file(str(out))
    assert set(loaded.keys()) == set(tensors.keys())
    for k, expected in tensors.items():
        assert torch.equal(loaded[k], expected)


def test_pinned_staging_buffer_cpu_roundtrip():
    torch = pytest.importorskip("torch")

    stager = PinnedStagingBuffer()
    stager.reset()
    t1 = torch.arange(32, dtype=torch.bfloat16).reshape(4, 8)
    t2 = torch.randn(16, 16, dtype=torch.float32)
    s1 = stager.stage(t1)
    s2 = stager.stage(t2)
    stager.synchronize()
    assert torch.equal(s1, t1)
    assert torch.equal(s2, t2)
    # Mutating source does not mutate staged copy.
    t1.zero_()
    assert int(s1.sum().item()) > 0


@pytest.mark.skipif(not zstd_available(), reason="zstd backend unavailable")
def test_bpxz0002_keyframe_and_delta_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")

    gen = torch.Generator().manual_seed(42)
    base_a = torch.randn(256, 256, dtype=torch.bfloat16, generator=gen) * 0.02
    base_b = torch.zeros(256, 256, dtype=torch.bfloat16)

    encoder = BpxzShardEncoder(enabled=True, min_bytes=1024, keyframe_interval=4)

    # Step 1: compressed keyframe (zeros + small bf16 compresses very well).
    v1_dir = tmp_path / "v000001"
    v1_dir.mkdir()
    p1, is_kf1 = encoder.write_shard(
        v1_dir,
        "v000001",
        "adapter_model.safetensors",
        {"a": base_a, "b": base_b},
    )
    assert is_kf1 is True
    assert p1.name == "adapter_model.safetensors.bpxz"
    assert is_keyframe_lora_dir(v1_dir) is True

    raw1 = p1.read_bytes()
    assert raw1[:8] == BPXZ_MAGIC
    meta1, st_prefix1, _ = parse_bpxz_header(raw1)
    assert meta1["base_rel"] is None
    decoded1 = apply_bpxz_delta(None, raw1)

    # Reconstruct safetensors from decoded bytes and verify exact bit equality.
    recon1_path = tmp_path / "recon1.safetensors"
    recon1_path.write_bytes(st_prefix1 + decoded1.tobytes())
    (hdr_len,) = struct.unpack("<Q", st_prefix1[:8])
    hdr = json.loads(st_prefix1[8 : 8 + hdr_len])
    assert set(hdr.keys()) == {"a", "b"}
    a_off = hdr["a"]["data_offsets"]
    b_off = hdr["b"]["data_offsets"]
    assert np.array_equal(
        decoded1[a_off[0] : a_off[1]],
        base_a.contiguous().view(torch.uint8).reshape(-1).numpy(),
    )
    assert np.array_equal(
        decoded1[b_off[0] : b_off[1]],
        base_b.contiguous().view(torch.uint8).reshape(-1).numpy(),
    )

    # Step 2: small RL weight update -> BPXZ0002 delta against v000001.
    step2_a = base_a + torch.randn(256, 256, dtype=torch.bfloat16, generator=gen) * 1e-4
    step2_b = base_b + torch.randn(256, 256, dtype=torch.bfloat16, generator=gen) * 1e-4
    v2_dir = tmp_path / "v000002"
    v2_dir.mkdir()
    p2, is_kf2 = encoder.write_shard(
        v2_dir,
        "v000002",
        "adapter_model.safetensors",
        {"a": step2_a, "b": step2_b},
    )
    assert is_kf2 is False
    assert p2.name == "adapter_model.safetensors.bpxz"
    assert is_keyframe_lora_dir(v2_dir) is False

    raw2 = p2.read_bytes()
    meta2, _, _ = parse_bpxz_header(raw2)
    assert meta2["base_rel"] == "../v000001/adapter_model.safetensors.bpxz"
    decoded2 = apply_bpxz_delta(decoded1, raw2)
    assert np.array_equal(
        decoded2[a_off[0] : a_off[1]],
        step2_a.contiguous().view(torch.uint8).reshape(-1).numpy(),
    )
    assert np.array_equal(
        decoded2[b_off[0] : b_off[1]],
        step2_b.contiguous().view(torch.uint8).reshape(-1).numpy(),
    )

    # Reset forces a fresh keyframe on step 3.
    encoder.reset()
    v3_dir = tmp_path / "v000003"
    v3_dir.mkdir()
    _, is_kf3 = encoder.write_shard(
        v3_dir,
        "v000003",
        "adapter_model.safetensors",
        {"a": step2_a, "b": step2_b},
    )
    assert is_kf3 is True
    assert is_keyframe_lora_dir(v3_dir) is True
