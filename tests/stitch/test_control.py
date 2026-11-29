import threading
import time

import pytest

from stitch.control import Clocks, ControlService, Failed, Refused


def _clocks(**overrides) -> Clocks:
    return Clocks(**({"patience": 0.6, "lease": 0.15, "idle": 0.2} | overrides))


def test_start_open_publish_barrier_and_stats():
    service = ControlService(_clocks(lease=2.0, patience=2.0))
    pub0 = {"manifest": "s0/weight_v000000/manifest.json"}
    pub1 = {"manifest": "s0/weight_v000001/manifest.json"}
    started = service.start(0, pub0)
    sid = started["start_id"]

    # Fresh engine opens after catching up to v0.
    reply = service.open("e1", -1, None)
    assert reply == {"open": False, "head": 0, "start_id": sid, "publication": pub0}
    opened = service.open("e1", 0, sid)
    assert opened["open"] is True
    assert service.status()["serving"] == {0: 1}

    # Publish v1 waits until e1 reports served.
    result = {}

    def publisher():
        result["reply"] = service.publish(1, 0, 0, sid, pub1)

    thread = threading.Thread(target=publisher)
    thread.start()

    nxt = service.next("e1", 0, 0, sid, busy=True)
    assert nxt["head"] == 1 and nxt["publication"] == pub1
    assert service.served("e1", 1, {"apply_s": 0.02}, sid) == {}
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert result["reply"]["version"] == 1
    assert result["reply"]["engines"]["e1"] == {
        "version": 1,
        "stats": {"apply_s": 0.02},
    }


def test_publish_refuses_wrong_start_or_non_head_base():
    service = ControlService(_clocks(lease=0.02))
    sid = service.start(0, {"m": 0})["start_id"]
    with pytest.raises(Refused, match="another start"):
        service.publish(1, 0, 0, "wrong-sid", {"m": 1})
    with pytest.raises(Refused, match="does not follow"):
        service.publish(2, 1, 0, sid, {"m": 2})


def test_every_open_engine_failing_raises_failed():
    service = ControlService(_clocks(lease=0.5, patience=0.5))
    service.started = time.monotonic() - 1.0
    sid = service.start(0, {"m": 0})["start_id"]
    assert service.open("e1", 0, sid)["open"] is True

    error = {}

    def publisher():
        try:
            service.publish(1, 0, 0, sid, {"m": 1})
        except Failed as exc:
            error["exc"] = exc

    thread = threading.Thread(target=publisher)
    thread.start()
    time.sleep(0.05)
    service.fail("e1", 1)
    thread.join(timeout=2)
    assert isinstance(error.get("exc"), Failed)


def test_restart_recovery_from_status_poll_and_resume_retires_ahead_engines():
    service = ControlService(_clocks(lease=0.03))
    pub3 = {"manifest": "s0/weight_v000003/manifest.json"}
    st = service.status(start_version=3, start_id="sid-a", head=3, publication=pub3)
    assert st["head"] == 3
    reply = service.open("e1", 3, "sid-a")
    assert reply["open"] is True and reply["publication"] == pub3

    # Engine at v5 from an earlier start must exit when run resumes at v3.
    service2 = ControlService(_clocks(lease=0.03))
    sid_b = service2.start(3, pub3)["start_id"]
    assert "exit" in service2.open("e-old", 5, "sid-a")
    assert service2.open("e-new", 3, sid_b)["open"] is True


def test_is_idle_respects_active_engine_busy_flag():
    service = ControlService(_clocks(lease=1.0, idle=0.05))
    sid = service.start(0, {"m": 0})["start_id"]
    assert service.open("e1", 0, sid)["open"] is True

    # Mark e1 busy via heartbeat, let trainer_heard expire past clocks.idle.
    service.next("e1", 0, 0, sid, busy=True)
    service.trainer_heard = time.monotonic() - 1.0
    assert service.is_idle() is False

    # Once e1 reports idle (busy=False), the pool may scale to zero.
    service.next("e1", 0, 0, sid, busy=False)
    assert service.is_idle() is True


def test_behind_engine_past_patience_is_ended_so_barrier_unblocks():
    service = ControlService(_clocks(lease=2.0, patience=0.1))
    service.started = time.monotonic() - 3.0
    sid = service.start(0, {"m": 0})["start_id"]
    assert service.open("slow", 0, sid)["open"] is True
    assert service.open("fast", 0, sid)["open"] is True

    result = {}

    def publisher():
        result["reply"] = service.publish(1, 0, 0, sid, {"m": 1})

    thread = threading.Thread(target=publisher)
    thread.start()
    time.sleep(0.02)
    service.served("fast", 1, {"apply_s": 0.01}, sid)
    thread.join(timeout=3)
    assert not thread.is_alive()
    assert list(result["reply"]["engines"]) == ["fast"]
    assert "exit" in service.next("slow", 0, 1, sid, busy=False)


def test_control_restart_restores_head_for_late_joiner():
    saved: dict = {}
    service = ControlService(_clocks(lease=2.0), on_state=saved.update)
    pub5 = {"kind": "lora", "lora_name": "miles_lora", "path": "miles_lora_v5"}
    sid = service.start(0, {"kind": "lora", "lora_name": "miles_lora", "path": "v0"})[
        "start_id"
    ]
    service.publish(5, 0, 0, sid, pub5)

    # Fresh ControlService after container restart immediately serves head=5 to a late joiner.
    restarted = ControlService(_clocks(lease=2.0), state=dict(saved))
    reply = restarted.open("late-joiner", -1, None)
    assert reply == {"open": False, "head": 5, "start_id": sid, "publication": pub5}
    opened = restarted.open("late-joiner", 5, sid)
    assert opened["open"] is True
    assert restarted.status()["serving"] == {5: 1}
