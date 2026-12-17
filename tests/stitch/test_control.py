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
    assert reply["open"] is False
    assert (
        reply["head"] == 0 and reply["start_id"] == sid and reply["publication"] == pub0
    )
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
    assert reply["open"] is False
    assert (
        reply["head"] == 5 and reply["start_id"] == sid and reply["publication"] == pub5
    )
    opened = restarted.open("late-joiner", 5, sid)
    assert opened["open"] is True
    assert restarted.status()["serving"] == {5: 1}


def test_adapter_publish_barrier_simultaneous_inflight_snapshot_and_fault_isolation():
    saved: dict = {}
    service = ControlService(_clocks(lease=2.0, patience=2.0), on_state=saved.update)
    service.started = time.monotonic() - 3.0
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    assert saved["adapters_active"] is True
    assert saved["inflight_adapters"] == {}

    # Engine must sync adapters_id before opening.
    r0 = service.open("e1", -1, None)
    assert r0["open"] is False and r0["adapters_active"] is True
    assert r0["adapter_hints"] is None
    assert r0["inflight_adapters"] == {}
    aid = r0["adapters_id"]
    r1 = service.open("e1", -1, sid, adapters_seq=0, adapters_id=aid)
    assert r1["open"] is True

    # Inflight publish waits until engine reports adapters_synced and persists inflight_adapters.
    out: dict = {}
    t = threading.Thread(
        target=lambda: out.setdefault(
            "inflight",
            service.publish_adapter(
                path="/adapters/m1/sampler_weights/.v1.c1",
                lora_name="m1@@inflight",
                weight_version="1",
                withdrawn=False,
                start_version=-1,
                start_id=sid,
            ),
        )
    )
    t.start()
    nxt = service.next("e1", -1, -1, sid, adapters_seq=0, adapters_id=aid)
    assert nxt["adapters_seq"] == 1
    assert nxt["adapter_hints"] == [
        {
            "path": "/adapters/m1/sampler_weights/.v1.c1",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        }
    ]
    assert "inflight_adapters" not in nxt
    assert service.adapters_synced("e1", 1, aid, sid) == {}
    t.join(timeout=2)
    assert out["inflight"]["seq"] == 1 and out["inflight"]["engines"] == 1
    assert saved["inflight_adapters"] == {
        "m1@@inflight": {
            "path": "/adapters/m1/sampler_weights/.v1.c1",
            "weight_version": "1",
        }
    }

    # Snapshot publish succeeds on the SAME pool without mutating inflight_adapters.
    t_snap = threading.Thread(
        target=lambda: out.setdefault(
            "snap",
            service.publish_adapter(
                path="/adapters/m2/sampler_weights/snap1",
                withdrawn=False,
                start_version=-1,
                start_id=sid,
            ),
        )
    )
    t_snap.start()
    nxt_snap = service.next("e1", -1, -1, sid, adapters_seq=1, adapters_id=aid)
    assert nxt_snap["adapters_seq"] == 2
    assert nxt_snap["adapter_hints"] == [
        {
            "path": "/adapters/m2/sampler_weights/snap1",
            "lora_name": None,
            "weight_version": None,
            "withdrawn": False,
        }
    ]
    assert service.adapters_synced("e1", 2, aid, sid) == {}
    t_snap.join(timeout=2)
    assert out["snap"]["seq"] == 2 and out["snap"]["lora_name"] is None
    assert list(saved["inflight_adapters"]) == ["m1@@inflight"]

    # Bad inflight adapter error fails ONLY that publish_adapter call, rolls back inflight_adapters,
    # and keeps engine open and healthy.
    err: dict = {}

    def bad_pub():
        try:
            service.publish_adapter(
                path="/adapters/bad/sampler_weights/.v1.c1",
                lora_name="bad@@inflight",
                weight_version="1",
                withdrawn=False,
                start_version=-1,
                start_id=sid,
            )
        except Failed as exc:
            err["exc"] = exc

    t2 = threading.Thread(target=bad_pub)
    t2.start()
    nxt2 = service.next("e1", -1, -1, sid, adapters_seq=2, adapters_id=aid)
    assert nxt2["adapters_seq"] == 3
    assert (
        service.adapters_synced(
            "e1", 3, aid, sid, errors={"bad@@inflight": "rank too large"}
        )
        == {}
    )
    t2.join(timeout=2)
    assert isinstance(err.get("exc"), Failed)
    assert "bad@@inflight" in str(err["exc"])
    assert "bad@@inflight" not in saved["inflight_adapters"]
    assert service.status()["serving"] == {-1: 1}
    # Rollback emits a compensating withdrawal hint (seq=4) so engines that succeeded never keep bad@@inflight.
    nxt_rb = service.next("e1", -1, -1, sid, adapters_seq=3, adapters_id=aid)
    assert nxt_rb["adapters_seq"] == 4
    assert nxt_rb["adapter_hints"] == [
        {
            "path": None,
            "lora_name": "bad@@inflight",
            "weight_version": None,
            "withdrawn": True,
        }
    ]
    assert service.adapters_synced("e1", 4, aid, sid) == {}

    # Failing update to an EXISTING inflight adapter rolls back to its previous version!
    err2: dict = {}

    def bad_update_existing():
        try:
            service.publish_adapter(
                path="/adapters/m1/sampler_weights/.v2.bad",
                lora_name="m1@@inflight",
                weight_version="2",
                withdrawn=False,
                start_version=-1,
                start_id=sid,
            )
        except Failed as exc:
            err2["exc"] = exc

    t3 = threading.Thread(target=bad_update_existing)
    t3.start()
    nxt3 = service.next("e1", -1, -1, sid, adapters_seq=4, adapters_id=aid)
    assert nxt3["adapters_seq"] == 5
    service.adapters_synced("e1", 5, aid, sid, errors={"m1@@inflight": "corrupt"})
    t3.join(timeout=2)
    assert isinstance(err2.get("exc"), Failed)
    assert saved["inflight_adapters"]["m1@@inflight"] == {
        "path": "/adapters/m1/sampler_weights/.v1.c1",
        "weight_version": "1",
    }
    # Rollback emits a compensating hint (seq=6) restoring v1 on any engine that applied v2.
    nxt_rb2 = service.next("e1", -1, -1, sid, adapters_seq=5, adapters_id=aid)
    assert nxt_rb2["adapters_seq"] == 6
    assert nxt_rb2["adapter_hints"] == [
        {
            "path": "/adapters/m1/sampler_weights/.v1.c1",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        }
    ]

    # Restarted Control restores adapters_active + inflight_adapters + snapshots and forces a full sync (hints=None).
    restarted = ControlService(_clocks(lease=2.0), state=dict(saved))
    r_after = restarted.next("e1", -1, -1, sid, adapters_seq=6, adapters_id=aid)
    assert r_after["adapters_active"] is True
    assert r_after["adapters_id"] != aid
    assert r_after["adapter_hints"] is None
    assert r_after["inflight_adapters"] == {
        "m1@@inflight": {
            "path": "/adapters/m1/sampler_weights/.v1.c1",
            "weight_version": "1",
        }
    }
    assert r_after["snapshots"] == ["/adapters/m2/sampler_weights/snap1"]


def test_publish_adapter_validation_rules():
    service = ControlService(_clocks(lease=2.0))
    sid = service.start(-1, {"kind": "adapters"})["start_id"]

    # Missing path when not withdrawn
    with pytest.raises(Refused, match="path is required"):
        service.publish_adapter(
            path=None, lora_name="m1@@inflight", weight_version="1", start_id=sid
        )
    # Missing weight_version when lora_name is set and not withdrawn
    with pytest.raises(Refused, match="weight_version is required"):
        service.publish_adapter(
            path="/adapters/m1/.v1",
            lora_name="m1@@inflight",
            weight_version=None,
            start_id=sid,
        )
    # Withdrawn requires at least one of lora_name or path
    with pytest.raises(Refused, match="at least one of lora_name or path"):
        service.publish_adapter(withdrawn=True, start_id=sid)
    # Blank/empty strings are refused
    with pytest.raises(Refused, match="path must be a non-empty string"):
        service.publish_adapter(path="   ", start_id=sid)
    with pytest.raises(Refused, match="lora_name must be a non-empty string"):
        service.publish_adapter(
            path="/adapters/m1/.v1", lora_name="", weight_version="1", start_id=sid
        )
    with pytest.raises(Refused, match="weight_version must be a non-empty string"):
        service.publish_adapter(
            path="/adapters/m1/.v1",
            lora_name="m1@@inflight",
            weight_version="",
            start_id=sid,
        )
    with pytest.raises(Refused, match="start_id is required"):
        service.publish_adapter(path="/adapters/m1/.v1", start_id="")


def test_next_uses_adapters_seen_so_listen_does_not_requeue_hints():
    service = ControlService(_clocks(lease=0.05))
    start_id = service.start(-1, publication={"kind": "adapters"})["start_id"]
    opened = service.open("e1", -1, start_id)
    aid = opened["adapters_id"]
    service.open("e1", -1, start_id, adapters_seq=0, adapters_id=aid)

    # Publish adapter 1 in the background (barrier waits for adapters_synced).
    results = []
    t = threading.Thread(
        target=lambda: results.append(
            service.publish_adapter(
                path="/adapters/m1/.v1",
                lora_name="m1@@inflight",
                weight_version="1",
                withdrawn=False,
                start_version=-1,
                start_id=start_id,
            )
        )
    )
    t.start()
    time.sleep(0.08)

    # Engine sees seq=1 via next(), then calls next() again while still applying seq=1
    # (adapters_seq=0, adapters_seen=1): Control must not replay m1's hint.
    r1 = service.next("e1", -1, -1, start_id, adapters_seq=0, adapters_id=aid)
    assert r1["adapters_seq"] == 1
    assert r1["adapter_hints"] == [
        {
            "path": "/adapters/m1/.v1",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        }
    ]

    r2 = service.next(
        "e1",
        -1,
        -1,
        start_id,
        adapters_seq=0,
        adapters_id=aid,
        adapters_seen=1,
        adapters_seen_id=aid,
    )
    assert r2["adapters_seq"] == 1
    assert r2["adapter_hints"] == []

    service.adapters_synced("e1", 1, aid, start_id)
    t.join(timeout=2.0)
    assert len(results) == 1 and results[0]["seq"] == 1


def test_report_load_and_serving_aggregate():
    service = ControlService(_clocks(lease=5.0))
    start_id = service.start(0, publication={"k": 1})["start_id"]
    service.open("e1", 0, start_id)
    service.open("e2", 0, start_id)
    # Catching-up engine (not open) is excluded from serving() and load().
    service.open("e3", -1, start_id)

    assert service.serving() == 2
    assert service.load() is None

    service.report_load("e1", {"running": 10, "queued": 2, "slots": 16})
    service.report_load("e2", {"running": 14, "queued": 0, "slots": 16})
    service.report_load("e3", {"running": 1, "queued": 0, "slots": 16})
    assert service.load() == {"running": 24, "queued": 2, "slots": 32}


def test_start_adapters_idempotent_returns_same_start_id():
    persisted: list[dict] = []
    service = ControlService(_clocks(lease=2.0), on_state=persisted.append)
    first = service.start(-1, {"kind": "adapters"})
    sid = first["start_id"]
    assert first["head"] == -1
    assert first["adapters_active"] is True
    assert first["inflight_adapters"] == {}
    assert len(persisted) == 1

    # Engine opens under the initial start_id.
    r0 = service.open("e1", -1, None)
    aid = r0["adapters_id"]
    assert service.open("e1", -1, sid, adapters_seq=0, adapters_id=aid)["open"] is True

    # Repeat /start with matching (version=-1, kind="adapters") is idempotent and preserves open engines.
    second = service.start(-1, {"kind": "adapters"})
    assert second["start_id"] == sid
    assert second["head"] == -1
    assert second["adapters_active"] is True
    assert second["serving"] == {-1: 1}
    assert len(persisted) == 1
    assert "exit" not in service.next(
        "e1", -1, -1, sid, adapters_seq=0, adapters_id=aid
    )


def test_start_adapters_refuses_kind_and_version_mismatch():
    fresh = ControlService(_clocks(lease=2.0))
    sid = fresh.start(-1, {"kind": "adapters"})["start_id"]
    with pytest.raises(Refused, match="version -1.*version 0"):
        fresh.start(0, {"kind": "adapters"})
    with pytest.raises(Refused, match="adapters.*'lora'"):
        fresh.start(0, {"kind": "lora", "lora_name": "m", "path": "v0"})
    with pytest.raises(Refused, match="adapters.*None"):
        fresh.start(0, {"manifest": "m0"})
    with pytest.raises(Refused, match="adapters.*None"):
        fresh.start(-1, None)
    assert fresh.start_id == sid

    # Active non-adapters pool rejects switching to adapters, while still supporting resume.
    lora_run = ControlService(_clocks(lease=2.0))
    sid_lora = lora_run.start(0, {"kind": "lora", "lora_name": "m", "path": "v0"})[
        "start_id"
    ]
    with pytest.raises(Refused, match="'lora'.*adapters"):
        lora_run.start(-1, {"kind": "adapters"})
    resumed_sid = lora_run.start(0, {"kind": "lora", "lora_name": "m", "path": "v0"})[
        "start_id"
    ]
    assert resumed_sid != sid_lora


def test_start_adapters_idempotency_and_conflicts_survive_control_restart():
    saved: dict = {}
    service = ControlService(_clocks(lease=2.0), on_state=saved.update)
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    assert saved == {
        "start_version": -1,
        "start_id": sid,
        "head": -1,
        "publication": {"kind": "adapters"},
        "adapters_active": True,
        "inflight_adapters": {},
        "snapshots": [],
    }

    restarted = ControlService(_clocks(lease=2.0), state=dict(saved))
    repeated = restarted.start(-1, {"kind": "adapters"})
    assert repeated["start_id"] == sid
    assert repeated["adapters_active"] is True

    with pytest.raises(Refused, match="version -1.*version 0"):
        restarted.start(0, {"kind": "adapters"})
    with pytest.raises(Refused, match="adapters.*'lora'"):
        restarted.start(0, {"kind": "lora", "lora_name": "m", "path": "v0"})


def test_concurrent_start_adapters_returns_single_start_id():
    service = ControlService(_clocks(lease=2.0))
    barrier = threading.Barrier(4)
    start_ids: list[str] = []
    lock = threading.Lock()

    def caller():
        barrier.wait()
        reply = service.start(-1, {"kind": "adapters"})
        with lock:
            start_ids.append(reply["start_id"])

    threads = [threading.Thread(target=caller) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=2)
    assert len(start_ids) == 4
    assert len(set(start_ids)) == 1


def test_concurrent_multi_trainer_publish_adapters_isolates_coalesced_errors():
    service = ControlService(_clocks(lease=2.0, patience=2.0))
    service.started = time.monotonic() - 3.0
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    aid = service.open("e1", -1, None)["adapters_id"]
    assert service.open("e1", -1, sid, adapters_seq=0, adapters_id=aid)["open"] is True

    # Trainer A publishes a bad inflight adapter (seq=1) and Trainer B publishes a healthy inflight
    # adapter (seq=2) + Trainer S publishes a bad snapshot (seq=3) concurrently before e1 polls next().
    outcomes: dict[str, object] = {}

    def pub(name: str, **kwargs):
        try:
            outcomes[name] = service.publish_adapter(
                withdrawn=False, start_version=-1, start_id=sid, **kwargs
            )
        except Exception as exc:
            outcomes[name] = exc

    ta = threading.Thread(
        target=pub,
        kwargs={
            "name": "a",
            "path": "/adapters/r1/bad_a/sampler_weights/.v1.c1",
            "lora_name": "bad_a@@inflight",
            "weight_version": "1",
        },
    )
    tb = threading.Thread(
        target=pub,
        kwargs={
            "name": "b",
            "path": "/adapters/r1/good_b/sampler_weights/.v1.c1",
            "lora_name": "good_b@@inflight",
            "weight_version": "1",
        },
    )
    ts = threading.Thread(
        target=pub,
        kwargs={
            "name": "snap_bad",
            "path": "/adapters/r1/snap_bad/sampler_weights/s1",
        },
    )
    ta.start()
    while service.adapters_seq < 1:
        time.sleep(0.005)
    tb.start()
    while service.adapters_seq < 2:
        time.sleep(0.005)
    ts.start()
    while service.adapters_seq < 3:
        time.sleep(0.005)

    nxt = service.next("e1", -1, -1, sid, adapters_seq=0, adapters_id=aid)
    assert nxt["adapters_seq"] == 3
    assert [h["lora_name"] or h["path"] for h in nxt["adapter_hints"]] == [
        "bad_a@@inflight",
        "good_b@@inflight",
        "/adapters/r1/snap_bad/sampler_weights/s1",
    ]
    assert (
        service.adapters_synced(
            "e1",
            3,
            aid,
            sid,
            errors={
                "bad_a@@inflight": "rank too large",
                "snap_bad/sampler_weights/s1": "missing dir",
            },
        )
        == {}
    )
    ta.join(timeout=2)
    tb.join(timeout=2)
    ts.join(timeout=2)
    assert isinstance(outcomes["a"], Failed)
    assert "bad_a@@inflight" in str(outcomes["a"])
    assert "missing dir" not in str(outcomes["a"])
    assert isinstance(outcomes["b"], dict)
    assert outcomes["b"]["seq"] == 2 and outcomes["b"]["engines"] == 1
    assert isinstance(outcomes["snap_bad"], Failed)
    assert "missing dir" in str(outcomes["snap_bad"])
    assert "rank too large" not in str(outcomes["snap_bad"])

    # Rollbacks for bad_a and snap_bad emitted compensating withdrawal hints (seq 4 & 5); drain them first.
    nxt_rb = service.next("e1", -1, -1, sid, adapters_seq=3, adapters_id=aid)
    assert nxt_rb["adapters_seq"] == 5
    assert service.adapters_synced("e1", 5, aid, sid) == {}

    # Deduplication keeps ONLY the latest hint per lora_name when multiple updates coalesce.
    outcomes.clear()
    tc = threading.Thread(
        target=pub,
        kwargs={
            "name": "c",
            "path": "/adapters/r1/m_dup/sampler_weights/.v1.c1",
            "lora_name": "m_dup@@inflight",
            "weight_version": "1",
        },
    )
    td = threading.Thread(
        target=pub,
        kwargs={
            "name": "d",
            "path": "/adapters/r1/m_dup/sampler_weights/.v2.c2",
            "lora_name": "m_dup@@inflight",
            "weight_version": "2",
        },
    )
    tc.start()
    while service.adapters_seq < 6:
        time.sleep(0.005)
    td.start()
    while service.adapters_seq < 7:
        time.sleep(0.005)

    nxt2 = service.next("e1", -1, -1, sid, adapters_seq=5, adapters_id=aid)
    assert nxt2["adapters_seq"] == 7
    assert nxt2["adapter_hints"] == [
        {
            "path": "/adapters/r1/m_dup/sampler_weights/.v2.c2",
            "lora_name": "m_dup@@inflight",
            "weight_version": "2",
            "withdrawn": False,
        }
    ]
    service.adapters_synced("e1", 7, aid, sid)
    tc.join(timeout=2)
    td.join(timeout=2)
    assert isinstance(outcomes["c"], dict) and isinstance(outcomes["d"], dict)


def test_continuous_multi_trainer_adapter_progress_resets_patience():
    service = ControlService(_clocks(lease=2.0, patience=0.12))
    service.started = time.monotonic() - 3.0
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    aid = service.open("e1", -1, None)["adapters_id"]
    assert service.open("e1", -1, sid, adapters_seq=0, adapters_id=aid)["open"] is True

    threads = []
    for idx in range(1, 3):
        t = threading.Thread(
            target=service.publish_adapter,
            kwargs={
                "path": f"/adapters/m{idx}/sampler_weights/.v1.c1",
                "lora_name": f"m{idx}@@inflight",
                "weight_version": "1",
                "withdrawn": False,
                "start_version": -1,
                "start_id": sid,
            },
        )
        t.start()
        threads.append(t)
    while service.adapters_seq < 2:
        time.sleep(0.005)

    # Engine stays behind head (seq=1 < 2, then seq=2 < 3) for longer than patience total,
    # but keeps making forward progress on adapters_seq so it must not be evicted.
    time.sleep(0.07)
    assert service.adapters_synced("e1", 1, aid, sid) == {}
    t3 = threading.Thread(
        target=service.publish_adapter,
        kwargs={
            "path": "/adapters/m3/sampler_weights/.v1.c1",
            "lora_name": "m3@@inflight",
            "weight_version": "1",
            "withdrawn": False,
            "start_version": -1,
            "start_id": sid,
        },
    )
    t3.start()
    threads.append(t3)
    while service.adapters_seq < 3:
        time.sleep(0.005)
    time.sleep(0.07)
    assert service.adapters_synced("e1", 2, aid, sid) == {}
    assert service.status()["serving"] == {-1: 1}

    # Now stall e1 without advancing past seq=2: once patience elapses, barrier sweeps/evicts e1 and unblocks.
    for t in threads:
        t.join(timeout=2)
        assert not t.is_alive()
    assert "exit" in service.next("e1", -1, -1, sid, adapters_seq=2, adapters_id=aid)


def test_status_reports_serving_gpu_counts_and_survives_heartbeat():
    service = ControlService(_clocks(lease=5.0))
    sid = service.start(0, {"m": 0})["start_id"]
    assert service.status()["gpus"] == {}

    # Catching-up engine records its GPU but is only counted in gpus once serving.
    assert service.open("e1", -1, None, gpu="NVIDIA B300 SXM6 AC")["open"] is False
    assert service.status()["gpus"] == {}

    # Opening without repeating gpu preserves previously reported gpu.
    assert service.open("e1", 0, sid)["open"] is True
    assert service.open("e2", 0, sid, gpu="NVIDIA B300 SXM6 AC")["open"] is True
    assert service.open("e3", 0, sid, gpu="NVIDIA H200")["open"] is True
    assert service.open("e4", 0, sid)["open"] is True  # legacy engine without gpu
    assert service.status()["gpus"] == {"NVIDIA B300 SXM6 AC": 2, "NVIDIA H200": 1}

    # Leaving removes the engine from gpus telemetry.
    service.leave("e2")
    assert service.status()["gpus"] == {"NVIDIA B300 SXM6 AC": 1, "NVIDIA H200": 1}

    # After a Control restart, next() repopulates gpu telemetry for already-open engines.
    restarted = ControlService(_clocks(lease=5.0))
    restarted.status(start_version=0, start_id=sid, head=0, publication={"m": 0})
    restarted.next("e1", 0, 0, sid, gpu="NVIDIA B300 SXM6 AC")
    assert restarted.status()["gpus"] == {"NVIDIA B300 SXM6 AC": 1}


def test_status_exposes_engines_list_and_adapters_active():
    service = ControlService(_clocks(lease=5.0))
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    aid = service.open("e1", -1, None, gpu="NVIDIA B200")["adapters_id"]
    assert (
        service.open("e1", -1, sid, adapters_seq=0, adapters_id=aid, gpu="NVIDIA B200")[
            "open"
        ]
        is True
    )
    service.next("e1", -1, -1, sid, busy=True, adapters_seq=0, adapters_id=aid)
    assert service.open("e2", -1, None, gpu="NVIDIA H200")["open"] is False

    st = service.status()
    assert st["adapters_active"] is True
    assert st["inflight_adapters"] == {}
    assert "mode" not in st
    assert "adapters_mode" not in st
    assert st["serving"] == {-1: 1}
    assert st["catching_up"] == 1
    assert st["gpus"] == {"NVIDIA B200": 1}
    assert st["engines"] == [
        {
            "id": "e1",
            "state": "serving",
            "gpu": "NVIDIA B200",
            "busy": True,
            "version": -1,
            "adapters_seq": 0,
        },
        {
            "id": "e2",
            "state": "catching_up",
            "gpu": "NVIDIA H200",
            "busy": False,
            "version": -1,
            "adapters_seq": 0,
        },
    ]


def test_restart_same_version_retires_different_publication_but_keeps_same():
    service = ControlService(_clocks(lease=2.0))
    pub_a = {"manifest": "sA/weight_v000001/manifest.json"}
    sid_a = service.start(0, pub_a)["start_id"]
    assert service.open("e1", 0, sid_a)["open"] is True

    # Restarting at the same version 0 with a different publication must retire e1.
    pub_b = {"manifest": "sB/weight_v000001/manifest.json"}
    service.start(0, pub_b)
    assert "exit" in service.next("e1", 0, 0, sid_a)
    assert "exit" in service.open("e-late-old", 0, sid_a)

    # Restarting at version 0 with no publication (same HF base) keeps engines open.
    service2 = ControlService(_clocks(lease=2.0))
    sid_0 = service2.start(0, None)["start_id"]
    assert service2.open("e2", 0, sid_0)["open"] is True
    service2.start(0, None)
    assert "exit" not in service2.next("e2", 0, 0, sid_0)


def test_anchor_invariant_resume_retires_lagging_gpu_delta_but_keeps_fresh_and_lora():
    service = ControlService(_clocks(lease=2.0))
    pub_a = {"manifest": "sA/weight_v000001/manifest.json"}
    sid_a = service.start(1, pub_a)["start_id"]
    assert service.open("e-lagging", 1, sid_a)["open"] is True
    assert service.open("e-fresh", -1, None)["open"] is False

    # Resuming a gpu-delta run at a higher version with a new stream retires lagging old-stream engines,
    # while keeping fresh engines still on the HF base checkpoint.
    pub_b = {"manifest": "sB/weight_v000001/manifest.json"}
    service.start(3, pub_b)
    assert "exit" in service.next("e-lagging", 1, 1, sid_a)
    assert "exit" in service.open("e-late-lagging", 1, sid_a)
    fresh = service.open("e-fresh", -1, None)
    assert "exit" not in fresh and fresh["head"] == 3 and fresh["publication"] == pub_b

    # Self-contained LoRA adapters do not require retiring lagging engines on resume.
    lora_svc = ControlService(_clocks(lease=2.0))
    lora_a = {"kind": "lora", "lora_name": "m", "path": "weight_v000001"}
    sid_la = lora_svc.start(1, lora_a)["start_id"]
    assert lora_svc.open("e-lora", 1, sid_la)["open"] is True
    lora_b = {"kind": "lora", "lora_name": "m", "path": "weight_v000003"}
    lora_svc.start(3, lora_b)
    nxt = lora_svc.next("e-lora", 1, 1, sid_la)
    assert "exit" not in nxt and nxt["head"] == 3 and nxt["publication"] == lora_b


def test_publish_persistence_failure_does_not_advance_in_memory_head():
    persisted: dict = {}
    fail_once = {"fail": True}

    def on_state(snapshot: dict) -> None:
        if snapshot["head"] == 1 and fail_once["fail"]:
            fail_once["fail"] = False
            raise RuntimeError("transient Dict write error")
        persisted.clear()
        persisted.update(snapshot)

    service = ControlService(_clocks(lease=0.02), on_state=on_state)
    service.started = time.monotonic() - 1.0
    sid = service.start(0, {"m": 0})["start_id"]
    with pytest.raises(RuntimeError, match="transient Dict write error"):
        service.publish(1, 0, 0, sid, {"m": 1})
    assert service.head == 0 and persisted["head"] == 0

    # Retrying publish(1) must now persist head=1 cleanly.
    reply = service.publish(1, 0, 0, sid, {"m": 1})
    assert reply["version"] == 1 and service.head == 1 and persisted["head"] == 1


def test_partial_adapter_rejection_emits_compensating_rollback_to_healthy_engine():
    service = ControlService(_clocks(lease=2.0, patience=2.0))
    service.started = time.monotonic() - 3.0
    sid = service.start(-1, {"kind": "adapters"})["start_id"]
    aid = service.open("eA", -1, None)["adapters_id"]
    assert service.open("eA", -1, sid, adapters_seq=0, adapters_id=aid)["open"] is True
    assert service.open("eB", -1, sid, adapters_seq=0, adapters_id=aid)["open"] is True

    # Publish v1 cleanly to both engines.
    t1 = threading.Thread(
        target=lambda: service.publish_adapter(
            path="/adapters/m1/sampler_weights/.v1",
            lora_name="m1@@inflight",
            weight_version="1",
            start_version=-1,
            start_id=sid,
        )
    )
    t1.start()
    while service.adapters_seq < 1:
        time.sleep(0.005)
    service.adapters_synced("eA", 1, aid, sid)
    service.adapters_synced("eB", 1, aid, sid)
    t1.join(timeout=2)

    # Publish v2: eA succeeds, eB rejects -> Control rolls back and emits compensating hint restoring v1.
    err: dict = {}

    def pub_v2():
        try:
            service.publish_adapter(
                path="/adapters/m1/sampler_weights/.v2",
                lora_name="m1@@inflight",
                weight_version="2",
                start_version=-1,
                start_id=sid,
            )
        except Failed as exc:
            err["exc"] = exc

    t2 = threading.Thread(target=pub_v2)
    t2.start()
    while service.adapters_seq < 2:
        time.sleep(0.005)
    service.adapters_synced("eA", 2, aid, sid)
    service.adapters_synced("eB", 2, aid, sid, errors={"m1@@inflight": "bad shard"})
    t2.join(timeout=2)
    assert isinstance(err.get("exc"), Failed)

    nxt_a = service.next("eA", -1, -1, sid, adapters_seq=2, adapters_id=aid)
    assert nxt_a["adapters_seq"] == 3
    assert nxt_a["adapter_hints"] == [
        {
            "path": "/adapters/m1/sampler_weights/.v1",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
            "withdrawn": False,
        }
    ]
