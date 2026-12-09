from datetime import datetime, timedelta

from fastapi.testclient import TestClient

from ringbreaker.console import create_app
from ringbreaker.live import LiveFeed, cluster_alerts

T0 = datetime(2022, 9, 9, 12, 0)


def alert(i, src, dst, minutes=0, amount=1000.0, score=0.9):
    return {"txn_id": str(i), "ts": (T0 + timedelta(minutes=minutes)).isoformat(), "src": src, "dst": dst,
            "amount": amount, "score": score}


def test_alerts_sharing_accounts_form_one_cluster_and_unrelated_ones_do_not():
    a = [alert(1, "A", "B", 0), alert(2, "B", "C", 5), alert(3, "C", "D", 9),   # a chain
         alert(4, "X", "Y", 3)]                                                 # unrelated, single alert
    cl = cluster_alerts(a)
    assert len(cl) == 1
    c = cl[0]
    assert c["n_edges"] == 3 and c["n_accounts"] == 4 and c["shape"] == "chain"
    roles = {n["id"]: n["role"] for n in c["nodes"]}
    assert c["hub"] in ("B", "C") and c["key"] == "A"  # hub = busiest account
    assert roles["A"] == "source" and roles["D"] == "sink" and roles["B"] == "relay"
    assert cluster_alerts(a, min_edges=1)[0]["n_edges"] >= 1 and len(cluster_alerts(a, min_edges=1)) == 2


def test_cycle_is_recognised_and_reported_with_original_account_ids():
    c = cluster_alerts([alert(1, "A", "B", 0), alert(2, "B", "C", 10), alert(3, "C", "A", 20)])[0]
    assert c["shape"] == "cycle" and set(c["cycles"][0]) <= {"A", "B", "C"}


def test_old_alerts_fall_out_of_the_window():
    a = [alert(1, "A", "B", 0), alert(2, "B", "C", 60 * 30)]  # 30 hours apart
    assert cluster_alerts(a, window_h=24) == []
    assert len(cluster_alerts(a, window_h=48)) == 1


def test_feed_ignores_duplicates_and_incomplete_messages():
    f = LiveFeed()
    assert f.ingest(alert(1, "A", "B"))
    assert not f.ingest(alert(1, "A", "B"))                       # at-least-once redelivery
    assert not f.ingest({"txn_id": "2", "score": 0.9, "alert": True})  # older worker: no transaction fields
    assert f.status()["buffered"] == 1 and f.status()["alerts_seen"] == 1


def test_feed_trims_to_max_alerts():
    f = LiveFeed(max_alerts=3)
    for i in range(5):
        f.ingest(alert(i, "A", f"B{i}", i))
    assert f.status()["buffered"] == 3 and f.recent(10)[0]["txn_id"] == "4"


def test_console_serves_live_clusters_without_a_cases_file():
    f = LiveFeed()
    for a in (alert(1, "A", "B", 0), alert(2, "B", "C", 5)):
        f.ingest(a)
    c = TestClient(create_app(None, f))
    assert c.get("/api/live/status").json()["buffered"] == 2
    clusters = c.get("/api/live/clusters").json()
    assert clusters["total"] == 1
    detail = c.get(f"/api/live/clusters/{clusters['clusters'][0]['key']}").json()
    assert len(detail["edges"]) == 2 and detail["live"] is True
    assert c.get("/api/live/clusters/nope").status_code == 404
    assert c.get("/api/summary").json()["dataset"] == "live only"
