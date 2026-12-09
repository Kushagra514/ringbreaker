"""Investigator console: a read-only web UI over the case files written by `ringbreaker rings`.

    ringbreaker console --cases reports/rings/sim_upi.cases.json
    ringbreaker console --live-brokers localhost:19092          # live alert clusters from the `alerts` topic

The queue lists rings by risk; opening one shows the money-flow graph, the time-ordered
transactions, and the model's top reasons for each. Ground-truth labels are shown only because
this runs on research data; a production console would not have them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from .live import LiveFeed

STATIC = Path(__file__).parent / "static"


def create_app(cases_path: str | None = None, live: LiveFeed | None = None) -> FastAPI:
    path = Path(cases_path or os.environ.get("RINGS_CASES", "")) if (cases_path or os.environ.get("RINGS_CASES")) else None
    if path is not None and not path.is_file():
        raise RuntimeError(f"cases file not found: {path!s} (run `ringbreaker rings` first, set RINGS_CASES)")
    if path is None and live is None:
        raise RuntimeError("nothing to show: pass --cases (batch rings) and/or --live-brokers (live alerts)")
    data = json.loads(path.read_text()) if path else {"dataset": "live only", "generated": "", "params": {
        "edge_threshold": 0.0, "delta_h": 0.0, "min_edges": 0}, "alert_threshold": 0.0, "rings": []}
    rings = {r["id"]: r for r in data["rings"]}
    app = FastAPI(title="RingBreaker console")

    def brief(r: dict) -> dict:
        return {k: r[k] for k in ("id", "shape", "n_edges", "n_accounts", "start", "end", "duration_h", "total_amount",
                                  "max_score", "top3_score", "n_alerts", "purity")}

    @app.get("/api/summary")
    def summary() -> dict:
        shapes: dict[str, int] = {}
        for r in rings.values():
            shapes[r["shape"]] = shapes.get(r["shape"], 0) + 1
        return {"dataset": data["dataset"], "generated": data["generated"], "params": data["params"],
                "alert_threshold": data["alert_threshold"], "n_rings": len(rings), "shapes": shapes,
                "summary": data.get("summary", {})}

    @app.get("/api/rings")
    def list_rings(shape: str | None = None, sort: str = Query("score", pattern="^(score|amount|size|time)$"),
                   limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict:
        items = [r for r in rings.values() if shape in (None, "", r["shape"])]
        key = {"score": lambda r: -r["top3_score"], "amount": lambda r: -r["total_amount"],
               "size": lambda r: -r["n_edges"], "time": lambda r: r["start"]}[sort]
        items.sort(key=key)
        return {"total": len(items), "rings": [brief(r) for r in items[offset:offset + limit]]}

    @app.get("/api/rings/{ring_id}")
    def ring(ring_id: int) -> dict:
        if ring_id not in rings:
            raise HTTPException(404, "no such ring")
        return rings[ring_id]

    @app.get("/api/live/status")
    def live_status() -> dict:
        return live.status() if live else {"enabled": False}

    @app.get("/api/live/alerts")
    def live_alerts(limit: int = Query(50, ge=1, le=500)) -> dict:
        return {"alerts": live.recent(limit) if live else []}

    @app.get("/api/live/clusters")
    def live_clusters(min_edges: int = Query(2, ge=1, le=50)) -> dict:
        cl = live.clusters(min_edges) if live else []
        return {"total": len(cl), "clusters": [{k: c[k] for k in ("key", "hub", "shape", "n_edges", "n_accounts", "start", "end",
                                                                 "duration_h", "total_amount", "max_score", "top3_score")} for c in cl]}

    @app.get("/api/live/clusters/{key}")
    def live_cluster(key: str) -> dict:
        for c in (live.clusters() if live else []):
            if c["key"] == key:
                return c
        raise HTTPException(404, "no such live cluster (it may have aged out of the window)")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "console.html").read_text()

    return app


app = create_app() if os.environ.get("RINGS_CASES") else None  # `uvicorn ringbreaker.console:app`
