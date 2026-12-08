"""Investigator console: a read-only web UI over the case files written by `ringbreaker rings`.

    ringbreaker console --cases reports/rings/sim_upi.cases.json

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

STATIC = Path(__file__).parent / "static"


def create_app(cases_path: str | None = None) -> FastAPI:
    path = Path(cases_path or os.environ.get("RINGS_CASES", ""))
    if not path.is_file():
        raise RuntimeError(f"cases file not found: {path!s} (run `ringbreaker rings` first, set RINGS_CASES)")
    data = json.loads(path.read_text())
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

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "console.html").read_text()

    return app


app = create_app() if os.environ.get("RINGS_CASES") else None  # `uvicorn ringbreaker.console:app`
