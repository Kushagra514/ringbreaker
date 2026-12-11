// Read-only port of ringbreaker/console.py's batch endpoints over one saved case file (IBM AMLworld HI-Small).
// The live tab reports "disabled": the Kafka/Redis stream is not part of the free demo.
import data from "./cases.json";

const rings = new Map(data.rings.map((r) => [r.id, r]));
const BRIEF = ["id", "shape", "n_edges", "n_accounts", "start", "end", "duration_h", "total_amount",
  "max_score", "top3_score", "n_alerts", "purity"];
const brief = (r) => Object.fromEntries(BRIEF.map((k) => [k, r[k]]));
const json = (body, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json", "cache-control": "public, max-age=3600" } });
const SORT = {
  score: (a, b) => b.top3_score - a.top3_score,
  amount: (a, b) => b.total_amount - a.total_amount,
  size: (a, b) => b.n_edges - a.n_edges,
  time: (a, b) => (a.start < b.start ? -1 : a.start > b.start ? 1 : 0),
};

export default {
  async fetch(req, env) {
    const url = new URL(req.url);
    const p = url.pathname;
    if (p === "/api/summary") {
      const shapes = {};
      for (const r of rings.values()) shapes[r.shape] = (shapes[r.shape] || 0) + 1;
      return json({ dataset: data.dataset, generated: data.generated, params: data.params,
        alert_threshold: data.alert_threshold, n_rings: rings.size, shapes, summary: data.summary || {} });
    }
    if (p === "/api/rings") {
      const shape = url.searchParams.get("shape") || "";
      const sort = SORT[url.searchParams.get("sort")] ? url.searchParams.get("sort") : "score";
      const limit = Math.min(Math.max(parseInt(url.searchParams.get("limit") || "100", 10) || 100, 1), 1000);
      const offset = Math.max(parseInt(url.searchParams.get("offset") || "0", 10) || 0, 0);
      const items = [...rings.values()].filter((r) => !shape || r.shape === shape).sort(SORT[sort]);
      return json({ total: items.length, rings: items.slice(offset, offset + limit).map(brief) });
    }
    const m = p.match(/^\/api\/rings\/(\d+)$/);
    if (m) {
      const r = rings.get(parseInt(m[1], 10));
      return r ? json(r) : json({ detail: "no such ring" }, 404);
    }
    if (p === "/api/live/status") return json({ enabled: false });
    if (p === "/api/live/alerts") return json({ alerts: [] });
    if (p === "/api/live/clusters") return json({ total: 0, clusters: [] });
    if (p.startsWith("/api/live/clusters/")) return json({ detail: "live view is not part of this demo" }, 404);
    if (p.startsWith("/api/")) return json({ detail: "not found" }, 404);
    return env.ASSETS.fetch(req);
  },
};
