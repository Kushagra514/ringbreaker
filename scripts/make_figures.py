"""Generate the README figures (self-contained SVG, no external services) from the report JSONs.

    python scripts/make_figures.py        # writes docs/*.svg
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
BG, CARD, LINE, TX, MU = "#0d1117", "#161b22", "#30363d", "#e6edf3", "#8b949e"
BLUE, RED, GREEN, AMBER, PURPLE, GREY = "#58a6ff", "#ff6b57", "#3fb950", "#f0b73f", "#bc8cff", "#6e7681"
FONT = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"


def svg(w, h, body, defs=""):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            f'font-family="{FONT}"><defs>{defs}</defs>{body}</svg>')


def text(x, y, s, size=14, fill=TX, weight=400, anchor="start", opacity=1):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
            f'text-anchor="{anchor}" opacity="{opacity}">{s}</text>')


def banner():
    w, h = 1280, 330
    defs = (f'<linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#0d1117"/>'
            f'<stop offset="1" stop-color="#14213d"/></linearGradient>'
            f'<linearGradient id="t" x1="0" x2="1"><stop offset="0" stop-color="{BLUE}"/><stop offset="1" stop-color="{RED}"/></linearGradient>'
            f'<marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M0 0L10 5L0 10z" fill="{RED}"/></marker>'
            f'<filter id="glow"><feGaussianBlur stdDeviation="3"/></filter>')
    b = [f'<rect width="{w}" height="{h}" rx="18" fill="url(#bg)" stroke="{LINE}"/>']
    # dotted grid
    for gx in range(20, w, 40):
        for gy in range(20, h, 40):
            b.append(f'<circle cx="{gx}" cy="{gy}" r="1" fill="#ffffff" opacity="0.05"/>')
    # ring graphic (cycle + fan-in + fan-out) on the right
    cx, cy, r = 1050, 165, 78
    ring = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a in [math.radians(-90 + i * 72) for i in range(5)]]
    sat = [(cx - 190, cy - 110), (cx - 205, cy - 30), (cx - 195, cy + 55), (cx + 170, cy - 105), (cx + 195, cy + 5), (cx + 160, cy + 105)]
    for i, (x, y) in enumerate(ring):
        nx, ny = ring[(i + 1) % 5]
        dx, dy = nx - x, ny - y
        d = math.hypot(dx, dy)
        b.append(f'<line x1="{x + dx / d * 14:.1f}" y1="{y + dy / d * 14:.1f}" x2="{nx - dx / d * 16:.1f}" y2="{ny - dy / d * 16:.1f}" '
                 f'stroke="{RED}" stroke-width="3" marker-end="url(#ar)"/>')
    for i, (sx, sy) in enumerate(sat):
        tx, ty = ring[0] if i < 3 else ring[2]
        dx, dy = tx - sx, ty - sy
        d = math.hypot(dx, dy)
        b.append(f'<line x1="{sx + dx / d * 9:.1f}" y1="{sy + dy / d * 9:.1f}" x2="{tx - dx / d * 15:.1f}" y2="{ty - dy / d * 15:.1f}" '
                 f'stroke="{BLUE}" stroke-width="1.6" opacity="0.8" marker-end="url(#ar)"/>')
        b.append(f'<circle cx="{sx}" cy="{sy}" r="8" fill="{BLUE}"/>')
    for (x, y) in ring:
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="16" fill="{RED}" opacity="0.35" filter="url(#glow)"/>')
        b.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" fill="{AMBER}" stroke="{BG}" stroke-width="2.5"/>')
    b.append(text(70, 120, "RingBreaker", 74, "url(#t)", 800))
    b.append(text(72, 168, "Real-time mule-account and money-laundering-ring detection", 26, TX, 500))
    b.append(text(72, 202, "on streaming payment graphs", 26, TX, 500))
    pills = [("causal temporal GNN", PURPLE), ("Kafka · Redis · LightGBM", BLUE), ("ring mining + TreeSHAP", RED), ("bit-exact train/serve parity", GREEN)]
    x = 72
    for label, color in pills:
        pw = 7.8 * len(label) + 28
        b.append(f'<rect x="{x}" y="240" width="{pw}" height="34" rx="17" fill="{color}" opacity="0.16" stroke="{color}"/>')
        b.append(text(x + pw / 2, 262, label, 14, color, 600, "middle"))
        x += pw + 12
    return svg(w, h, "".join(b), defs)


def stat_cards():
    rep = json.loads((ROOT / "reports/rings_HI-Small.json").read_text())
    ratio = rep["review_workload"]["alerts"] / rep["review_workload"]["rings"]
    cards = [("~10K", "txn/s", "one worker, unthrottled", BLUE), ("1.4 ms", "p50", "/score, one process", GREEN),
             ("0.0", "max score diff", "Kafka→Redis vs offline, 100K txns", AMBER), (f"{ratio:.1f}x", "fewer items", "1,137 alerts → 151 rings", RED)]
    w, h, gap, cw = 1280, 150, 16, 308
    b = []
    for i, (big, unit, sub, c) in enumerate(cards):
        x = i * (cw + gap)
        b.append(f'<rect x="{x}" y="0" width="{cw}" height="{h}" rx="14" fill="{CARD}" stroke="{LINE}"/>')
        b.append(f'<rect x="{x}" y="0" width="6" height="{h}" rx="3" fill="{c}"/>')
        b.append(text(x + 28, 70, big, 46, c, 800))
        b.append(text(x + 30, 100, unit, 17, TX, 600))
        b.append(text(x + 30, 126, sub, 13, MU))
    return svg(w, h, "".join(b))


def f1_chart():
    base = json.loads((ROOT / "reports/HI-Small_Trans.baselines.json").read_text())["results"]
    ms = json.loads((ROOT / "reports/multiseed_HI-Small.json").read_text())["seed_spread"]
    f = lambda k: (ms[k]["f1"]["mean"], ms[k]["f1"]["sd"])
    rows = [("B0  rules engine", base["B0_rules"]["f1"], None, GREY),
            ("B1  LightGBM · velocity features", *f("B1_lgbm_velocity"), BLUE),
            ("B2  LightGBM · + graph features", *f("B2_lgbm_graph"), BLUE),
            ("M1  causal temporal GNN", *f("M1_causal_temporal_gnn"), PURPLE),
            ("M2c hybrid: B2 + GNN score", *f("M2c_hybrid_score_pct"), GREEN),
            ("B2 + ring mining (flagged set)", *f("B2+rings"), RED)]
    w, row_h, top, left = 1280, 54, 70, 300
    h = top + row_h * len(rows) + 40
    b = [f'<rect width="{w}" height="{h}" rx="14" fill="{CARD}" stroke="{LINE}"/>',
         text(28, 40, "Minority-class F1 on the HI-Small test split", 20, TX, 700),
         text(w - 28, 40, "mean of 5 seeds, whisker = ±1 sd · temporal split · thresholds fixed on validation", 13, MU, 400, "end")]
    scale = (w - left - 160) / 0.8
    for g in (0.0, 0.2, 0.4, 0.6, 0.8):
        x = left + g * scale
        b.append(f'<line x1="{x}" y1="{top - 14}" x2="{x}" y2="{h - 34}" stroke="{LINE}" stroke-dasharray="3 5"/>')
        b.append(text(x, h - 14, f"{g:.1f}", 12, MU, 400, "middle"))
    for i, (label, v, sd, c) in enumerate(rows):
        y = top + i * row_h
        b.append(text(left - 16, y + 22, label, 15, TX, 500, "end"))
        b.append(f'<rect x="{left}" y="{y + 4}" width="{max(v * scale, 3):.1f}" height="26" rx="6" fill="{c}"/>')
        end = left + v * scale
        if sd:
            x1, x2 = left + (v - sd) * scale, left + (v + sd) * scale
            b.append(f'<line x1="{x1:.1f}" y1="{y + 17}" x2="{x2:.1f}" y2="{y + 17}" stroke="#ffffff" stroke-width="2"/>'
                     f'<line x1="{x1:.1f}" y1="{y + 10}" x2="{x1:.1f}" y2="{y + 24}" stroke="#ffffff" stroke-width="2"/>'
                     f'<line x1="{x2:.1f}" y1="{y + 10}" x2="{x2:.1f}" y2="{y + 24}" stroke="#ffffff" stroke-width="2"/>')
            end = x2
        b.append(text(end + 12, y + 23, f"{v:.3f}" + (f" ± {sd:.3f}" if sd else ""), 15, TX, 700))
    return svg(w, h, "".join(b))


def box(x, y, w, h, title, sub, color):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{CARD}" stroke="{color}" stroke-width="1.6"/>'
            + text(x + w / 2, y + h / 2 - 2, title, 14, TX, 700, "middle")
            + (text(x + w / 2, y + h / 2 + 17, sub, 11.5, MU, 400, "middle") if sub else ""))


def arrow(x1, y1, x2, y2, color=MU, dash=False):
    d = ' stroke-dasharray="5 4"' if dash else ""
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="1.8" marker-end="url(#a)"{d}/>'


def architecture():
    w, h = 1280, 600
    defs = f'<marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="{MU}"/></marker>'
    b = [f'<rect width="{w}" height="{h}" rx="14" fill="{BG}" stroke="{LINE}"/>']
    lanes = [(24, 150, "OFFLINE · train and evaluate", PURPLE), (196, 215, "ONLINE · score a live stream", BLUE), (433, 143, "INVESTIGATE · turn scores into cases", RED)]
    for y, hh, label, c in lanes:
        b.append(f'<rect x="20" y="{y - 4}" width="{w - 40}" height="{hh}" rx="12" fill="{c}" opacity="0.06" stroke="{c}" stroke-opacity="0.5"/>')
        b.append(text(36, y + 18, label, 13, c, 700))
    # offline
    b += [box(50, 70, 190, 70, "AMLworld CSV", "or UPI simulator", GREY), box(300, 52, 250, 62, "Point-in-time features", "prefix sums · as-of joins · int cents", PURPLE),
          box(610, 52, 190, 62, "LightGBM B1 / B2", "validation-tuned threshold", BLUE), box(300, 124, 250, 62, "Causal temporal GNN", "last-K earlier neighbours · 2 hops", PURPLE),
          box(610, 124, 190, 62, "Hybrid stacker", "out-of-fold GNN scores", GREEN)]
    b += [arrow(240, 95, 300, 83), arrow(240, 115, 300, 150), arrow(550, 83, 610, 83), arrow(550, 155, 610, 155), arrow(425, 114, 425, 124)]
    b += [f'<rect x="850" y="52" width="380" height="134" rx="10" fill="{CARD}" stroke="{LINE}"/>',
          text(866, 80, "Guarantees tested, not assumed", 13, AMBER, 700)]
    for i, s in enumerate(["strict temporal split, no future leakage", "47 features identical online and offline", "exact integer-cent window sums", "100K-txn Kafka→Redis parity: max diff 0.0"]):
        b.append(text(866, 106 + i * 21, "✓  " + s, 13, TX))
    # online
    b += [box(50, 262, 160, 70, "Payment switch", "or replay tool", GREY), box(260, 262, 160, 70, "Redpanda", "topic: txns (ordered)", BLUE),
          box(470, 240, 210, 70, "Scoring worker", "batched · at-least-once", BLUE), box(470, 330, 210, 66, "LightGBM B2", "same model file as offline", BLUE),
          box(740, 240, 190, 70, "Redis", "event-set state · 1 Lua call/txn", RED), box(990, 240, 210, 70, "scores / alerts", "Kafka topics + Prometheus", GREEN),
          box(740, 330, 190, 66, "FastAPI /score", "same store + same model", BLUE), box(990, 330, 210, 66, "Client", "p50 1.4 ms", GREY)]
    b += [arrow(210, 297, 260, 297), arrow(420, 285, 470, 280), arrow(575, 310, 575, 330), arrow(680, 275, 740, 275), arrow(740, 285, 680, 292),
          arrow(990, 363, 930, 363), arrow(740, 363, 680, 363), arrow(835, 330, 835, 310, RED)]
    b.append(f'<path d="M575 240 L575 224 L1095 224 L1095 238" fill="none" stroke="{GREEN}" stroke-width="1.8" marker-end="url(#a)"/>')
    # investigate
    b += [box(50, 470, 200, 70, "Scored transactions", "val + test splits", GREY), box(310, 470, 260, 70, "Ring mining", "temporal edge components · cycle DFS", RED),
          box(630, 470, 240, 70, "TreeSHAP reasons", "exact, per transaction", AMBER), box(930, 470, 270, 70, "Investigator console", "queue · money-flow graph · reasons", GREEN)]
    b += [arrow(250, 505, 310, 505), arrow(570, 505, 630, 505), arrow(870, 505, 930, 505)]
    return svg(w, h, "".join(b), defs)


if __name__ == "__main__":
    DOCS.mkdir(exist_ok=True)
    for name, fn in (("banner", banner), ("stats", stat_cards), ("f1_chart", f1_chart), ("architecture", architecture)):
        (DOCS / f"{name}.svg").write_text(fn())
        print("wrote", DOCS / f"{name}.svg")
