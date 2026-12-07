"""Causal temporal GNN for transaction (edge) classification.

Design
------
Each transaction e = (u -> v, t) is classified from the graph *as it existed before t*:

  hop 1   the K most recent earlier transactions of u and of v, separately for outgoing and
          incoming edges (4 neighbour sets). "Reverse message passing" (Multi-GNN, Egressy et
          al. 2024): in- and out-edges get different weights, so direction is not lost.
  hop 2   for every hop-1 neighbour w, the K2 most recent transactions of w before t, again
          split by direction, summarised into a vector for w.

Messages combine the neighbour edge's own features, how long ago it happened (log minutes),
and the hop-2 summary of the neighbour node. Each set is aggregated with mean + max + log-count
(several aggregators, as in PNA), and the four sets are concatenated with the target edge's
features into an MLP classifier.

Why not the paper's transductive setup: Multi-GNN scores test edges on a graph that contains the
whole test period, i.e. it can see transactions that happen *after* the one being scored. A live
payment system cannot. Restricting to strictly-earlier edges keeps the model leak-free and makes
it servable: at decision time it needs only each account's last K transactions (a Redis list).

The sampler is fully vectorised: edges are sorted by (node, time) and the position of
(node, t) is found with one `searchsorted` over a combined int64 key.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from torch import nn

from .evaluate import best_f1_threshold, evaluate

# ------------------------------------------------------------------------------- graph store


class TemporalAdjacency:
    """Edges grouped by one endpoint and sorted by time, for 'K most recent before t' lookups."""

    def __init__(self, key_node: torch.Tensor, other_node: torch.Tensor, t: torch.Tensor,
                 eid: torch.Tensor, num_nodes: int, t_span: int):
        key = key_node * t_span + t  # node-major, then time
        order = torch.argsort(key, stable=True)
        self.key = key[order]
        self.other = other_node[order]
        self.t = t[order]
        self.eid = eid[order]
        counts = torch.bincount(key_node, minlength=num_nodes)
        self.start = torch.cumsum(counts, 0) - counts
        self.t_span = t_span

    def recent(self, nodes: torch.Tensor, times: torch.Tensor, k: int):
        """Return (eid, other, t, mask), each [n, k], most recent first, strictly before `times`."""
        pos = torch.searchsorted(self.key, nodes * self.t_span + times, side="left")
        idx = pos[:, None] - torch.arange(1, k + 1, device=nodes.device)[None, :]
        mask = idx >= self.start[nodes][:, None]
        idx = torch.where(mask, idx, torch.zeros_like(idx))
        return self.eid[idx], self.other[idx], self.t[idx], mask


@dataclass
class GraphTensors:
    src: torch.Tensor
    dst: torch.Tensor
    t: torch.Tensor  # minutes since the first transaction
    edge_x: torch.Tensor  # [E, F] numeric edge features
    fmt: torch.Tensor  # [E] categorical
    label: torch.Tensor
    out_adj: TemporalAdjacency
    in_adj: TemporalAdjacency
    n_fmt: int


def build_graph(txns: pl.DataFrame, device: torch.device) -> GraphTensors:
    t_min = txns["ts"].min()
    minutes = ((txns["ts"] - t_min).dt.total_minutes()).to_numpy().astype(np.int64)
    fmt_codes = txns["fmt"].cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)
    edge_x = np.stack(
        [
            np.log1p(txns["amount"].to_numpy()) / 10.0,
            ((txns["amount_raw"].to_numpy() % 100) == 0).astype(np.float32),
            txns["ts"].dt.hour().to_numpy() / 23.0,
            (txns["src_bank"] == txns["dst_bank"]).to_numpy().astype(np.float32),
            (txns["pay_ccy"] != txns["recv_ccy"]).to_numpy().astype(np.float32),
            (txns["src"] == txns["dst"]).to_numpy().astype(np.float32),
        ],
        axis=1,
    ).astype(np.float32)

    def T(a, dtype=None):
        return torch.as_tensor(np.array(a), dtype=dtype, device=device)

    src, dst = T(txns["src"].to_numpy()), T(txns["dst"].to_numpy())
    t = T(minutes)
    eid = torch.arange(len(txns), device=device)
    n_nodes = int(max(src.max(), dst.max())) + 1
    t_span = int(t.max()) + 2
    return GraphTensors(
        src=src, dst=dst, t=t, edge_x=T(edge_x), fmt=T(fmt_codes), label=T(txns["label"].to_numpy(), torch.float32),
        out_adj=TemporalAdjacency(src, dst, t, eid, n_nodes, t_span),
        in_adj=TemporalAdjacency(dst, src, t, eid, n_nodes, t_span),
        n_fmt=int(fmt_codes.max()) + 1,
    )


# ------------------------------------------------------------------------------------- model


def _masked_aggregate(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean, max and log-count over the neighbour axis (dim -2), ignoring padded slots."""
    m = mask.unsqueeze(-1).to(h.dtype)
    cnt = m.sum(-2)
    mean = (h * m).sum(-2) / cnt.clamp(min=1)
    mx = torch.where(m.bool(), h, torch.full_like(h, -1e4)).amax(-2)
    mx = torch.where(cnt > 0, mx, torch.zeros_like(mx))
    return torch.cat([mean, mx, torch.log1p(cnt)], -1)


class CausalTemporalGNN(nn.Module):
    def __init__(self, n_edge_feats: int, n_fmt: int, hidden: int = 64, k1: int = 10, k2: int = 5):
        super().__init__()
        self.k1, self.k2 = k1, k2
        self.fmt_emb = nn.Embedding(n_fmt, 8)
        self.edge_enc = nn.Sequential(nn.Linear(n_edge_feats + 8, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
        agg = 2 * hidden + 1
        # hop-2 summary of a neighbour node from its own in/out edges (direction-specific weights)
        self.hop2_msg = nn.ModuleDict({d: nn.Linear(hidden + 1, hidden) for d in ("out", "in")})
        self.hop2_out = nn.Linear(2 * agg, hidden)
        # hop-1 messages: separate weights per (endpoint, direction) set = reverse message passing
        self.sets = ("u_out", "u_in", "v_out", "v_in")
        self.hop1_msg = nn.ModuleDict({s: nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(),
                                                        nn.Linear(hidden, hidden)) for s in self.sets})
        self.head = nn.Sequential(
            nn.Linear(hidden + 4 * agg, 2 * hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(2 * hidden, hidden), nn.ReLU(),
        )
        self.out = nn.Linear(hidden, 1)

    def encode_edges(self, g: GraphTensors, eid: torch.Tensor) -> torch.Tensor:
        return self.edge_enc(torch.cat([g.edge_x[eid], self.fmt_emb(g.fmt[eid])], -1))

    @staticmethod
    def _dt(t_query: torch.Tensor, t_edge: torch.Tensor) -> torch.Tensor:
        return torch.log1p((t_query - t_edge).clamp(min=0).float()).unsqueeze(-1) / 10.0

    def node_summary(self, g: GraphTensors, nodes: torch.Tensor, times: torch.Tensor) -> torch.Tensor:
        parts = []
        for d, adj in (("out", g.out_adj), ("in", g.in_adj)):
            eid, _, te, mask = adj.recent(nodes, times, self.k2)
            h = torch.relu(self.hop2_msg[d](torch.cat([self.encode_edges(g, eid), self._dt(times[:, None], te)], -1)))
            parts.append(_masked_aggregate(h, mask))
        return torch.relu(self.hop2_out(torch.cat(parts, -1)))

    def forward(self, g: GraphTensors, eid: torch.Tensor, return_embedding: bool = False):
        t = g.t[eid]
        feats = [self.encode_edges(g, eid)]
        for s, (nodes, adj) in zip(self.sets, ((g.src[eid], g.out_adj), (g.src[eid], g.in_adj),
                                               (g.dst[eid], g.out_adj), (g.dst[eid], g.in_adj))):
            n_eid, other, te, mask = adj.recent(nodes, t, self.k1)
            b = n_eid.shape[0]
            w_repr = self.node_summary(g, other.reshape(-1), t.repeat_interleave(self.k1)).reshape(b, self.k1, -1)
            msg = self.hop1_msg[s](torch.cat([self.encode_edges(g, n_eid), self._dt(t[:, None], te), w_repr], -1))
            feats.append(_masked_aggregate(msg, mask))
        z = self.head(torch.cat(feats, -1))
        logit = self.out(z).squeeze(-1)
        return (logit, z) if return_embedding else logit


# ---------------------------------------------------------------------------------- training


@dataclass
class TrainConfig:
    hidden: int = 64
    k1: int = 10
    k2: int = 5
    batch_size: int = 2048
    epochs: int = 8
    neg_per_epoch: int = 300_000
    val_select_neg: int = 150_000  # epoch selection on all val positives + this many negatives
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seed: int = 7


@torch.no_grad()
def predict(model: CausalTemporalGNN, g: GraphTensors, eid: torch.Tensor, batch_size: int = 8192,
            return_embedding: bool = False):
    model.eval()
    scores, embs = [], []
    for i in range(0, len(eid), batch_size):
        with torch.autocast(device_type=eid.device.type, dtype=torch.float16, enabled=eid.device.type == "cuda"):
            logit, z = model(g, eid[i:i + batch_size], return_embedding=True)
        scores.append(torch.sigmoid(logit.float()).cpu())
        if return_embedding:
            embs.append(z.float().cpu())
    s = torch.cat(scores).numpy()
    return (s, torch.cat(embs).numpy()) if return_embedding else s


def train_gnn(g: GraphTensors, train_eid: torch.Tensor, val_eid: torch.Tensor, cfg: TrainConfig,
              log=print) -> tuple[CausalTemporalGNN, dict]:
    """Each epoch: every positive training edge + a fresh random sample of negatives.
    The loss is reweighted so negatives count as if the full set were used; model selection is
    by validation PR-AUC."""
    torch.manual_seed(cfg.seed)
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed)
    dev = train_eid.device
    model = CausalTemporalGNN(g.edge_x.shape[1], g.n_fmt, cfg.hidden, cfg.k1, cfg.k2).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    y_train = g.label[train_eid]
    pos, neg = train_eid[y_train == 1], train_eid[y_train == 0]
    n_neg = min(cfg.neg_per_epoch, len(neg))
    neg_weight = len(neg) / n_neg
    # cap the effective class weight so positives are not drowned out (pos_weight trick)
    pos_weight = min(10.0, neg_weight)
    # Model selection on a validation subsample (every positive + a fixed random set of
    # negatives) keeps per-epoch evaluation cheap. PR-AUC on it is inflated in absolute terms
    # (fewer negatives) but ranks epochs the same way; reported metrics use the full test set.
    yv = g.label[val_eid]
    v_neg = val_eid[yv == 0]
    v_neg = v_neg[torch.randperm(len(v_neg), generator=gen)[:cfg.val_select_neg].to(dev)]
    val_eid = torch.cat([val_eid[yv == 1], v_neg])
    y_val = g.label[val_eid].cpu().numpy()
    best = {"pr_auc": -1.0}
    best_state = None
    history = []
    for epoch in range(cfg.epochs):
        model.train()
        t0 = time.perf_counter()
        sample = torch.cat([pos, neg[torch.randperm(len(neg), generator=gen)[:n_neg].to(dev)]])
        sample = sample[torch.randperm(len(sample), generator=gen).to(dev)]
        total = 0.0
        for i in range(0, len(sample), cfg.batch_size):
            eid = sample[i:i + cfg.batch_size]
            y = g.label[eid]
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = model(g, eid)
            w = torch.where(y == 1, torch.full_like(y, pos_weight), torch.ones_like(y))
            loss = nn.functional.binary_cross_entropy_with_logits(logit.float(), y, weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(eid)
        s_val = predict(model, g, val_eid)
        r = evaluate(y_val, s_val, best_f1_threshold(y_val, s_val))
        history.append({"epoch": epoch, "loss": total / len(sample), "val_pr_auc": r["pr_auc"], "val_f1": r["f1"],
                        "secs": time.perf_counter() - t0})
        log(f"epoch {epoch}: loss {total / len(sample):.4f}  val PR-AUC {r['pr_auc']:.4f}  val F1 {r['f1']:.4f}  "
            f"({time.perf_counter() - t0:.0f}s)")
        if r["pr_auc"] > best["pr_auc"]:
            best = r | {"epoch": epoch}
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, {"best_val": best, "history": history, "params": sum(p.numel() for p in model.parameters())}

