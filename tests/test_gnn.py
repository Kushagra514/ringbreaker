import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ringbreaker.gnn import CausalTemporalGNN, TemporalAdjacency  # noqa: E402


def test_recent_returns_k_most_recent_strictly_earlier_edges():
    rng = np.random.default_rng(0)
    n_nodes, n_edges, k = 20, 500, 4
    node = rng.integers(0, n_nodes, n_edges)
    other = rng.integers(0, n_nodes, n_edges)
    t = rng.integers(0, 100, n_edges)
    eid = np.arange(n_edges)
    adj = TemporalAdjacency(torch.tensor(node), torch.tensor(other), torch.tensor(t), torch.tensor(eid),
                            n_nodes, t_span=101)
    q_nodes = rng.integers(0, n_nodes, 50)
    q_times = rng.integers(0, 101, 50)
    got_eid, _, got_t, mask = adj.recent(torch.tensor(q_nodes), torch.tensor(q_times), k)
    for i, (qn, qt) in enumerate(zip(q_nodes, q_times)):
        earlier = np.flatnonzero((node == qn) & (t < qt))
        expected_times = sorted(t[earlier], reverse=True)[:k]
        got = got_t[i][mask[i]].tolist()
        assert got == expected_times  # most recent first, never at or after the query time
        assert all(node[e] == qn for e in got_eid[i][mask[i]].tolist())


def test_model_forward_shapes():
    from ringbreaker.gnn import GraphTensors

    n, e = 30, 200
    rng = np.random.default_rng(1)
    src, dst = torch.tensor(rng.integers(0, n, e)), torch.tensor(rng.integers(0, n, e))
    t = torch.tensor(np.sort(rng.integers(0, 1000, e)))
    eid = torch.arange(e)
    g = GraphTensors(src=src, dst=dst, t=t, edge_x=torch.randn(e, 6), fmt=torch.zeros(e, dtype=torch.long),
                     label=torch.zeros(e), out_adj=TemporalAdjacency(src, dst, t, eid, n, 1001),
                     in_adj=TemporalAdjacency(dst, src, t, eid, n, 1001), n_fmt=1)
    model = CausalTemporalGNN(6, 1, hidden=16, k1=3, k2=2)
    logit, z = model(g, eid[:17], return_embedding=True)
    assert logit.shape == (17,) and z.shape == (17, 16)
