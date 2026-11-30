"""Graph neural networks over the supply network (PyTorch Geometric).

A) Disruption-propagation surrogate (SYNTHETIC training data, clearly labelled)
   Task: predict, for every node of a multi-tier network, the probability that it suffers an
   effective outage / stock-out within 90 days. Ground truth = the Monte Carlo engine (3k draws per
   network) on hundreds of randomised networks anchored on real geography + real country risk.
   Why: MC needs thousands of draws per what-if; the GNN answers in one forward pass and generalises
   to unseen topologies (evaluated on held-out networks). Baseline = "independent failures" analytic
   approximation that ignores buffers, surge capacity, correlation and chokepoints.

B) Real-data lane GNN (REAL DataCo graph)
   Graph: department -> market -> order region -> country (+ World Bank node features).
   Task: predict each country's late-delivery rate in the test window from training-window history.
   Compared honestly with a historical-mean baseline and gradient boosting.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, SAGEConv

from scrip.config import get_settings
from scrip.models import tracking
from scrip.models.montecarlo import Scenario, Simulator
from scrip.synthetic.network import CHOKEPOINTS, Network

log = logging.getLogger(__name__)
NODE_TYPES = ["tier2", "tier1", "plant", "dc"]


# ============================================================================ A) surrogate
def network_to_graph(net: Network, p90: np.ndarray, country_index: dict[str, float], sc: Scenario,
                     labels: dict | None = None) -> Data:
    sup = net.suppliers.reset_index(drop=True)
    fac = net.facilities
    ids = list(sup["id"]) + list(fac["id"])
    nid = {k: i for i, k in enumerate(ids)}
    e = net.edges[net.edges.src_id.isin(nid) & net.edges.dst_id.isin(nid)]
    n_in = e.groupby(["dst_id", "component"]).size()
    single_in = e.apply(lambda r: n_in[(r.dst_id, r.component)] == 1, axis=1).values
    x = []
    p_map = dict(zip(sup["id"], p90))
    out_choke = e.groupby("src_id")["chokepoints"].apply(lambda s: np.mean([len(c or []) for c in s]))
    out_transit = e.groupby("src_id")["transit_days"].mean()
    in_count = e.groupby("dst_id").size()
    for k in ids:
        if k in p_map:
            r = sup[sup.id == k].iloc[0]
            t = "tier2" if r.tier == 2 else "tier1"
            ci, pp = country_index.get(r.iso3, 0.4), p_map[k]
        else:
            r = fac[fac.id == k].iloc[0]
            t = r.kind
            ci, pp = country_index.get(r.iso3, 0.4), 0.0
        onehot = [float(t == nt) for nt in NODE_TYPES]
        x.append(onehot + [pp, np.log(pp + 1e-4), ci, float(out_choke.get(k, 0)), float(out_transit.get(k, 0)) / 30,
                           float(np.log1p(in_count.get(k, 0))),
                           sc.safety_stock_days / 30, sc.raw_buffer_days / 30, sc.surge_capacity - 1])
    cp = [len(c or []) for c in e["chokepoints"]]
    choke_p = [sum(CHOKEPOINTS[c]["p90_prior"] for c in (cc or [])) for cc in e["chokepoints"]]
    ei = torch.tensor([[nid[s] for s in e.src_id], [nid[d] for d in e.dst_id]], dtype=torch.long)
    ea = torch.tensor(np.c_[e["share"].values, e["transit_days"].values / 30, cp, choke_p, single_in.astype(float)],
                      dtype=torch.float)
    d = Data(x=torch.tensor(np.array(x), dtype=torch.float), edge_index=ei, edge_attr=ea)
    d.node_ids = ids
    d.node_type = torch.tensor([NODE_TYPES.index(
        ("tier2" if k in p_map and sup.loc[sup.id == k, "tier"].iloc[0] == 2 else "tier1") if k in p_map
        else fac.loc[fac.id == k, "kind"].iloc[0]) for k in ids])
    if labels is not None:
        d.y = torch.tensor([labels.get(k, 0.0) for k in ids], dtype=torch.float)
    return d


def mc_labels(res: dict) -> dict:
    y = dict(res["supplier_p_effective_outage"])
    y.update(res["plant_p_shortage"])
    y.update(res["dc_p_stockout"])
    return y


def independent_baseline(d: Data) -> np.ndarray:
    """Analytic approximation: node outage prob = 1 - prod(1 - p_upstream) along all paths, no buffers."""
    n = d.num_nodes
    p = d.x[:, 4].numpy().copy()
    src, dst = d.edge_index.numpy()
    for _ in range(3):
        q = p.copy()
        for v in range(n):
            ins = src[dst == v]
            if len(ins):
                own = d.x[v, 4].item()
                q[v] = 1 - (1 - own) * np.prod(1 - p[ins])
        p = q
    return p


class SurrogateGNN(nn.Module):
    def __init__(self, in_dim: int, edge_dim: int = 5, hidden: int = 64, layers: int = 3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.convs = nn.ModuleList([GATv2Conv(hidden, hidden, heads=2, concat=False, edge_dim=edge_dim,
                                              add_self_loops=True) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden + in_dim, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, d: Data) -> torch.Tensor:
        h = F.relu(self.inp(d.x))
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + F.relu(conv(h, d.edge_index, d.edge_attr)))
        return self.head(torch.cat([h, d.x], 1)).squeeze(-1)  # logits


def _random_scenario(rng) -> Scenario:
    return Scenario(safety_stock_days=float(rng.uniform(7, 35)), raw_buffer_days=float(rng.uniform(3, 20)),
                    surge_capacity=float(rng.uniform(1.0, 1.5)))


def build_surrogate_dataset(n_graphs: int, country_index: dict, region_of: dict, seed: int = 0,
                            mc_draws: int = 3000) -> list[Data]:
    from scrip.services.risk import supplier_disruption_prob
    from scrip.synthetic.network import random_network
    rng = np.random.default_rng(seed)
    crisk = pd.DataFrame({"iso3": list(country_index), "index01": list(country_index.values()), "live": 0.0})
    graphs = []
    for g in range(n_graphs):
        net = random_network(seed * 100_000 + g)
        sr = supplier_disruption_prob(net.suppliers, crisk)
        p90 = np.clip(sr.p90 * rng.lognormal(0, 0.5, len(sr.p90)), 0.002, 0.6)  # widen the training distribution
        sc = _random_scenario(rng)
        res = Simulator(net, p90, region_of).run(sc, n=mc_draws, seed=int(rng.integers(1e9)))
        graphs.append(network_to_graph(net, p90, country_index, sc, mc_labels(res)))
    return graphs


def _eval(model, graphs) -> dict:
    model.eval()
    ys, ps, bs, ts = [], [], [], []
    with torch.no_grad():
        for d in graphs:
            ps.append(torch.sigmoid(model(d)).numpy()); ys.append(d.y.numpy())
            bs.append(independent_baseline(d)); ts.append(d.node_type.numpy())
    y, p, b, t = map(np.concatenate, (ys, ps, bs, ts))
    out = {}
    for name, mask in [("all", np.ones_like(t, bool))] + [(nt, t == i) for i, nt in enumerate(NODE_TYPES)]:
        if mask.sum() < 3:
            continue
        def stats(pred):
            err = pred[mask] - y[mask]
            ss = ((y[mask] - y[mask].mean()) ** 2).sum()
            return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
                    "r2": float(1 - (err ** 2).sum() / max(ss, 1e-12)),
                    "spearman": float(spearmanr(pred[mask], y[mask]).statistic)}
        out[name] = {"gnn": stats(p), "independent_baseline": stats(b), "n_nodes": int(mask.sum())}
    return out


def train_surrogate(country_index: dict, region_of: dict, n_train: int = 160, n_val: int = 30, n_test: int = 40,
                    epochs: int = 120, seed: int = 42) -> dict:
    s = get_settings()
    torch.manual_seed(seed)
    t0 = time.time()
    data = build_surrogate_dataset(n_train + n_val + n_test, country_index, region_of, seed=1)
    log.info("surrogate dataset built in %.0fs", time.time() - t0)
    tr, va, te = data[:n_train], data[n_train:n_train + n_val], data[n_train + n_val:]
    model = SurrogateGNN(tr[0].x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, hist = 1e9, None, []
    loader = DataLoader(tr, batch_size=16, shuffle=True)
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for b in loader:
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(b), b.y)
            loss.backward(); opt.step(); tot += loss.item() * b.num_graphs
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([F.binary_cross_entropy_with_logits(model(d), d.y).item() for d in va]))
        hist.append({"epoch": ep, "train_bce": tot / len(tr), "val_bce": vl})
        if vl < best:
            best, best_state = vl, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    metrics = {"test": _eval(model, te), "val": _eval(model, va)}
    version = tracking.version_tag()
    with tracking.run("gnn_surrogate", {"n_train": n_train, "epochs": epochs, "arch": "GATv2x3"}) as rec:
        rec["metrics"] = {"test_mae": metrics["test"]["all"]["gnn"]["mae"],
                          "test_mae_baseline": metrics["test"]["all"]["independent_baseline"]["mae"],
                          "test_r2": metrics["test"]["all"]["gnn"]["r2"]}
    path = s.models_dir / "gnn_surrogate.pt"
    torch.save({"state": model.state_dict(), "in_dim": tr[0].x.shape[1], "version": version}, path)
    rep = {"version": version, "metrics": metrics, "history": hist,
           "data": {"kind": "synthetic (Monte Carlo labels on randomised networks; real geography + country risk)",
                    "graphs": {"train": n_train, "val": n_val, "test": n_test}, "mc_draws_per_graph": 3000}}
    (s.reports_dir / "gnn_surrogate.json").write_text(json.dumps(rep, indent=1, default=float))
    tracking.register("gnn_surrogate", version, str(path), metrics, "synthetic")
    return rep


def load_surrogate() -> SurrogateGNN | None:
    p = get_settings().models_dir / "gnn_surrogate.pt"
    if not p.exists():
        return None
    ck = torch.load(p, weights_only=False)
    m = SurrogateGNN(ck["in_dim"])
    m.load_state_dict(ck["state"])
    m.eval()
    return m


# ============================================================================ B) real-data lane GNN
class LaneGNN(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 32):
        super().__init__()
        self.c1, self.c2 = SAGEConv(in_dim, hidden), SAGEConv(hidden, hidden)
        self.head = nn.Linear(hidden + in_dim, 1)

    def forward(self, x, ei):
        h = F.relu(self.c1(x, ei))
        h = F.relu(self.c2(h, ei))
        return self.head(torch.cat([h, x], 1)).squeeze(-1)


def train_lane_gnn(feat: pd.DataFrame, seed: int = 42) -> dict:
    """Country-level late-rate forecasting on the real DataCo flow graph."""
    from sklearn.ensemble import GradientBoostingRegressor
    torch.manual_seed(seed)
    d = feat[feat.shipped]
    hist = d[d.split.isin(["train", "val"])]
    fut = d[d.split == "test"]
    countries = sorted(set(hist.country_iso3.dropna()) & set(fut.country_iso3.dropna()))
    cstats = hist.groupby("country_iso3", observed=True).agg(
        late=("y_late", "mean"), n=("y_late", "size"), first=("shipping_mode", lambda s: (s == "First Class").mean()),
        std=("shipping_mode", lambda s: (s == "Standard Class").mean()), lpi=("lpi", "mean"), pol=("pol_stab", "mean"),
        region=("order_region", lambda s: s.mode().iat[0]), market=("market", lambda s: s.mode().iat[0]))
    cstats = cstats.loc[countries]
    target = fut.groupby("country_iso3", observed=True).agg(y=("y_late", "mean"), n=("y_late", "size")).loc[countries]
    # test-window mode mix is known at planning time (it's the shipping plan) -> legitimate covariate
    plan = fut.groupby("country_iso3", observed=True)["shipping_mode"].apply(
        lambda s: pd.Series({"first_t": (s == "First Class").mean(), "std_t": (s == "Standard Class").mean(),
                             "second_t": (s == "Second Class").mean()})).unstack().loc[countries]
    regions = sorted(cstats.region.unique()); markets = sorted(cstats.market.unique())
    nodes = countries + [f"R:{r}" for r in regions] + [f"M:{m}" for m in markets]
    idx = {k: i for i, k in enumerate(nodes)}
    Xc = np.c_[cstats.late, np.log1p(cstats.n), cstats["first"], cstats["std"], cstats.lpi.fillna(cstats.lpi.mean()),
               cstats.pol.fillna(0), plan.first_t, plan.std_t, plan.second_t]
    mu, sd = Xc.mean(0), Xc.std(0) + 1e-9
    X = np.zeros((len(nodes), Xc.shape[1] + 3))
    X[:len(countries), :Xc.shape[1]] = (Xc - mu) / sd
    X[:len(countries), -3] = 1
    X[len(countries):len(countries) + len(regions), -2] = 1
    X[len(countries) + len(regions):, -1] = 1
    edges = []
    for c, r in cstats[["region", "market"]].iterrows():
        edges += [(idx[c], idx[f"R:{r.region}"]), (idx[f"R:{r.region}"], idx[c]),
                  (idx[f"R:{r.region}"], idx[f"M:{r.market}"]), (idx[f"M:{r.market}"], idx[f"R:{r.region}"])]
    ei = torch.tensor(np.array(edges).T, dtype=torch.long)
    x = torch.tensor(X, dtype=torch.float)
    y = torch.tensor(target.y.values, dtype=torch.float)
    w = torch.tensor(np.sqrt(target.n.values), dtype=torch.float)
    rng = np.random.default_rng(seed)
    folds = rng.permutation(len(countries)) % 5
    preds_gnn, preds_gbr = np.zeros(len(countries)), np.zeros(len(countries))
    for f in range(5):
        trm, tem = folds != f, folds == f
        model = LaneGNN(x.shape[1])
        opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-3)
        for _ in range(300):
            opt.zero_grad()
            out = model(x, ei)[:len(countries)]
            loss = (w[trm] * (out[trm] - y[trm]) ** 2).sum() / w[trm].sum()
            loss.backward(); opt.step()
        with torch.no_grad():
            preds_gnn[tem] = model(x, ei)[:len(countries)][tem].numpy()
        gbr = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=seed)
        gbr.fit(Xc[trm], target.y.values[trm], sample_weight=target.n.values[trm])
        preds_gbr[tem] = gbr.predict(Xc[tem])
    yv, wv = target.y.values, target.n.values

    def wmae(p):
        return float(np.average(np.abs(p - yv), weights=wv))
    res = {"n_countries": len(countries), "eval": "5-fold CV over countries; target = test-window late rate",
           "wmae": {"historical_rate_baseline": wmae(cstats.late.values), "global_mean_baseline": wmae(
               np.full_like(yv, np.average(cstats.late, weights=cstats.n))), "gradient_boosting": wmae(preds_gbr),
               "graphsage_gnn": wmae(preds_gnn)},
           "spearman_gnn": float(spearmanr(preds_gnn, yv).statistic)}
    s = get_settings()
    (s.reports_dir / "gnn_lane_real.json").write_text(json.dumps(res, indent=1))
    tracking.register("gnn_lane_real", tracking.version_tag(), "reports/gnn_lane_real.json", res, "real")
    return res
