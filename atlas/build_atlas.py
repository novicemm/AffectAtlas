"""Stage 1: estimate the offline atlas from affect datasets.

Input: one CSV row per image with the columns Expression (Anger ... Surprise), Valence, Arousal (in [-1, 1]) and
AU1 ... AU26 (0/1). Output (in --out_dir): p_e.json, mrf_p_au_given_e.json, p_au_given_e.json,
va_given_e.json, va_given_au.json, va_given_au_pair.json, au_pairs.csv.

python -m atlas.build_atlas --csv affect_annotations.csv
"""
import argparse
import json
import os
import warnings

import networkx as nx
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

from .frozen_atlas import AUS, EXPRESSIONS, PRIORS


def fit_node(X, k):
    """p(au_k | au_-k, e): L1-penalised logistic regression on the other AUs."""
    rest = np.delete(np.arange(X.shape[1]), k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(penalty="l1", solver="liblinear", max_iter=1000).fit(X[:, rest], X[:, k])
    row = np.zeros(X.shape[1])
    row[rest] = clf.coef_[0]
    return clf.intercept_[0], row


def fit_gmm(va, max_components, seed=0):
    """GMM with the number of components chosen by BIC."""
    fits = [GaussianMixture(k, covariance_type="diag", random_state=seed, max_iter=300).fit(va)
            for k in range(1, max_components + 1)]
    best = min(fits, key=lambda g: g.bic(va))
    return {"K": best.n_components, "components": [
        {"weight": float(w), "mean": m.tolist(), "covariance": c.tolist()}
        for w, m, c in zip(best.weights_, best.means_, best.covariances_)]}


def pmi_table(X):
    """Support and PMI of all AU pairs"""
    n = len(X)
    joint = (X.T.astype(np.float64) @ X) / n
    p = np.diag(joint)
    with np.errstate(divide="ignore", invalid="ignore"):
        pmi = np.log(joint / np.outer(p, p))
    return joint, np.where(joint > 0, pmi, -np.inf)


def select_pairs(X, expr, args):
    """AU-pair dictionary: global top-M, expression-contrastive top-N, Louvain pruning"""
    ij = [(i, j) for i in range(len(AUS)) for j in range(i + 1, len(AUS))]
    supp, pmi = pmi_table(X)
    rows = [(supp[p] * pmi[p], p, "Global") for p in ij if supp[p] >= args.min_support and pmi[p] > 0]
    chosen = sorted(rows, reverse=True)[:args.top_m]

    per_e = {e: pmi_table(X[expr == e]) for e in EXPRESSIONS}
    for e in EXPRESSIONS:
        s_e, pmi_e = per_e[e]
        rows = []
        for p in ij:
            if s_e[p] < args.min_support:
                continue
            c = pmi_e[p] - max(per_e[o][1][p] for o in EXPRESSIONS if o != e)  # Eq. 18
            if c > 0 and np.isfinite(c):
                rows.append((s_e[p] * c, p, e))
        chosen += sorted(rows, reverse=True)[:args.top_n]

    sources = {}
    for _, p, name in chosen:
        sources.setdefault(p, []).append(name)

    # AU graph with the pair association strength (PMI) as edge weight; Louvain communities
    g = nx.Graph()
    g.add_weighted_edges_from([(i, j, max(pmi[i, j], 1e-6)) for i, j in sources])
    community = {n: c for c, nodes in enumerate(nx.community.louvain_communities(g, weight="weight", seed=0)) for n in nodes}
    table = pd.DataFrame([{"AUi": AUS[i], "AUj": AUS[j], "support": supp[i, j], "PMI": pmi[i, j],
                           "score": supp[i, j] * pmi[i, j], "selected_by": "|".join(s),
                           "community": community[i] if community[i] == community[j] else -1}
                          for (i, j), s in sources.items()])
    # keep the highest-scoring pairs of each community; pairs that connect two communities are not representative of either
    table = table.sort_values("score", ascending=False)
    table["kept"] = (table.community >= 0) & (table.groupby("community").cumcount() < args.pairs_per_community)
    return table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--out_dir", default=PRIORS)
    p.add_argument("--alpha", type=float, default=0.5, help="Beta-Bernoulli smoothing (alpha = beta)")
    p.add_argument("--max_components", type=int, default=5, help="largest number of GMM components tried with BIC")
    p.add_argument("--min_support", type=float, default=0.005)
    p.add_argument("--top_m", type=int, default=20)
    p.add_argument("--top_n", type=int, default=5)
    p.add_argument("--pairs_per_community", type=int, default=5)
    p.add_argument("--n_jobs", type=int, default=16)
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    def save(name, obj):
        with open(os.path.join(args.out_dir, name), "w") as f:
            json.dump(obj, f, indent=1)

    df = pd.read_csv(args.csv, usecols=["Expression", "Valence", "Arousal"] + AUS).dropna()
    df = df[df.Expression.isin(EXPRESSIONS)]
    X, expr = df[AUS].to_numpy(np.int8), df.Expression.to_numpy()
    va = df[["Valence", "Arousal"]].to_numpy(np.float64).clip(-1, 1)
    print(f"{len(df)} images")
    run = Parallel(n_jobs=args.n_jobs)

    save("p_e.json", {e: float((expr == e).mean()) for e in EXPRESSIONS})
    save("p_au_given_e.json", {e: {a: float((X[expr == e, k].sum() + args.alpha) / ((expr == e).sum() + 2 * args.alpha))
                                            for k, a in enumerate(AUS)} for e in EXPRESSIONS})

    nodes = run(delayed(fit_node)(X[expr == e], k) for e in EXPRESSIONS for k in range(len(AUS)))
    mrf = {}
    for n, e in enumerate(EXPRESSIONS):
        part = nodes[n * len(AUS):(n + 1) * len(AUS)]
        J = np.stack([r for _, r in part])
        J = 0.5 * (J + J.T)  # Eq. 10
        mrf[e] = {"theta": {a: float(part[k][0]) for k, a in enumerate(AUS)},
                  "J": {a: {b: float(J[i, j]) for j, b in enumerate(AUS)} for i, a in enumerate(AUS)}}
    save("mrf_p_au_given_e.json", mrf)
    print("MRF done", flush=True)

    table = select_pairs(X, expr, args)
    table.to_csv(os.path.join(args.out_dir, "au_pairs.csv"), index=False)
    pairs = [(r.AUi, r.AUj) for r in table[table.kept].itertuples()]
    print(f"AU pairs: {len(table)} selected, {len(pairs)} after Louvain pruning")

    col = {a: X[:, k] == 1 for k, a in enumerate(AUS)}
    sets = [("e", e, expr == e) for e in EXPRESSIONS] + [("au", a, col[a]) for a in AUS] + \
           [("pair", f"{a}_{b}", col[a] & col[b]) for a, b in pairs]
    fits = run(delayed(fit_gmm)(va[m], args.max_components) for _, _, m in sets)
    for kind, name in (("e", "va_given_e.json"), ("au", "va_given_au.json"), ("pair", "va_given_au_pair.json")):
        save(name, {k: f for (t, k, _), f in zip(sets, fits) if t == kind})
    print("GMM components:", {k: f["K"] for (_, k, _), f in zip(sets, fits)})


if __name__ == "__main__":
    main()
