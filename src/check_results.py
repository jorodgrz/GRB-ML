"""Independent recomputation of the reported results, written separately from the analysis code
(imports nothing from src/). Reads data/processed and results/tables, recomputes every AUC,
median, Holm correction, bootstrap interval, encoder and baseline statistic, the look-alike
list, the brightness check, the precursor counts and the main-test power, and prints OK or BAD
for each against the reported value. Null p-values use a different random seed and 20,000
draws, so they are compared within Monte Carlo error. Run it before any revision of the paper.

Usage: .venv/bin/python src/check_results.py   (about 2 min)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

R = Path(__file__).resolve().parents[1]
T = R / "results" / "tables"
out = []
def check(name, mine, reported, tol):
    ok = abs(mine - reported) <= tol
    out.append(ok)
    print(f"{'OK ' if ok else 'BAD'} {name:58s} mine {mine:.6f}  reported {reported:.6f}  (tol {tol:g})")

meta = pd.read_csv(R / "data/processed/bat_t100_meta.csv", dtype={"grb": str})
flag = meta[[c for c in meta.columns if c.startswith("flag_")]].any(axis=1).to_numpy()
meta = meta[~flag].reset_index(drop=True)
grbs = meta.grb.to_numpy(); idx = {g: i for i, g in enumerate(grbs)}
t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
rank = t90 > 2
print("unflagged", len(meta), "ranking", rank.sum())
an = pd.read_csv(R / "anchors/anchors.csv", dtype=str)
A = [idx[g] for g in an[an.role == "merger_long"].grb if g in idx and rank[idx[g]]]
C = [idx[g] for g in an[an.role == "collapsar_sn"].grb if g in idx and rank[idx[g]]]
D = [idx[g] for g in an[an.role == "merger_long_disputed"].grb if g in idx and rank[idx[g]]]
print("consensus", sorted(grbs[A]), "\nsupernova", len(C), "disputed", sorted(grbs[D]))
is_anchor = np.isin(grbs, an.grb.to_numpy())
elig = np.flatnonzero(rank & ~is_anchor)
logc = np.log10(meta.norm_counts.astype(float).to_numpy())
Z = np.column_stack([logc, np.log10(t90)])
Z = (Z - Z[rank].mean(0)) / Z[rank].std(0)
pools = {a: elig[np.argsort(np.linalg.norm(Z[elig] - Z[a], axis=1), kind="stable")[:20]] for a in A + D}

def auc(p, n, less=False):
    p = p[np.isfinite(p)]; n = n[np.isfinite(n)]
    w = (p[:, None] < n) if less else (p[:, None] > n)
    ties = int((p[:, None] == n).sum())
    return w.mean(), ties
def null_p(f, pos, less=False, two=False, n=20000, seed=12345):
    rng = np.random.default_rng(seed)
    obs = auc(f[pos], f[C], less)[0]
    pl = [pools[a][np.isfinite(f[pools[a]])] for a in pos]
    nul = np.empty(n)
    for b in range(n):
        P = []
        for pool in pl:
            P.append(rng.choice(pool[~np.isin(pool, P)]))
        nul[b] = auc(f[np.array(P)], f[C], less)[0]
    hi = (1 + (nul >= obs).sum()) / (n + 1); lo = (1 + (nul <= obs).sum()) / (n + 1)
    return obs, nul.mean(), (min(1, 2 * min(hi, lo)) if two else hi)

feat = pd.read_csv(R / "data/processed/features.csv", dtype={"grb": str}).set_index("grb").reindex(grbs)
ft = pd.read_csv(T / "feature_tests.csv")
rep = lambda feature, pos="consensus", null="brightness_t90": ft[(ft.feature == feature) & (ft.positives == pos) & (ft.null == null)].iloc[0]
res = {}
for name, less, two in [("F1", False, False), ("F1_150", False, False), ("F2", False, True), ("F3_lag_s", True, False)]:
    f = feat[name].to_numpy(float)
    a, ties = auc(f[A], f[C], less)
    obs, nm, p = null_p(f, A, less, two)
    r = rep(name); res[name] = p
    print(f"   {name}: ties between merger and supernova values = {ties}; n with value {np.isfinite(f[A]).sum()}/{np.isfinite(f[C]).sum()}")
    check(f"{name} AUC", a, r.auc, 1e-6)
    check(f"{name} null mean (independent RNG, 20000 draws)", nm, r.null_mean, 0.01)
    check(f"{name} p (independent RNG; MC tolerance)", p, r.p_value, 4 * np.sqrt(max(p, 0.002) * (1 - p) / 1000) + 0.002)
# Holm over the three secondaries, using the reported p-values
ps = np.array([rep(n).p_value for n in ["F1_150", "F2", "F3_lag_s"]]); o = np.argsort(ps); adj = np.empty(3); run = 0
for r_, i in enumerate(o): run = max(run, (3 - r_) * ps[i]); adj[i] = min(1, run)
for n, v in zip(["F1_150", "F2", "F3_lag_s"], adj): check(f"Holm {n}", v, rep(n).p_holm_secondary, 1e-6)
f1 = feat.F1.to_numpy(float)
check("F1 with disputed added: AUC", auc(f1[A + D], f1[C])[0], rep("F1", "consensus_plus_disputed").auc, 1e-6)
summ = json.loads((T / "feature_tests_summary.json").read_text())["features"]
check("median F1 mergers", np.median(f1[A]), summ["F1"]["median_merger"], 1e-6)
check("median F1 supernova", np.median(f1[C]), summ["F1"]["median_supernova"], 1e-6)
f2 = feat.F2.to_numpy(float)
check("median F2 mergers", np.median(f2[A]), summ["F2"]["median_merger"], 1e-6)
check("median F2 supernova", np.median(f2[C]), summ["F2"]["median_supernova"], 1e-6)
print(f"   no tail: mergers {int(feat.no_tail.to_numpy()[A].sum())}, supernova {int(feat.no_tail.to_numpy()[C].sum())}")
rng = np.random.default_rng(99); bs = [auc(f1[rng.choice(A, 5)], f1[rng.choice(C, 17)])[0] for _ in range(20000)]
lo, hi = np.percentile(bs, [2.5, 97.5])
check("F1 bootstrap 2.5 % (independent RNG)", lo, summ["F1"]["auc_boot_p2.5_p97.5"][0], 0.03)
check("F1 bootstrap 97.5 % (independent RNG)", hi, summ["F1"]["auc_boot_p2.5_p97.5"][1], 0.03)
dc = json.loads((T / "disputed_check.json").read_text())
obs, nm, p = null_p(f2, D)
check("disputed F2 AUC", obs, dc["auc"], 1e-6); check("disputed F2 p (independent RNG)", p, dc["p_value"], 0.06)
check("disputed median F2", np.median(f2[D]), dc["median_F2_disputed"], 1e-6)

# representations: leave-one-out pair statistic, own implementation
def pair_stat(S):
    held, cp = [], []
    for a in A:
        q = [x for x in A if x != a]; s = S[:, q].mean(1)
        pool = rank.copy(); pool[q] = False
        def pct(t): return 100 * np.sum(s[pool] > s[t]) / (pool.sum() - 1)
        held.append(pct(a)); cp.append([pct(c) for c in C])
    return float((np.array(held)[:, None] < np.array(cp)).mean())
rn = pd.read_csv(T / "representation_nulls.csv"); rn = rn[rn.test == "null_brightness_t90"].set_index("representation")
for s in [0, 1, 2]:
    z = np.load(R / f"data/processed/encoder/embeddings_seed{s}.npz", allow_pickle=True)
    keyg = [k for k in z.files if z[k].dtype.kind in "OU"][0]; keyh = [k for k in z.files if z[k].ndim == 2][0]
    eg = z[keyg].astype(str); H = z[keyh]; m = {g: i for i, g in enumerate(eg)}
    H = H[[m[g] for g in grbs]]; Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    check(f"encoder seed {s} pair statistic", pair_stat(Hn @ Hn.T), rn.loc[f"encoder_seed{s}"].frac_pairs_consensus_ranks_higher, 1e-6)
c4 = meta[["counts_15_25", "counts_25_50", "counts_50_100", "counts_100_350"]].astype(float).to_numpy()
lh = np.log10(np.clip((c4[:, 2] + c4[:, 3]) / (c4[:, 0] + c4[:, 1]), 1e-3, None))
# standardized over all unflagged bursts, as in src/rank_evaluate.py
X = np.column_stack([np.log10(t90), lh]); X = (X - X.mean(0)) / X.std(0)
dist = -np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
check("T90+hardness baseline pair statistic", pair_stat(dist), rn.loc["t90_hardness"].frac_pairs_consensus_ranks_higher, 1e-6)
X3 = np.column_stack([np.log10(t90), lh, logc]); X3 = (X3 - X3.mean(0)) / X3.std(0)
dist3 = -np.sqrt(((X3[:, None, :] - X3[None, :, :]) ** 2).sum(-1))
check("T90+hardness+counts baseline pair statistic", pair_stat(dist3), rn.loc["t90_hardness_counts"].frac_pairs_consensus_ranks_higher, 1e-6)
eb = pd.read_csv(T / "encoder_vs_baselines.csv")
for _, r_ in eb.iterrows():
    mine = rn.loc[r_.representation].frac_pairs_consensus_ranks_higher - rn.loc[r_.baseline].frac_pairs_consensus_ranks_higher
    check(f"difference {r_.representation} - {r_.baseline}", mine, r_.difference, 1e-6)

# lookalikes, brightness proxy, precursors, power
tops = [set(pd.read_csv(T / f"top50_{n}.csv", dtype={"grb": str}).grb) for n in ["encoder_seed0", "encoder_seed1", "encoder_seed2", "fourier"]]
print("   bursts in all four top-50 lists:", sorted(set.intersection(*tops)))
bd = pd.read_csv(T / "brightness_vs_fluence_data.csv")
check("brightness Spearman rho", spearmanr(bd.iloc[:, 0], bd.iloc[:, 1])[0], 0.993, 0.0005)
pf = pd.read_csv(R / "data/processed/precursor_flags.csv", dtype={"grb": str})
pr = pd.read_csv(T / "precursor_recall_limao2022.csv", dtype={"grb": str})
print(f"   precursor flags: {int(pf.precursor.sum())} of {len(pf)}; Li & Mao recall {int(pr.flagged.sum())} of {len(pr)}")
rp = pd.read_csv(T / "power_main_test_replicates.csv")
g = rp.groupby("delta").agg(mean_auc=("auc", "mean"), power=("p_value", lambda p: (p < 0.05).mean()))
check("main-test power: smallest mean AUC with power >= 0.8", g[g.power >= 0.8].mean_auc.min(), 0.8061764705882354, 1e-4)
print(f"\n{sum(out)} of {len(out)} checks agree")
raise SystemExit(0 if all(out) else 1)
