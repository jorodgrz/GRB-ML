"""Ranking and leave-one-anchor-out evaluation (decision D11 in DECISIONS.md, fixed before
training). Runs the same test on the encoder representations (one per seed) and on three
baselines.

Representations compared:
  encoder_seed<S>  64-d h from src/encoder.py (data/processed/encoder/embeddings_seed<S>.npz)
  fourier          Jespersen et al. 2020 Fourier amplitudes (src/baseline_jespersen.py)
  fourier_pca50    PCA, 50 components, of the Fourier amplitudes
  t90_hardness     [log10 T90, log10 (50-350 keV / 15-50 keV counts)], standardized
Score: mean cosine similarity to the query anchors (negative Euclidean distance for
t90_hardness, which has only two dimensions).

Outputs: results/ranking_eval.{pdf,png,json} + _data.csv (figure: held-out merger and collapsar
percentiles per representation), results/ranking_eval_table.csv (all numbers),
results/ranking_top20_<rep>.csv (full-query top 20 for each representation).
Usage: .venv/bin/python src/rank_evaluate.py [--seeds 0 1 2]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from baseline_jespersen import fourier_features, jespersen_labels, load_sample
from plotstyle import DOUBLE_COLUMN_IN, OKABE_ITO, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
ENC = ROOT / "data" / "processed" / "encoder"
RESULTS = ROOT / "results"
MERGER_LONG = ["060614", "211211A", "211227A"]
COLLAPSAR = ["100316D", "130427A", "161219B", "171205A", "190829A"]
# D12 (2026-11-01, revised the same day before any D12 result was seen). Consensus of
# Yang et al. 2026 (arXiv:2609.20787) and Levan et al. 2026 (arXiv:2607.26133); all have BAT data.
# 050219A moved from CONSENSUS to DISPUTED (user, 2026-11-01): host-only evidence, no SN limit.
CONSENSUS = ["050724", "060614", "191019A", "211211A", "211227A"]
DISPUTED = ["050219A", "061021", "060428B", "200716C", "051109B", "111005A"]  # not summarized
# D12 collapsars: spectroscopic supernova, no published dispute, unflagged BAT data (060218: D6).
COLLAPSAR_D12 = COLLAPSAR + ["120422A", "150818A", "180728A", "120714B", "130831A", "091127",
                             "201015A", "050525A", "081007", "101219B", "130215A", "240825A"]
# D13 (2026-11-01, fixed before any D12 or D13 result was seen). See DECISIONS.md.
K_MATCH = 50      # duration-matched comparison set: the 50 nearest bursts in log10 T90
N_NULL = 1000     # random-anchor draws per representation
NULL_SEED = 0
KN_CLAIMS = ["050724", "061006", "070714B", "080503"]  # papers/NOTES.md (Rossi+20, Nicholl+24)
ANCHORS_CSV = ROOT / "anchors" / "anchors.csv"
EE_CSV = ROOT / "anchors" / "known_ee_gc2023.csv"


def cosine_scores(H, q_idx):
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    return (Hn @ Hn[q_idx].T).mean(1)


def euclid_scores(H, q_idx):
    return -np.linalg.norm(H[:, None, :] - H[q_idx][None], axis=2).mean(1)


def percentile_rank(scores, rank_mask, exclude, target):
    """Percentile (0 = top) of target among ranking-set bursts, excluding the query bursts."""
    pool = rank_mask.copy()
    pool[exclude] = False
    pool[target] = True
    better = np.sum(scores[pool] > scores[target])
    return 100.0 * better / (pool.sum() - 1)


def evaluate(name, H, grbs, rank_mask, score_fn):
    idx = {g: i for i, g in enumerate(grbs)}
    rows = []
    for held in MERGER_LONG:
        q = [idx[g] for g in MERGER_LONG if g != held]
        s = score_fn(H, q)
        row = {"representation": name, "held_out": held,
               "held_out_pct": percentile_rank(s, rank_mask, q, idx[held])}
        for c in COLLAPSAR:
            row[f"pct_{c}"] = percentile_rank(s, rank_mask, q, idx[c])
        rows.append(row)
    return rows


def evaluate_d12(name, H, grbs, rank_mask, score_fn):
    """D12: (a) leave-one-out over CONSENSUS (query = the other four);
    (b) query = all CONSENSUS bursts, percentile of each DISPUTED burst.
    Collapsar percentiles under the same queries. Same percentile definition as D11."""
    idx = {g: i for i, g in enumerate(grbs)}
    rows = []
    tests = [("consensus_loo", held, [g for g in CONSENSUS if g != held]) for held in CONSENSUS]
    tests += [("disputed_vs_consensus", t, CONSENSUS) for t in DISPUTED]
    for test, target, query in tests:
        q = [idx[g] for g in query]
        s = score_fn(H, q)
        row = {"representation": name, "test": test, "target": target,
               "target_pct": percentile_rank(s, rank_mask, q, idx[target])}
        for c in COLLAPSAR_D12:
            row[f"pct_{c}"] = percentile_rank(s, rank_mask, q, idx[c])
        rows.append(row)
    return rows


def summarize_d12(rows):
    """Summary metrics for the consensus leave-one-out test only (disputed bursts are listed
    per burst in the table and not summarized, by decision D12)."""
    df = pd.DataFrame(rows)
    df = df[df.test == "consensus_loo"]
    out = []
    for rep, g in df.groupby("representation", sort=False):
        coll = g[[f"pct_{c}" for c in COLLAPSAR_D12]].to_numpy()
        out.append({"representation": rep, "mean_held_out_consensus_pct": g.target_pct.mean(),
                    "mean_collapsar_pct": coll.mean(),
                    "frac_pairs_consensus_ranks_higher": (g.target_pct.to_numpy()[:, None] < coll).mean()})
    return pd.DataFrame(out)


def summarize(rows):
    df = pd.DataFrame(rows)
    out = []
    for rep, g in df.groupby("representation", sort=False):
        coll = g[[f"pct_{c}" for c in COLLAPSAR]].to_numpy()
        pairs = (g.held_out_pct.to_numpy()[:, None] < coll).mean()
        out.append({"representation": rep, "mean_held_out_merger_pct": g.held_out_pct.mean(),
                    "mean_collapsar_pct": coll.mean(), "frac_pairs_merger_ranks_higher": pairs})
    return pd.DataFrame(out)


def diagnostics(name, H, grbs, rank_mask, meta, score_fn, labels):
    idx = {g: i for i, g in enumerate(grbs)}
    q = [idx[g] for g in MERGER_LONG]
    s = score_fn(H, q)
    pool = rank_mask.copy(); pool[q] = False
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    bright = np.log10(pd.to_numeric(meta.norm_counts).to_numpy())
    rho_b = spearmanr(s[pool], bright[pool]).statistic
    rho_t = spearmanr(s[pool], np.log10(t90[pool])).statistic
    order = np.flatnonzero(pool)[np.argsort(-s[pool])]
    top50 = order[:50]
    top = pd.DataFrame({"rank": np.arange(1, 21), "grb": grbs[order[:20]], "score": s[order[:20]],
                        "t90_s": t90[order[:20]], "total_counts": 10 ** bright[order[:20]],
                        "j20_label": labels[order[:20]]})
    top.to_csv(RESULTS / f"ranking_top20_{name}.csv", index=False, float_format="%.4g")
    return {"representation": name, "spearman_score_vs_log_counts": rho_b,
            "spearman_score_vs_log_t90": rho_t,
            "frac_top50_t90_below_4s": float(np.mean(t90[top50] < 4.0))}


# ---------------------------------------------------------------- D13 ------------------------
def sim_matrix(H, kind):
    """All-pairs similarity. cosine: same values as cosine_scores; euclid: minus the distance,
    so mean over query columns equals euclid_scores. No copy of H is made."""
    G = H @ H.T
    if kind == "cosine":
        n = np.sqrt(np.diag(G))
        return G / np.outer(n, n)
    sq = np.diag(G)
    return -np.sqrt(np.clip(sq[:, None] + sq[None, :] - 2.0 * G, 0.0, None))


def pct_many(s, rank_mask, q, targets):
    """percentile_rank for several targets at once (identical definition)."""
    pool = rank_mask.copy()
    pool[q] = False
    pool[targets] = True
    srt = np.sort(s[pool])
    better = srt.size - np.searchsorted(srt, s[targets], side="right")
    return 100.0 * better / (pool.sum() - 1)


def t90_neighbors(t90, cand, target, k=K_MATCH):
    cand = cand[cand != target]
    d = np.abs(np.log10(t90[cand]) - np.log10(t90[target]))
    return cand[np.argsort(d, kind="stable")[:k]]


def matched_pct(s, t90, rank_mask, q, target, k=K_MATCH):
    """Percentile (0 = top) of target among its k nearest ranking-set bursts in log10 T90
    (query anchors excluded)."""
    pool = rank_mask.copy()
    pool[q] = False
    nb = t90_neighbors(t90, np.flatnonzero(pool), target, k)
    return 100.0 * np.sum(s[nb] > s[target]) / k


def loo(S, anchors, coll, rank_mask, agg="mean", t90=None, matched=False):
    """Leave-one-out over anchors. Returns held-out percentiles [n] and collapsar
    percentiles [n, n_coll]."""
    held, cp = [], []
    for j, a in enumerate(anchors):
        q = [x for x in anchors if x != a]
        s = S[:, q].mean(1) if agg == "mean" else S[:, q].max(1)
        if matched:
            held.append(matched_pct(s, t90, rank_mask, q, a))
            cp.append([matched_pct(s, t90, rank_mask, q, c) for c in coll])
        else:
            p = pct_many(s, rank_mask, q, np.array([a] + list(coll)))
            held.append(p[0]); cp.append(p[1:])
    return np.array(held), np.array(cp)


def pair_stat(held, cp):
    return float((held[:, None] < cp).mean())


def d13(name, S, grbs, rank_mask, t90, anchor_idx):
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in CONSENSUS]
    C = [idx[g] for g in COLLAPSAR_D12]
    rows = []
    for label, kw in [("mean_score_standard_pct", {}),
                      ("mean_score_duration_matched_pct", {"t90": t90, "matched": True}),
                      ("max_score_standard_pct", {"agg": "max"})]:
        h, c = loo(S, A, C, rank_mask, **kw)
        rows.append({"representation": name, "test": label,
                     "mean_held_out_consensus_pct": h.mean(), "mean_collapsar_pct": c.mean(),
                     "frac_pairs_consensus_ranks_higher": pair_stat(h, c),
                     **{f"held_{g}": v for g, v in zip(CONSENSUS, h)}})
    # Random-anchor null for the D12(a) statistic (mean score, standard percentile).
    t_obs = rows[0]["frac_pairs_consensus_ranks_higher"]
    eligible = np.flatnonzero(rank_mask & ~np.isin(np.arange(len(grbs)), anchor_idx))
    rng = np.random.default_rng(NULL_SEED)
    nbrs = [t90_neighbors(t90, eligible, a) for a in A]
    for kind in ("random", "duration_matched"):
        null = np.empty(N_NULL)
        for b in range(N_NULL):
            if kind == "random":
                P = list(rng.choice(eligible, size=len(A), replace=False))
            else:
                P = []
                for nb in nbrs:
                    nb = nb[~np.isin(nb, P)]
                    P.append(int(rng.choice(nb)))
            h, c = loo(S, P, C, rank_mask)
            null[b] = pair_stat(h, c)
        rows.append({"representation": name, "test": f"null_{kind}",
                     "frac_pairs_consensus_ranks_higher": t_obs,
                     "null_mean": null.mean(), "null_p95": np.percentile(null, 95),
                     "p_value": (1 + np.sum(null >= t_obs)) / (N_NULL + 1)})
    return rows


def candidate_flags(name, S, grbs, rank_mask, t90, labels):
    """Top 50 of the full consensus query, with flags for bursts that are already known."""
    idx = {g: i for i, g in enumerate(grbs)}
    q = [idx[g] for g in CONSENSUS]
    s = S[:, q].mean(1)
    pool = rank_mask.copy(); pool[q] = False
    order = np.flatnonzero(pool)[np.argsort(-s[pool], kind="stable")][:50]
    an = pd.read_csv(ANCHORS_CSV, dtype=str)
    role = dict(zip(an.grb, an.role))
    ee = pd.read_csv(EE_CSV, dtype=str).dropna(subset=["grb_in_our_sample"])
    ee_tab = ee.groupby("grb_in_our_sample").table.agg(lambda x: ";".join(sorted(set(x))))
    df = pd.DataFrame({"rank": np.arange(1, len(order) + 1), "grb": grbs[order],
                       "score": s[order], "t90_s": t90[order], "j20_label": labels[order]})
    df["anchor_role"] = df.grb.map(role).fillna("")
    df["gc2023_ee"] = df.grb.map(ee_tab).fillna("")
    df["kilonova_claim"] = df.grb.isin(KN_CLAIMS)
    df["previously_flagged"] = (df.anchor_role != "") | (df.gc2023_ee != "") | df.kilonova_claim
    df.to_csv(RESULTS / f"ranking_top50_d13_{name}.csv", index=False, float_format="%.4g")
    return {"representation": name, "top50_previously_flagged": int(df.previously_flagged.sum()),
            "top50_new": int((~df.previously_flagged).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    meta, lcs = load_sample()
    grbs = meta.grb.to_numpy()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    rank_mask = t90 > 2.0
    labels = jespersen_labels(meta.grb, meta.grb_batcat)
    for g in MERGER_LONG + COLLAPSAR_D12 + CONSENSUS + DISPUTED:
        assert g in set(grbs), f"anchor {g} missing from sample"

    reps = {}
    for s in args.seeds:
        z = np.load(ENC / f"embeddings_seed{s}.npz", allow_pickle=True)
        assert list(z["grb"]) == list(grbs), "embedding order differs from sample order"
        reps[f"encoder_seed{s}"] = (z["h"].astype(np.float64), cosine_scores)
    F, _ = fourier_features(lcs)
    F = F.astype(np.float64)
    reps["fourier"] = (F, cosine_scores)
    reps["fourier_pca50"] = (PCA(n_components=50, random_state=0).fit_transform(F), cosine_scores)
    c = meta[["counts_15_25", "counts_25_50", "counts_50_100", "counts_100_350"]].astype(float)
    hard = (c.counts_50_100 + c.counts_100_350) / (c.counts_15_25 + c.counts_25_50)
    X = np.column_stack([np.log10(t90), np.log10(hard.clip(lower=1e-3))])
    reps["t90_hardness"] = ((X - X.mean(0)) / X.std(0), euclid_scores)
    n_hard_clipped = int((hard <= 1e-3).sum())

    rows, diags = [], []
    for name, (H, fn) in reps.items():
        rows += evaluate(name, H, grbs, rank_mask, fn)
        diags.append(diagnostics(name, H, grbs, rank_mask, meta, fn, labels))
    per = pd.DataFrame(rows)
    summ = summarize(rows).merge(pd.DataFrame(diags), on="representation")
    per.to_csv(RESULTS / "ranking_eval_table.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 200)
    print(per.round(1).to_string(index=False))
    print()
    print(summ.round(3).to_string(index=False))
    print(f"\nranking set: {rank_mask.sum()} bursts; hardness ratios clipped at 1e-3: {n_hard_clipped}")

    # D12, reported separately; D11 above is unchanged.
    rows12 = []
    for name, (H, fn) in reps.items():
        rows12 += evaluate_d12(name, H, grbs, rank_mask, fn)
    per12 = pd.DataFrame(rows12)
    summ12 = summarize_d12(rows12)
    per12.to_csv(RESULTS / "ranking_eval_d12_table.csv", index=False, float_format="%.2f")
    summ12.to_csv(RESULTS / "ranking_eval_d12_summary.csv", index=False, float_format="%.4f")
    print("\nD12 (consensus of Yang et al. 2026 and Levan et al. 2026)")
    print(per12.round(1).to_string(index=False))
    print()
    print(summ12.round(3).to_string(index=False))

    # D13: duration-matched test, nearest-anchor score, random-anchor null, candidate flags.
    an = pd.read_csv(ANCHORS_CSV, dtype=str)
    anchor_idx = np.flatnonzero(np.isin(grbs, an.grb.to_numpy()))
    rows13, flags = [], []
    for name, (H, fn) in reps.items():
        S = sim_matrix(H, "cosine" if fn is cosine_scores else "euclid")
        rows13 += d13(name, S, grbs, rank_mask, t90, anchor_idx)
        flags.append(candidate_flags(name, S, grbs, rank_mask, t90, labels))
        del S
    t13 = pd.DataFrame(rows13).merge(pd.DataFrame(flags), on="representation", how="left")
    t13.to_csv(RESULTS / "ranking_eval_d13.csv", index=False, float_format="%.4f")
    print("\nD13 (duration-matched, nearest-anchor score, random-anchor null, candidate flags)")
    print(t13.round(3).to_string(index=False))

    # Figure: per representation, held-out merger percentiles vs collapsar percentiles.
    apply_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 2.8))
    names = list(reps)
    markers = {"060614": "o", "211211A": "s", "211227A": "D"}
    for k, rep in enumerate(names):
        g = per[per.representation == rep]
        coll = g[[f"pct_{c}" for c in COLLAPSAR]].to_numpy().ravel()
        ax.scatter(np.full(coll.size, k + 0.12), coll, s=10, marker="x", c="0.45", lw=0.7,
                   label="collapsar_sn anchors" if k == 0 else None)
        for r in g.itertuples():
            ax.scatter(k - 0.12, r.held_out_pct, s=22, marker=markers[r.held_out],
                       facecolor="none", edgecolor=OKABE_ITO["vermillion"], lw=1.0,
                       label=f"held-out {r.held_out}" if k == 0 else None)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("_", "\n") for n in names], fontsize=7)
    ax.minorticks_off(); ax.yaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.set_ylim(102, -2)
    ax.set_ylabel("Rank percentile (0 = most similar)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01), ncol=4, fontsize=7, borderaxespad=0)

    caption = (
        "Leave-one-anchor-out test (decision D11). For each representation, each merger_long "
        "anchor with BAT data is held out in turn and the other two form the query; bursts in "
        f"the ranking set ({rank_mask.sum()} bursts with BAT GRB Catalog T90 > 2 s, query "
        "anchors removed) are ranked by mean cosine similarity to the query (negative "
        "Euclidean distance for t90_hardness). Open red markers: percentile rank of the "
        "held-out merger anchor (0 = most similar). Gray crosses: percentile ranks of the five "
        "collapsar_sn anchors under the same three queries. Encoder seeds are independent "
        "trainings. Fourier: Jespersen et al. (2020) features."
    )
    data = {"rep_index": [], "held_out_index": [], "held_out_pct": []}
    for k, rep in enumerate(names):
        for j, r in enumerate(per[per.representation == rep].itertuples()):
            data["rep_index"].append(k); data["held_out_index"].append(j)
            data["held_out_pct"].append(r.held_out_pct)
    inputs = [ENC / f"embeddings_seed{s}.npz" for s in args.seeds] + [
        ROOT / "data" / "processed" / "bat_t100.npz", ROOT / "data" / "processed" / "bat_t100_meta.csv"]
    save_figure(fig, "ranking_eval", caption, inputs=inputs, script=__file__,
                parameters={"representations": names, "merger_long": MERGER_LONG,
                            "collapsar_sn": COLLAPSAR, "n_ranking_set": int(rank_mask.sum()),
                            "summary": summ.round(4).to_dict(orient="records")},
                data={k: np.array(v, float) for k, v in data.items()},
                notes=["rep_index follows parameters.representations; held_out_index follows "
                       "060614, 211211A, 211227A.",
                       "Small-number test: three merger_long anchors, one tentative (211227A)."])


if __name__ == "__main__":
    main()
