"""Ranking and leave-one-anchor-out evaluation (decision D11, fixed before
training). Runs the same test on the encoder representations (one per seed) and on three
baselines.

Representations compared:
  encoder_seed<S>  64-d h from src/encoder.py (data/processed/encoder/embeddings_seed<S>.npz)
  fourier          Jespersen et al. 2020 Fourier amplitudes (src/baseline_jespersen.py)
  fourier_pca50    PCA, 50 components, of the Fourier amplitudes
  t90_hardness     [log10 T90, log10 (50-350 keV / 15-50 keV counts)], standardized
  t90_hardness_counts  t90_hardness plus log10 total counts (`norm_counts`), standardized (D16)
Score: mean cosine similarity to the query anchors (negative Euclidean distance for
t90_hardness and t90_hardness_counts, which have only two and three dimensions).

D16 (2026-12-06, fixed before any ranking result): brightness-matched random-anchor nulls for
the D12(a) statistic, anchor brightness percentiles, and the reading rule.

Outputs: results/figures/merger_rank_by_representation.{pdf,png,json} + _data.csv (figure: held-out merger and collapsar
percentiles per representation), results/tables/loo_three_mergers.csv (all numbers),
results/tables/top20_<rep>.csv (full-query top 20 for each representation).
D16: results/tables/representation_nulls.csv (nulls per representation), results/tables/representation_verdicts.csv
(reading rule), results/tables/anchor_brightness.csv.
D14 (needs data/processed/precursor_flags.csv from src/precursor.py; skipped if absent):
results/tables/top50_precursor_enrichment.csv (precursor enrichment in each top 50), results/tables/precursor_anchor_flags.csv.
Usage: .venv/bin/python src/rank_evaluate.py [--seeds 0 1 2]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr
from sklearn.decomposition import PCA

from baseline_jespersen import fourier_features, jespersen_labels, load_sample
from plotstyle import (DOUBLE_COLUMN_IN, OKABE_ITO, ROLE_STYLE, apply_style, plt, rep_label,
                       save_figure)

ROOT = Path(__file__).resolve().parents[1]
ENC = ROOT / "data" / "processed" / "encoder"
TABLES = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
MERGER_LONG = ["060614", "211211A", "211227A"]
COLLAPSAR = ["100316D", "130427A", "161219B", "171205A", "190829A"]
# D12 (2026-11-01, revised the same day before any D12 result was seen). Consensus of
# Yang et al. 2026 (arXiv:2609.20787) and Levan et al. 2026 (arXiv:2607.26133); all have BAT data.
# 050219A moved from CONSENSUS to DISPUTED (user, 2026-11-01): host-only evidence, no SN limit.
CONSENSUS = ["050724", "060614", "191019A", "211211A", "211227A"]
DISPUTED = ["050219A", "061021", "060428B", "200716C", "051109B", "111005A"]  # not summarized
# D12 collapsars: spectroscopic supernova, no published dispute, unflagged BAT data (060218: D6).
SUPERNOVA = COLLAPSAR + ["120422A", "150818A", "180728A", "120714B", "130831A", "091127",
                             "201015A", "050525A", "081007", "101219B", "130215A", "240825A"]
# D13 (2026-11-01, fixed before any D12 or D13 result was seen).
K_MATCH = 50      # duration-matched comparison set: the 50 nearest bursts in log10 T90
K_NULL = 20       # D19: replacement pool size of every matched null (D16, D17(d), D17(f))
N_NULL = 1000     # random-anchor draws per representation
NULL_SEED = 0
KN_CLAIMS = ["050724", "061006", "070714B", "080503"]  # papers/NOTES.md (Rossi+20, Nicholl+24)
ANCHORS_CSV = ROOT / "anchors" / "anchors.csv"
PRECURSOR_CSV = ROOT / "data" / "processed" / "precursor_flags.csv"  # D14, src/precursor.py
EE_CSV = ROOT / "anchors" / "known_ee_gc2023.csv"
# D16 (2026-12-06, fixed before any D11-D16 result was seen).
N_DECILES = 10    # brightness deciles of log10 norm_counts over the ranking set (as in D14)
ALPHA = 0.05      # one-sided level of the D16 primary test
T90_BASELINES = ["t90_hardness", "t90_hardness_counts"]
# D17 (2026-12-06, fixed before any D11-D17 result was seen).
N_BOOT = 2000     # D17(b) bootstrap resamples of anchors
BOOT_SEED = 0


def cosine_scores(H, q_idx):
    Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
    return (Hn @ Hn[q_idx].T).mean(1)


def euclid_scores(H, q_idx):
    """Mean negative Euclidean distance to the query bursts (computed via dot products, so
    no [n, q, d] array is built; same values as the direct formula to ~1e-12 relative)."""
    Q = H[q_idx]
    d2 = (H * H).sum(1)[:, None] + (Q * Q).sum(1)[None, :] - 2.0 * H @ Q.T
    return -np.sqrt(np.clip(d2, 0.0, None)).mean(1)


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


def evaluate_consensus_loo(name, H, grbs, rank_mask, score_fn):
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
        for c in SUPERNOVA:
            row[f"pct_{c}"] = percentile_rank(s, rank_mask, q, idx[c])
        rows.append(row)
    return rows


def summarize_consensus_loo(rows):
    """Summary metrics for the consensus leave-one-out test only (disputed bursts are listed
    per burst in the table and not summarized, by decision D12)."""
    df = pd.DataFrame(rows)
    df = df[df.test == "consensus_loo"]
    out = []
    for rep, g in df.groupby("representation", sort=False):
        coll = g[[f"pct_{c}" for c in SUPERNOVA]].to_numpy()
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
    top.to_csv(TABLES / f"top20_{name}.csv", index=False, float_format="%.4g")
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


def t90_matched_test(name, S, grbs, rank_mask, t90, anchor_idx):
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in CONSENSUS]
    C = [idx[g] for g in SUPERNOVA]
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
    df.to_csv(TABLES / f"top50_{name}.csv", index=False, float_format="%.4g")
    return {"representation": name, "top50_previously_flagged": int(df.previously_flagged.sum()),
            "top50_new": int((~df.previously_flagged).sum())}


# ---------------------------------------------------------------- D14 ------------------------
def top50_three_mergers(H, grbs, rank_mask, score_fn):
    """The top 50 of the D11 diagnostics (query = MERGER_LONG; query bursts not ranked)."""
    idx = {g: i for i, g in enumerate(grbs)}
    q = [idx[g] for g in MERGER_LONG]
    s = score_fn(H, q)
    pool = rank_mask.copy(); pool[q] = False
    return np.flatnonzero(pool)[np.argsort(-s[pool], kind="stable")][:50], pool


def precursor_enrichment(name, H, score_fn, grbs, rank_mask, log_counts, prec):
    """D14: precursor fraction in the top 50 against the ranking set (one-sided hypergeometric)
    and against N_NULL random 50-burst sets matched in brightness decile (each top-50 burst
    replaced by a random ranking-set burst of its decile, without replacement)."""
    top, pool = top50_three_mergers(H, grbs, rank_mask, score_fn)
    k, n = int(prec[top].sum()), len(top)
    M, K = int(pool.sum()), int(prec[pool].sum())
    dec = brightness_deciles(log_counts, rank_mask)
    cand = {d: np.flatnonzero(pool & (dec == d)) for d in np.unique(dec[top])}
    rng = np.random.default_rng(NULL_SEED)
    null = np.empty(N_NULL)
    for b in range(N_NULL):
        pick = []
        for d in dec[top]:
            c = cand[d][~np.isin(cand[d], pick)]
            pick.append(int(rng.choice(c)))
        null[b] = prec[pick].mean()
    # D17(f), secondary: each top-50 burst replaced by one of the K_NULL (D19) ranking-set
    # bursts nearest to it in log10 norm_counts that have not been drawn yet in this draw
    # (top-50 pools overlap, so fixed pools of 20 run out when drawing without replacement).
    pool_idx = np.flatnonzero(pool)
    order = [pool_idx[np.argsort(np.abs(log_counts[pool_idx] - log_counts[t]), kind="stable")]
             for t in top]
    order = [o[o != t] for o, t in zip(order, top)]
    rng = np.random.default_rng(NULL_SEED)
    null_nn = np.empty(N_NULL)
    for b in range(N_NULL):
        pick = []
        for o in order:
            c = o[~np.isin(o, pick)][:K_NULL]
            pick.append(int(rng.choice(c)))
        null_nn[b] = prec[pick].mean()
    return {"representation": name, "top50_precursor": k, "top50_fraction": k / n,
            "ranking_set_fraction": K / M,
            "p_hypergeom_one_sided": float(hypergeom.sf(k - 1, M, K, n)),
            "matched_null_mean": null.mean(), "matched_null_p95": np.percentile(null, 95),
            "p_brightness_matched": (1 + np.sum(null >= k / n)) / (N_NULL + 1),
            "nn_null_mean": null_nn.mean(),
            "p_brightness_nn": (1 + np.sum(null_nn >= k / n)) / (N_NULL + 1)}


# ---------------------------------------------------------------- D16 ------------------------
def brightness_deciles(log_counts, rank_mask, n=N_DECILES):
    """Decile index (0 = faintest) of every burst, with edges from the ranking set only."""
    edges = np.quantile(log_counts[rank_mask], np.linspace(0, 1, n + 1)[1:-1])
    return np.searchsorted(edges, log_counts, side="right")


def matched_pools(anchors, eligible, log_counts, t90, rank_mask, k=K_NULL, log_hard=None):
    """Per anchor, the candidate replacements for the D16 nulls:
    'brightness_decile': eligible bursts in the anchor's brightness decile;
    'brightness_t90': the k eligible bursts nearest the anchor in (log10 norm_counts,
    log10 T90), each standardized over the ranking set.
    D17(d), if log_hard is given: 'brightness_t90_hardness': the k nearest in (log10
    norm_counts, log10 T90, log10 hardness), standardized the same way."""
    dec = brightness_deciles(log_counts, rank_mask)
    pools = {"brightness_decile": [], "brightness_t90": []}
    spaces = {"brightness_t90": np.column_stack([log_counts, np.log10(t90)])}
    if log_hard is not None:
        pools["brightness_t90_hardness"] = []
        spaces["brightness_t90_hardness"] = np.column_stack([log_counts, np.log10(t90), log_hard])
    Zs = {kind: (X - X[rank_mask].mean(0)) / X[rank_mask].std(0) for kind, X in spaces.items()}
    for a in anchors:
        pools["brightness_decile"].append(eligible[dec[eligible] == dec[a]])
        for kind, Z in Zs.items():
            d = np.linalg.norm(Z[eligible] - Z[a], axis=1)
            pools[kind].append(eligible[np.argsort(d, kind="stable")[:k]])
    return pools


def matching_balance(name, pools, anchors, grbs, log_counts, t90, log_hard):
    """D17(c): per null and anchor, how far the candidate replacements are from the anchor."""
    rows = []
    for kind, plist in pools.items():
        for a, pool in zip(anchors, plist):
            row = {"representation": name, "null": kind, "anchor": grbs[a], "pool_size": len(pool)}
            for var, x in (("log10_norm_counts", log_counts), ("log10_t90", np.log10(t90)),
                           ("log10_hardness", log_hard)):
                d = np.abs(x[pool] - x[a])
                row[f"median_abs_d_{var}"] = float(np.median(d))
                row[f"max_abs_d_{var}"] = float(d.max())
            rows.append(row)
    return rows


def anchor_bootstrap(hc, reps_a, reps_b, n_boot=N_BOOT, seed=BOOT_SEED):
    """D17(b): bootstrap over held-out consensus anchors (rows) and supernova anchors (columns)
    of the difference in the D12(a) statistic between two representations. hc[rep] = (h, c)
    from loo(); the same resampled rows and columns are used for both representations."""
    rng = np.random.default_rng(seed)
    out = []
    for a in reps_a:
        for b in reps_b:
            (ha, ca), (hb, cb) = hc[a], hc[b]
            diffs = np.empty(n_boot)
            for k in range(n_boot):
                i = rng.integers(0, len(ha), len(ha))
                j = rng.integers(0, ca.shape[1], ca.shape[1])
                diffs[k] = pair_stat(ha[i], ca[np.ix_(i, j)]) - pair_stat(hb[i], cb[np.ix_(i, j)])
            out.append({"representation": a, "baseline": b,
                        "difference": pair_stat(ha, ca) - pair_stat(hb, cb),
                        "ci95_low": float(np.percentile(diffs, 2.5)),
                        "ci95_high": float(np.percentile(diffs, 97.5)), "n_boot": n_boot})
    return out


def representation_nulls(name, S, grbs, rank_mask, t90, log_counts, anchor_idx, nulls_out=None, log_hard=None,
        extras=None, hardness_null=False):
    """D16(a): random-anchor nulls matched in brightness, and in brightness and T90, for the
    D12(a) statistic (mean score, standard percentile; same as D13 rows[0]). log_hard is used
    for the D17(c) balance rows. The D17(d) null matched also in hardness is computed only with
    hardness_null=True (tests): D21 drops it for representations, which fail the D19 leak check.
    If nulls_out is a dict, the null draws are stored in nulls_out[(name, kind)] (figure only).
    If extras is a dict, extras['hc'][name] = (h, c) (for D17(b)) and extras['balance'] gets
    the D17(c) rows."""
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in CONSENSUS]
    C = [idx[g] for g in SUPERNOVA]
    h, c = loo(S, A, C, rank_mask)
    t_obs = pair_stat(h, c)
    eligible = np.flatnonzero(rank_mask & ~np.isin(np.arange(len(grbs)), anchor_idx))
    pools = matched_pools(A, eligible, log_counts, t90, rank_mask, log_hard=log_hard)
    if extras is not None:
        extras.setdefault("hc", {})[name] = (h, c)
        if log_hard is not None:
            extras.setdefault("balance", []).extend(
                matching_balance(name, pools, A, grbs, log_counts, t90, log_hard))
    rows = []
    for kind in pools:
        if kind == "brightness_t90_hardness" and not hardness_null:
            continue  # D21
        rng = np.random.default_rng(NULL_SEED)
        null = np.empty(N_NULL)
        for b in range(N_NULL):
            P = []
            for pool in pools[kind]:  # without replacement across anchors, as in D13
                pool = pool[~np.isin(pool, P)]
                P.append(int(rng.choice(pool)))
            hn, cn = loo(S, P, C, rank_mask)
            null[b] = pair_stat(hn, cn)
        if nulls_out is not None:
            nulls_out[(name, kind)] = null.copy()
        rows.append({"representation": name, "test": f"null_{kind}",
                     "frac_pairs_consensus_ranks_higher": t_obs,
                     "null_mean": null.mean(), "null_p95": np.percentile(null, 95),
                     "p_value": (1 + np.sum(null >= t_obs)) / (N_NULL + 1),
                     "min_pool_size": int(min(len(p) for p in pools[kind]))})
    return rows


def representation_verdict(nulls_table):
    """D16(d) reading rule, applied mechanically to the D16 table."""
    prim = nulls_table[nulls_table.test == "null_brightness_t90"].set_index("representation")
    out = []
    for rep, r in prim.iterrows():
        out.append({"representation": rep, "statistic": r.frac_pairs_consensus_ranks_higher,
                    "p_value_brightness_t90": r.p_value,
                    "beyond_brightness_and_duration": bool(r.p_value < ALPHA)})
    v = pd.DataFrame(out)
    enc = v[v.representation.str.startswith("encoder_seed")]
    base = prim.loc[[b for b in T90_BASELINES if b in prim.index],
                    "frac_pairs_consensus_ranks_higher"]
    if len(enc) and len(base) == len(T90_BASELINES):
        beats = bool(enc.beyond_brightness_and_duration.all()
                     and (enc.statistic.to_numpy()[:, None] > base.to_numpy()[None, :]).all())
        v = pd.concat([v, pd.DataFrame([{
            "representation": "encoder_all_seeds", "statistic": np.nan,
            "p_value_brightness_t90": np.nan,
            "beyond_brightness_and_duration": bool(enc.beyond_brightness_and_duration.all()),
            "encoder_better_than_t90_baselines": beats,
            "n_seeds": len(enc)}])], ignore_index=True)
    return v


def fig_representation_nulls(nulls_table, nulls):
    """Figure of the D16 primary test: per representation, the brightness-and-T90-matched null
    of the D12(a) statistic (median, 5-95 % and 0.5-99.5 % ranges) and the observed value.
    The brightness-decile null (secondary) is drawn beside it in gray. Returns fig, plotted data."""
    apply_style()
    reps = list(dict.fromkeys(nulls_table.representation))
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 2.9))
    data = {"rep_index": [], "null_kind": [], "q005": [], "q05": [], "q50": [], "q95": [],
            "q995": [], "observed": [], "p_value": []}
    for k, rep in enumerate(reps):
        for kind, dx, col in (("brightness_t90", -0.16, "k"), ("brightness_decile", 0.0, "0.55"),
                              ("brightness_t90_hardness", 0.16, OKABE_ITO["blue"])):
            if (rep, kind) not in nulls:
                continue
            q = np.percentile(nulls[(rep, kind)], [0.5, 5, 50, 95, 99.5])
            ax.plot([k + dx] * 2, q[[0, 4]], color=col, lw=0.6, solid_capstyle="butt")
            ax.plot([k + dx] * 2, q[[1, 3]], color=col, lw=2.4, solid_capstyle="butt")
            ax.plot(k + dx, q[2], marker="_", ms=7, mew=1.0, color="white" if col == "k" else "k")
            r = nulls_table[(nulls_table.representation == rep) & (nulls_table.test == f"null_{kind}")].iloc[0]
            for key, v in zip(("q005", "q05", "q50", "q95", "q995"), q):
                data[key].append(v)
            data["rep_index"].append(k)
            data["null_kind"].append(["brightness_t90", "brightness_decile",
                                      "brightness_t90_hardness"].index(kind))
            data["observed"].append(r.frac_pairs_consensus_ranks_higher); data["p_value"].append(r.p_value)
        r = nulls_table[(nulls_table.representation == rep) & (nulls_table.test == "null_brightness_t90")].iloc[0]
        c, mk, _ = ROLE_STYLE["merger_long"]
        ax.plot(k, r.frac_pairs_consensus_ranks_higher, marker=mk, ms=8, mfc=c, mec="k", mew=0.5,
                ls="none", zorder=5)
        ax.annotate(f"$p$ = {r.p_value:.3f}", (k, 1.0), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(len(reps)))
    ax.set_xticklabels([rep_label(r) for r in reps], fontsize=7)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-0.6, len(reps) - 0.4)
    ax.set_ylim(0, 1.12)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.axhline(0.5, color="0.6", lw=0.5, ls=(0, (2, 2)))
    ax.set_ylabel("Merger-supernova pairs with\nthe merger ranked higher")
    handles = [plt.Line2D([], [], marker=ROLE_STYLE["merger_long"][1], ms=8, ls="none",
                          mfc=ROLE_STYLE["merger_long"][0], mec="k", mew=0.5, label="Observed"),
               plt.Line2D([], [], color="k", lw=2.4, label="Null, brightness and $T_{90}$ matched (primary)"),
               plt.Line2D([], [], color="0.55", lw=2.4, label="Null, brightness decile")]
    if any(kind == "brightness_t90_hardness" for _, kind in nulls):  # D21: not run for representations
        handles.append(plt.Line2D([], [], color=OKABE_ITO["blue"], lw=2.4,
                                  label="Null, brightness, $T_{90}$, hardness (D17)"))
    fig.legend(handles=handles, loc="outside upper center", fontsize=7, ncol=len(handles))
    return fig, {k: np.asarray(v, float) for k, v in data.items()}


def anchor_brightness(grbs, rank_mask, log_counts, t90):
    """D16(c): percentile of each anchor's log10 norm_counts within the ranking set."""
    an = pd.read_csv(ANCHORS_CSV, dtype=str)
    ref = log_counts[rank_mask]
    idx = {g: i for i, g in enumerate(grbs)}
    rows = []
    for r in an.itertuples():
        if r.grb not in idx:
            continue
        i = idx[r.grb]
        rows.append({"grb": r.grb, "role": r.role, "in_ranking_set": bool(rank_mask[i]),
                     "norm_counts": 10 ** log_counts[i], "t90_s": t90[i],
                     "brightness_pct_ranking_set": 100.0 * np.mean(ref < log_counts[i])})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    meta, lcs = load_sample()
    grbs = meta.grb.to_numpy()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    rank_mask = t90 > 2.0
    labels = jespersen_labels(meta.grb, meta.grb_batcat)
    for g in MERGER_LONG + SUPERNOVA + CONSENSUS + DISPUTED:
        assert g in set(grbs), f"anchor {g} missing from sample"

    reps = {}
    for s in args.seeds:
        z = np.load(ENC / f"embeddings_seed{s}.npz", allow_pickle=True)
        assert list(z["grb"]) == list(grbs), "embedding order differs from sample order"
        reps[f"encoder_seed{s}"] = (z["h"].astype(np.float64), cosine_scores)
    F, _ = fourier_features(lcs)
    F = F.astype(np.float64)
    reps["fourier"] = (F, cosine_scores)
    reps["fourier_euclid"] = (F, euclid_scores)  # D17(e), secondary
    reps["fourier_pca50"] = (PCA(n_components=50, random_state=0).fit_transform(F), cosine_scores)
    c = meta[["counts_15_25", "counts_25_50", "counts_50_100", "counts_100_350"]].astype(float)
    hard = (c.counts_50_100 + c.counts_100_350) / (c.counts_15_25 + c.counts_25_50)
    X = np.column_stack([np.log10(t90), np.log10(hard.clip(lower=1e-3))])
    reps["t90_hardness"] = ((X - X.mean(0)) / X.std(0), euclid_scores)
    log_counts = np.log10(pd.to_numeric(meta.norm_counts).to_numpy())  # D16; > 0 after D7
    X3 = np.column_stack([X, log_counts])
    reps["t90_hardness_counts"] = ((X3 - X3.mean(0)) / X3.std(0), euclid_scores)  # D16(b)
    n_hard_clipped = int((hard <= 1e-3).sum())

    rows, diags = [], []
    for name, (H, fn) in reps.items():
        rows += evaluate(name, H, grbs, rank_mask, fn)
        diags.append(diagnostics(name, H, grbs, rank_mask, meta, fn, labels))
    per = pd.DataFrame(rows)
    summ = summarize(rows).merge(pd.DataFrame(diags), on="representation")
    per.to_csv(TABLES / "loo_three_mergers.csv", index=False, float_format="%.2f")
    pd.set_option("display.width", 200)
    print(per.round(1).to_string(index=False))
    print()
    print(summ.round(3).to_string(index=False))
    print(f"\nranking set: {rank_mask.sum()} bursts; hardness ratios clipped at 1e-3: {n_hard_clipped}")

    # D12, reported separately; D11 above is unchanged.
    rows_loo = []
    for name, (H, fn) in reps.items():
        rows_loo += evaluate_consensus_loo(name, H, grbs, rank_mask, fn)
    per_loo = pd.DataFrame(rows_loo)
    summ_loo = summarize_consensus_loo(rows_loo)
    per_loo.to_csv(TABLES / "loo_consensus.csv", index=False, float_format="%.2f")
    summ_loo.to_csv(TABLES / "loo_consensus_summary.csv", index=False, float_format="%.6f")
    print("\nD12 (consensus of Yang et al. 2026 and Levan et al. 2026)")
    print(per_loo.round(1).to_string(index=False))
    print()
    print(summ_loo.round(3).to_string(index=False))

    # D13: duration-matched test, nearest-anchor score, random-anchor null, candidate flags.
    an = pd.read_csv(ANCHORS_CSV, dtype=str)
    anchor_idx = np.flatnonzero(np.isin(grbs, an.grb.to_numpy()))
    rows_t90m, flags, rows_nulls, null_draws_by_rep, extra_nulls = [], [], [], {}, {}
    log_hard = X[:, 1]  # log10 hardness, as in t90_hardness (D17(d))
    for name, (H, fn) in reps.items():
        S = sim_matrix(H, "cosine" if fn is cosine_scores else "euclid")
        rows_t90m += t90_matched_test(name, S, grbs, rank_mask, t90, anchor_idx)
        flags.append(candidate_flags(name, S, grbs, rank_mask, t90, labels))
        rows_nulls += representation_nulls(name, S, grbs, rank_mask, t90, log_counts, anchor_idx, null_draws_by_rep,
                      log_hard=log_hard, extras=extra_nulls)
        del S
    t90m_table = pd.DataFrame(rows_t90m).merge(pd.DataFrame(flags), on="representation", how="left")
    t90m_table.to_csv(TABLES / "loo_t90_matched.csv", index=False, float_format="%.6f")
    print("\nD13 (duration-matched, nearest-anchor score, random-anchor null, candidate flags)")
    print(t90m_table.round(3).to_string(index=False))

    # D16: brightness-matched nulls, reading rule, anchor brightness.
    nulls_table = pd.DataFrame(rows_nulls)
    nulls_table.to_csv(TABLES / "representation_nulls.csv", index=False, float_format="%.6f")
    verdict_table = representation_verdict(nulls_table)
    verdict_table.to_csv(TABLES / "representation_verdicts.csv", index=False, float_format="%.6f")
    ab = anchor_brightness(grbs, rank_mask, log_counts, t90)
    ab.to_csv(TABLES / "anchor_brightness.csv", index=False, float_format="%.4g")
    print("\nD16 (brightness-matched nulls; primary test: null_brightness_t90, one-sided "
          f"p < {ALPHA})")
    print(nulls_table.round(3).to_string(index=False))
    print(verdict_table.to_string(index=False))
    # D17(b) bootstrap of encoder minus T90 baselines; D17(c) matching balance.
    enc_reps = [r for r in reps if r.startswith("encoder_seed")]
    boot = pd.DataFrame(anchor_bootstrap(extra_nulls["hc"], enc_reps, T90_BASELINES))
    boot.to_csv(TABLES / "encoder_vs_baselines.csv", index=False, float_format="%.6f")
    bal = pd.DataFrame(extra_nulls["balance"])
    bal[bal.representation == bal.representation.iloc[0]].drop(columns="representation").to_csv(
        TABLES / "null_matching_balance.csv", index=False, float_format="%.6f")
    print("\nD17(b) encoder minus T90 baselines, 95 % bootstrap intervals over anchors")
    print(boot.round(3).to_string(index=False))
    nulls_fig, nulls_fig_data = fig_representation_nulls(nulls_table, null_draws_by_rep)
    save_figure(
        nulls_fig, "representation_null_test",
        "Representation test (decision D16; secondary since D18). For each representation, the Mann-Whitney AUC (decision D12(a)): "
        "the fraction of (held-out consensus merger anchor, supernova anchor) pairs in which the "
        "merger anchor ranks higher, over the leave-one-out queries of the five consensus merger "
        f"anchors and the {len(SUPERNOVA)} supernova anchors (stars). Black bars: null "
        f"distribution from {N_NULL} draws in which each merger anchor is replaced by one of the "
        f"{K_NULL} eligible bursts nearest to it in standardized log10 total counts and log10 T90 "
        "(main null of D16); thick bar 5-95 %, thin bar 0.5-99.5 %, tick median. Gray bars: the "
        "same for replacements from the anchor's brightness decile (secondary). The hardness-matched "
        "null of D17(d) is not shown: it failed the D19 leak check for representations (decision "
        "D21). p: one-sided "
        f"p-value against the main null of D16, (1 + number of null draws >= observed) / ({N_NULL} + 1). "
        "Dashed line: 0.5. Encoder seeds are independent trainings.",
        inputs=[ENC / f"embeddings_seed{s}.npz" for s in args.seeds] + [
            ROOT / "data" / "processed" / "bat_t100.npz",
            ROOT / "data" / "processed" / "bat_t100_meta.csv", ANCHORS_CSV],
        script=__file__,
        parameters={"representations": list(dict.fromkeys(nulls_table.representation)),
                    "n_null": N_NULL, "null_seed": NULL_SEED, "k_match": K_MATCH, "k_null": K_NULL, "alpha": ALPHA},
        data=nulls_fig_data,
        notes=["rep_index follows parameters.representations; null_kind 0 = brightness_t90 "
               "(primary), 1 = brightness_decile, 2 = brightness_t90_hardness (D17(d))."])

    # D14: precursor enrichment (flags from src/precursor.py, parameters fixed by D14).
    if PRECURSOR_CSV.exists():
        pf = pd.read_csv(PRECURSOR_CSV, dtype={"grb": str}).set_index("grb")
        assert set(pf.index) == set(grbs), "precursor flags do not cover the sample"
        prec = pf.loc[grbs, "precursor"].astype(bool).to_numpy()
        prec_table = pd.DataFrame([precursor_enrichment(name, H, fn, grbs, rank_mask, log_counts, prec)
                            for name, (H, fn) in reps.items()])
        prec_table.to_csv(TABLES / "top50_precursor_enrichment.csv", index=False, float_format="%.6f")
        an = pd.read_csv(ANCHORS_CSV, dtype=str)
        af = an[an.grb.isin(grbs)][["grb", "role"]].assign(
            precursor=lambda d: d.grb.map(pf.precursor.astype(bool)))
        af.to_csv(TABLES / "precursor_anchor_flags.csv", index=False)
        print("\nD14 (precursor enrichment in the D11 top 50)")
        print(prec_table.round(4).to_string(index=False))
    else:
        print(f"\nD14 skipped: {PRECURSOR_CSV.relative_to(ROOT)} not found (run src/precursor.py)")

    # Figure: per representation, held-out merger percentiles vs collapsar percentiles.
    apply_style()
    fig, ax = plt.subplots(figsize=(DOUBLE_COLUMN_IN, 2.8))
    names = list(reps)
    markers = {"060614": "o", "211211A": "s", "211227A": "D"}
    for k, rep in enumerate(names):
        g = per[per.representation == rep]
        coll = g[[f"pct_{c}" for c in COLLAPSAR]].to_numpy().ravel()
        spread = np.linspace(0.06, 0.30, coll.size)  # display only: no two markers at one x
        ax.scatter(k + spread, coll, s=10, marker="x", c="0.45", lw=0.7,
                   label=f"{ROLE_STYLE['collapsar_sn'][2]} (5)" if k == 0 else None)
        for r in g.itertuples():
            ax.scatter(k - 0.15, r.held_out_pct, s=22, marker=markers[r.held_out],
                       facecolor="none", edgecolor=OKABE_ITO["vermillion"], lw=1.0,
                       label=f"Held-out GRB {r.held_out}" if k == 0 else None)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([rep_label(n) for n in names], fontsize=7)
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.yaxis.set_minor_locator(plt.MultipleLocator(10))
    ax.set_ylim(102, -2)
    ax.set_ylabel("Rank percentile (0 = most similar)")
    fig.legend(loc="outside upper center", ncol=4, fontsize=7)

    caption = (
        "Leave-one-anchor-out test (decision D11). For each representation, each long merger "
        "anchor with BAT data (060614, 211211A, 211227A) is held out in turn and the other two form the query; bursts in "
        f"the ranking set ({rank_mask.sum()} bursts with BAT GRB Catalog T90 > 2 s, query "
        "anchors removed) are ranked by mean cosine similarity to the query (negative "
        "Euclidean distance for the T90 and hardness baselines). Open vermillion markers (shape by "
        "burst): percentile rank of the "
        "held-out merger anchor (0 = most similar). Gray crosses: percentile ranks of the five "
        "supernova anchors under the same three queries, spread horizontally for display only. Encoder seeds are independent "
        "trainings. Fourier: Jespersen et al. (2020) features."
    )
    data = {"rep_index": [], "held_out_index": [], "held_out_pct": []}
    for k, rep in enumerate(names):
        for j, r in enumerate(per[per.representation == rep].itertuples()):
            data["rep_index"].append(k); data["held_out_index"].append(j)
            data["held_out_pct"].append(r.held_out_pct)
    inputs = [ENC / f"embeddings_seed{s}.npz" for s in args.seeds] + [
        ROOT / "data" / "processed" / "bat_t100.npz", ROOT / "data" / "processed" / "bat_t100_meta.csv"]
    save_figure(fig, "merger_rank_by_representation", caption, inputs=inputs, script=__file__,
                parameters={"representations": names, "merger_long": MERGER_LONG,
                            "collapsar_sn": COLLAPSAR, "n_ranking_set": int(rank_mask.sum()),
                            "summary": summ.round(4).to_dict(orient="records")},
                data={k: np.array(v, float) for k, v in data.items()},
                notes=["rep_index follows parameters.representations; held_out_index follows "
                       "060614, 211211A, 211227A.",
                       "Small-number test: three merger_long anchors, one tentative (211227A)."])


if __name__ == "__main__":
    main()
