"""Primary test D18 (physical features), with the D19 matched nulls and D20 anchor variants.

Statistic (D18): AUC = fraction of (consensus merger anchor, supernova anchor) pairs in which
the merger anchor has the larger feature value (Mann-Whitney AUC, ties counted as losses);
for F3 the smaller value (shorter lag) counts as the merger direction. Five consensus anchors
(re_.CONSENSUS) against the 17 supernova anchors (re_.SUPERNOVA).

Nulls (D19): each merger anchor is replaced by one of its K_NULL = 20 nearest eligible
(ranking set, not an anchor) bursts in standardized (log10 norm_counts, log10 T90): primary
null; and in (log10 norm_counts, log10 T90, log10 hardness): secondary. Draws without
replacement across anchors, N_NULL = 1000, seed NULL_SEED, as in D16.
  F1 (primary): one-sided, larger = merger; p = (1 + #null >= obs) / (N_NULL + 1); alpha 0.05.
  F2: two-sided (no direction fixed in advance); F3: one-sided, shorter lag = merger.
  F2 and F3 are secondary; their p-values get a Holm correction over the two.
  D22: F1_150 (hardness 50-100 over 15-50 keV), one-sided, larger = merger, secondary; the Holm
  correction then runs over the three secondaries F1_150, F2, F3 (primary null).
D20: the F1 AUC and primary-null p also with the six disputed bursts added as positives
(sensitivity analysis only).

Usage:
  .venv/bin/python src/evaluate_features.py --sensitivity   synthetic power curve, no real features
  .venv/bin/python src/evaluate_features.py --disputed           D23(a): F2 on the six disputed bursts
  .venv/bin/python src/evaluate_features.py --run           the D18 evaluation (only after D18-D20
                                                       are committed, so the commit time
                                                       records that the test was fixed
                                                       in advance)
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

import rank_evaluate as re_
from baseline_jespersen import load_sample

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
FEATURES = ROOT / "data" / "processed" / "features.csv"
DIRECTION = {"F1": "greater", "F1_150": "greater", "F2": "two-sided", "F3_lag_s": "less"}  # F1_150: D22
SENS_DELTAS = np.round(np.arange(0.0, 3.01, 0.25), 2)   # D18 sensitivity, in units of the noise sd
SENS_REP = 200
SENS_N_CLASS = 50
SENS_SEED = 2026


def auc(pos, neg, direction="greater"):
    """Fraction of pairs in which pos beats neg (ties lose); NaNs dropped."""
    pos = np.asarray(pos, float); neg = np.asarray(neg, float)
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if not len(pos) or not len(neg):
        return np.nan
    if direction == "less":
        return float((pos[:, None] < neg).mean())
    return float((pos[:, None] > neg).mean())


def sample_context():
    meta, _ = load_sample()
    grbs = meta.grb.to_numpy()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    rank_mask = t90 > 2.0
    log_counts = np.log10(pd.to_numeric(meta.norm_counts).to_numpy())
    c = meta[["counts_15_25", "counts_25_50", "counts_50_100", "counts_100_350"]].astype(float)
    hard = (c.counts_50_100 + c.counts_100_350) / (c.counts_15_25 + c.counts_25_50)
    log_hard = np.log10(hard.clip(lower=1e-3)).to_numpy()
    an = pd.read_csv(re_.ANCHORS_CSV, dtype=str)
    anchor_idx = np.flatnonzero(np.isin(grbs, an.grb.to_numpy()))
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in re_.CONSENSUS]
    C = [idx[g] for g in re_.SUPERNOVA]
    D = [idx[g] for g in re_.DISPUTED if g in idx and rank_mask[idx[g]]]
    eligible = np.flatnonzero(rank_mask & ~np.isin(np.arange(len(grbs)), anchor_idx))
    return dict(meta=meta, grbs=grbs, t90=t90, rank_mask=rank_mask, log_counts=log_counts,
                log_hard=log_hard, A=A, C=C, D=D, eligible=eligible)


def null_draws(f, pools, C, direction, n_null=None, seed=None, valid=None):
    """AUC under the matched null: each positive replaced by a draw from its pool (without
    replacement across positives); pools restricted to finite f (or `valid`)."""
    n_null = re_.N_NULL if n_null is None else n_null
    rng = np.random.default_rng(re_.NULL_SEED if seed is None else seed)
    ok = np.isfinite(f) if valid is None else valid
    pools = [p[ok[p]] for p in pools]
    out = np.empty(n_null)
    for b in range(n_null):
        P = []
        for pool in pools:
            pool = pool[~np.isin(pool, P)]
            P.append(int(rng.choice(pool)))
        out[b] = auc(f[P], f[C], "less" if direction == "less" else "greater")
    return out


def p_value(obs, null, direction):
    n = len(null)
    hi = (1 + np.sum(null >= obs)) / (n + 1)
    if direction != "two-sided":
        return float(hi)
    lo = (1 + np.sum(null <= obs)) / (n + 1)
    return float(min(1.0, 2 * min(hi, lo)))


def holm(ps):
    ps = np.asarray(ps, float); order = np.argsort(ps); m = len(ps)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1.0, run)
    return adj


def test_feature(f, ctx, positives, kind, direction, pools=None, n_null=None, seed=None):
    """Observed AUC, null and p for one feature, positives, and null kind."""
    if pools is None:
        pools = re_.matched_pools(positives, ctx["eligible"], ctx["log_counts"], ctx["t90"],
                                  ctx["rank_mask"], k=re_.K_NULL, log_hard=ctx["log_hard"])[kind]
    obs = auc(f[positives], f[ctx["C"]], "less" if direction == "less" else "greater")
    null = null_draws(f, pools, ctx["C"], direction, n_null, seed)
    return obs, null, p_value(obs, null, direction)


def sensitivity(ctx):
    """Power of the D18 primary test against the AUC for a synthetic feature: N(0, 1) for every
    burst, plus delta for the five consensus anchors and SENS_N_CLASS random eligible bursts
    (independent of brightness and T90). Real anchors, ranking set and matching variables."""
    import plotstyle as ps
    pools = re_.matched_pools(ctx["A"], ctx["eligible"], ctx["log_counts"], ctx["t90"],
                              ctx["rank_mask"], k=re_.K_NULL)["brightness_t90"]
    rng = np.random.default_rng(SENS_SEED)
    n = len(ctx["grbs"]); rows = []; t0 = time.time()
    for delta in SENS_DELTAS:
        for rep in range(SENS_REP):
            f = rng.normal(size=n)
            f[np.concatenate([ctx["A"], rng.choice(ctx["eligible"], SENS_N_CLASS, replace=False)])] += delta
            obs, null, p = test_feature(f, ctx, ctx["A"], "brightness_t90", "greater", pools=pools,
                                        n_null=500, seed=rep)
            rows.append({"delta": delta, "replicate": rep, "auc": obs, "p_value": p})
        d = pd.DataFrame(rows); d = d[d.delta == delta]
        print(f"delta {delta:.2f}: mean AUC {d.auc.mean():.3f}, power {(d.p_value < re_.ALPHA).mean():.3f}"
              f" ({time.time() - t0:.0f} s)", flush=True)
    reps = pd.DataFrame(rows)
    reps.to_csv(TABLES / "power_main_test_replicates.csv", index=False, float_format="%.5f")
    g = reps.groupby("delta")
    summ = pd.DataFrame({"delta": SENS_DELTAS, "mean_auc": g.auc.mean().to_numpy(),
                         "auc_p16": g.auc.quantile(0.16).to_numpy(),
                         "auc_p84": g.auc.quantile(0.84).to_numpy(),
                         "power": g.p_value.apply(lambda p: (p < re_.ALPHA).mean()).to_numpy()})
    summ["power_se"] = np.sqrt(summ.power * (1 - summ.power) / SENS_REP)
    ok = summ[summ.power >= 0.8]
    auc80 = float(ok.mean_auc.iloc[0]) if len(ok) else np.nan
    print(summ.round(3).to_string(index=False))
    print(f"smallest mean AUC with power >= 0.8: {auc80:.3f}")

    ps.apply_style()
    fig, ax = ps.plt.subplots(figsize=(ps.SINGLE_COLUMN_IN, 2.6))
    ax.errorbar(summ.mean_auc, summ.power, yerr=summ.power_se,
                xerr=[summ.mean_auc - summ.auc_p16, summ.auc_p84 - summ.mean_auc],
                fmt="o", ms=4, mfc=ps.ROLE_STYLE["merger_long"][0], mec="k", mew=0.5,
                ecolor="0.4", elinewidth=0.6, capsize=0)
    ax.plot(summ.mean_auc, summ.power, color="0.4", lw=0.6, zorder=0)
    ax.axhline(0.8, color=ps.OKABE_ITO["blue"], lw=0.6, ls=(0, (3, 2)))
    ax.axhline(re_.ALPHA, color="0.6", lw=0.5, ls=(0, (1, 1)))
    ax.set_xlabel("AUC, mean over replicates")
    ax.set_ylabel(f"Power ($p$ < {re_.ALPHA:g})")
    ax.set_ylim(-0.03, 1.03)
    caption = (
        "Sensitivity of the primary test (decision D18). A synthetic feature, standard normal for "
        f"every burst, is shifted by delta for the five consensus merger anchors and {SENS_N_CLASS} "
        "randomly chosen ranking-set bursts (delta = "
        f"{SENS_DELTAS[0]:g} to {SENS_DELTAS[-1]:g} in steps of {SENS_DELTAS[1] - SENS_DELTAS[0]:g}). "
        f"Real catalog T90, total counts, ranking set ({int(ctx['rank_mask'].sum())} bursts) and "
        f"anchors; null matched in brightness and T90 ({re_.K_NULL} nearest, decision D19; 500 draws "
        f"per replicate). Points: mean AUC over {SENS_REP} replicates (horizontal bars: 16th-84th "
        f"percentiles) against the fraction with p < {re_.ALPHA:g} (vertical bars: binomial standard "
        "error). Dashed blue line: power 0.8; dotted gray line: 0.05. No real feature value is used."
    )
    ps.save_figure(fig, "power_main_test", caption,
                   inputs=[ROOT / "data" / "processed" / "bat_t100_meta.csv", re_.ANCHORS_CSV],
                   script=__file__,
                   parameters={"deltas": SENS_DELTAS.tolist(), "n_rep": SENS_REP,
                               "n_class": SENS_N_CLASS, "seed": SENS_SEED, "n_null": 500,
                               "k_null": re_.K_NULL, "alpha": re_.ALPHA,
                               "smallest_mean_auc_at_power_0p8": auc80},
                   data={c: summ[c].to_numpy(float) for c in summ.columns},
                   notes=["Synthetic signal independent of brightness and T90."])


def run(ctx):
    feat = pd.read_csv(FEATURES, dtype={"grb": str}).set_index("grb")
    assert list(feat.index) == list(ctx["grbs"]), "feature order differs from sample order"
    rows = []
    for name, direction in DIRECTION.items():
        f = feat[name].to_numpy(float)
        for kind in ("brightness_t90", "brightness_t90_hardness"):
            for label, pos in (("consensus", ctx["A"]), ("consensus_plus_disputed", ctx["A"] + ctx["D"])):
                if name != "F1" and label != "consensus":
                    continue  # D20 applies to the primary feature only
                obs, null, p = test_feature(f, ctx, pos, kind, direction)
                rows.append({"feature": name, "positives": label, "null": kind,
                             "direction": direction, "auc": obs, "null_mean": null.mean(),
                             "null_p95": np.percentile(null, 95), "p_value": p,
                             "n_positive_with_value": int(np.isfinite(f[pos]).sum()),
                             "n_supernova_with_value": int(np.isfinite(f[ctx["C"]]).sum())})
    t = pd.DataFrame(rows)
    sec = (t.feature != "F1") & (t.null == "brightness_t90")
    t["p_holm_secondary"] = np.nan
    t.loc[sec, "p_holm_secondary"] = holm(t.loc[sec, "p_value"])
    prim = t[(t.feature == "F1") & (t.positives == "consensus") & (t.null == "brightness_t90")].iloc[0]
    t["primary"] = ((t.feature == "F1") & (t.positives == "consensus") & (t.null == "brightness_t90"))
    t.to_csv(TABLES / "feature_tests.csv", index=False, float_format="%.6f")
    print(t.round(4).to_string(index=False))
    print(f"\nD18 primary: AUC {prim.auc:.3f}, p {prim.p_value:.4f} "
          f"({'detected' if prim.p_value < re_.ALPHA else 'not detected'} at alpha {re_.ALPHA}; "
          "5 merger anchors; see results/figures/power_main_test.json for the detectable AUC)")


def run_disputed_check(ctx):
    """D23(a), fixed 2026-12-07 after the D18 run and before any F2 value of a disputed burst was
    looked at: F2 (tail fraction) of the disputed bursts in the ranking set against the 17
    supernova anchors; AUC one-sided (larger in the disputed bursts, the direction seen for the
    consensus anchors); null: each disputed burst replaced by one of its K_NULL nearest eligible
    bursts in brightness and T90 (D19), N_NULL draws, seed NULL_SEED; confirmed if p < ALPHA."""
    import json
    feat = pd.read_csv(FEATURES, dtype={"grb": str}).set_index("grb")
    assert list(feat.index) == list(ctx["grbs"]), "feature order differs from sample order"
    f = feat["F2"].to_numpy(float)
    D = list(ctx["D"])
    obs, null, p = test_feature(f, ctx, D, "brightness_t90", "greater")
    out = {"decision": "D23(a)", "feature": "F2", "positives": [str(ctx["grbs"][i]) for i in D],
           "n_positive": len(D), "n_supernova": len(ctx["C"]), "null": "brightness_t90",
           "k_null": re_.K_NULL, "n_null": len(null), "direction": "greater", "alpha": re_.ALPHA,
           "auc": round(float(obs), 6), "null_mean": round(float(null.mean()), 6),
           "null_p95": round(float(np.percentile(null, 95)), 6), "p_value": float(p),
           "outcome": "confirmed" if p < re_.ALPHA else "not confirmed",
           # descriptive only (added after the run, test unchanged)
           "median_F2_disputed": round(float(np.median(f[D])), 6),
           "median_F2_supernova": round(float(np.median(f[list(ctx["C"])])), 6),
           "median_F2_consensus": round(float(np.median(f[list(ctx["A"])])), 6),
           "no_tail_disputed": int(feat["no_tail"].to_numpy()[D].sum())}
    (TABLES / "disputed_check.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sensitivity", action="store_true")
    g.add_argument("--run", action="store_true")
    g.add_argument("--disputed", action="store_true")
    args = ap.parse_args()
    ctx = sample_context()
    if args.sensitivity:
        sensitivity(ctx)
    elif args.disputed:
        run_disputed_check(ctx)
    else:
        run(ctx)


if __name__ == "__main__":
    main()
