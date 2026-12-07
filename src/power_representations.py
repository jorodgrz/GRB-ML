"""Sensitivity of the D16 primary test (decision D17(a)).

What separation could the primary test detect with five consensus merger anchors? Uses the
real sample metadata only (BAT catalog T90, `norm_counts`, the ranking set, the anchors from
anchors/anchors.csv); no representation, encoder or ranking result is read.

Synthetic representation: 16-d standard normal; the five consensus anchors plus N_CLASS
randomly chosen non-anchor ranking-set bursts (drawn independently of brightness and T90)
share a shift of delta in one dimension; score = mean cosine similarity, as for the encoder.
For each delta, N_REP replicates; each gets the D12(a) statistic (AUC) and the D16 primary
p-value (brightness-and-T90-matched null, N_NULL draws). Power = fraction with p < ALPHA.

Outputs: results/figures/power_representation_test.{pdf,png,json} + _data.csv (power vs mean AUC per delta),
results/tables/power_representation_test_replicates.csv (every replicate).
Usage: .venv/bin/python src/power_representations.py   (about 5-10 min)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

import rank_evaluate as re_
from baseline_jespersen import load_sample
from plotstyle import OKABE_ITO, ROLE_STYLE, SINGLE_COLUMN_IN, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
DELTAS = np.round(np.arange(0.0, 4.01, 0.5), 2)   # D17(a)
N_REP = 50
N_CLASS = 50
DIM = 16
SEED = 2026
POWER_TARGET = 0.8


def main():
    t0 = time.time()
    meta, _ = load_sample()
    grbs = meta.grb.to_numpy()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    rank_mask = t90 > 2.0
    log_counts = np.log10(pd.to_numeric(meta.norm_counts).to_numpy())
    an = pd.read_csv(re_.ANCHORS_CSV, dtype=str)
    anchor_idx = np.flatnonzero(np.isin(grbs, an.grb.to_numpy()))
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in re_.CONSENSUS]
    C = [idx[g] for g in re_.SUPERNOVA]
    eligible = np.flatnonzero(rank_mask & ~np.isin(np.arange(len(grbs)), anchor_idx))
    pools = re_.matched_pools(A, eligible, log_counts, t90, rank_mask)["brightness_t90"]

    rng = np.random.default_rng(SEED)
    rows = []
    for delta in DELTAS:
        for rep in range(N_REP):
            H = rng.normal(size=(len(grbs), DIM))
            cls = np.concatenate([A, rng.choice(eligible, N_CLASS, replace=False)])
            H[cls, 0] += delta
            S = re_.sim_matrix(H, "cosine")
            h, c = re_.loo(S, A, C, rank_mask)
            t_obs = re_.pair_stat(h, c)
            nrng = np.random.default_rng(re_.NULL_SEED)
            null = np.empty(re_.N_NULL)
            for b in range(re_.N_NULL):
                P = []
                for pool in pools:
                    pool = pool[~np.isin(pool, P)]
                    P.append(int(nrng.choice(pool)))
                hn, cn = re_.loo(S, P, C, rank_mask)
                null[b] = re_.pair_stat(hn, cn)
            p = (1 + np.sum(null >= t_obs)) / (re_.N_NULL + 1)
            rows.append({"delta": delta, "replicate": rep, "auc": t_obs, "p_value": p})
        d = pd.DataFrame(rows)
        d = d[d.delta == delta]
        print(f"delta {delta:.1f}: mean AUC {d.auc.mean():.3f}, power {(d.p_value < re_.ALPHA).mean():.2f}"
              f" ({time.time() - t0:.0f} s)", flush=True)

    reps = pd.DataFrame(rows)
    reps.to_csv(TABLES / "power_representation_test_replicates.csv", index=False, float_format="%.5f")
    g = reps.groupby("delta")
    summ = pd.DataFrame({"delta": DELTAS, "mean_auc": g.auc.mean().to_numpy(),
                         "auc_p16": g.auc.quantile(0.16).to_numpy(),
                         "auc_p84": g.auc.quantile(0.84).to_numpy(),
                         "power": g.p_value.apply(lambda p: (p < re_.ALPHA).mean()).to_numpy()})
    k = summ.power.to_numpy()
    # binomial standard error of the power estimate
    summ["power_se"] = np.sqrt(k * (1 - k) / N_REP)
    ok = summ[summ.power >= POWER_TARGET]
    auc80 = float(ok.mean_auc.iloc[0]) if len(ok) else np.nan
    print(summ.round(3).to_string(index=False))
    print(f"smallest mean AUC with power >= {POWER_TARGET}: {auc80:.3f}" if len(ok)
          else f"power never reached {POWER_TARGET}")

    apply_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.6))
    ax.errorbar(summ.mean_auc, summ.power, yerr=summ.power_se,
                xerr=[summ.mean_auc - summ.auc_p16, summ.auc_p84 - summ.mean_auc],
                fmt="o", ms=4, mfc=ROLE_STYLE["merger_long"][0], mec="k", mew=0.5,
                ecolor="0.4", elinewidth=0.6, capsize=0)
    ax.plot(summ.mean_auc, summ.power, color="0.4", lw=0.6, zorder=0)
    ax.axhline(POWER_TARGET, color=OKABE_ITO["blue"], lw=0.6, ls=(0, (3, 2)))
    ax.axhline(re_.ALPHA, color="0.6", lw=0.5, ls=(0, (1, 1)))
    ax.set_xlabel("AUC, mean over replicates")
    ax.set_ylabel(f"Power ($p$ < {re_.ALPHA:g})")
    ax.set_ylim(-0.03, 1.03)
    caption = (
        "Sensitivity of the representation test (decision D17(a); secondary since D18). Synthetic 16-dimensional "
        f"representations in which the five consensus merger anchors and {N_CLASS} randomly chosen "
        "ranking-set bursts share a shift delta in one dimension (delta = "
        f"{DELTAS[0]:g} to {DELTAS[-1]:g} in steps of {DELTAS[1] - DELTAS[0]:g}); real catalog T90, "
        f"total counts, ranking set ({int(rank_mask.sum())} bursts) and anchors; mean cosine similarity. "
        f"Points: mean AUC (Mann-Whitney, decision D12(a)) over {N_REP} replicates (horizontal bars: 16th-84th "
        "percentiles) against the fraction of replicates with p < "
        f"{re_.ALPHA:g} against the brightness-and-T90 null of D16 (vertical bars: binomial standard error). Dashed blue line: power "
        f"{POWER_TARGET:g}; dotted gray line: {re_.ALPHA:g}. No real representation is used."
    )
    save_figure(fig, "power_representation_test", caption,
                inputs=[ROOT / "data" / "processed" / "bat_t100_meta.csv", re_.ANCHORS_CSV],
                script=__file__,
                parameters={"deltas": DELTAS.tolist(), "n_rep": N_REP, "n_class": N_CLASS,
                            "dim": DIM, "seed": SEED, "n_null": re_.N_NULL, "k_null": re_.K_NULL,
                            "alpha": re_.ALPHA, "power_target": POWER_TARGET,
                            "smallest_mean_auc_at_power_target": auc80},
                data={c: summ[c].to_numpy(float) for c in summ.columns},
                notes=["Synthetic signal independent of brightness and T90; a signal correlated "
                       "with them is not covered (see the matching-imbalance limitation)."])


if __name__ == "__main__":
    main()
