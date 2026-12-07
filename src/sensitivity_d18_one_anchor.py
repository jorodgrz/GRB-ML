"""Power of the D18 primary test when one of the five merger anchors carries no signal.

Motivation: Dinatolo et al. 2026 (arXiv:2607.03541, Table 2) find the extended emission of the
anchor GRB 211227A harder than its initial pulse (HR 1.47 vs 1.23), the opposite of the other
anchors they measured. This script asks how much power the primary test loses if one anchor
does not follow the others. It uses no real feature value.

Same set-up as `evaluate_d18.py --sensitivity` (synthetic N(0, 1) feature for every burst, real
catalog T90, counts, ranking set and anchors, brightness-and-T90-matched null with the D19
pools, 500 null draws per replicate, 200 replicates per delta), except that in each replicate
one consensus anchor, chosen at random, gets
  scenario "no_signal":  no shift (0),
  scenario "reversed":   a shift of -delta,
while the other four get +delta, as do the 50 random ranking-set bursts.

Usage: .venv/bin/python src/sensitivity_d18_one_anchor.py
Output: results/sensitivity_d18_one_anchor.json and _data.csv.
"""
import json
import time

import numpy as np
import pandas as pd

import rank_evaluate as re_
from evaluate_d18 import (RESULTS, SENS_DELTAS, SENS_N_CLASS, SENS_REP, SENS_SEED,
                          sample_context, test_feature)

SCENARIOS = {"all_five": 1.0, "no_signal": 0.0, "reversed": -1.0}  # factor for the odd anchor


def main():
    ctx = sample_context()
    A = np.asarray(ctx["A"])
    pools = re_.matched_pools(list(A), ctx["eligible"], ctx["log_counts"], ctx["t90"],
                              ctx["rank_mask"], k=re_.K_NULL)["brightness_t90"]
    n = len(ctx["grbs"]); rows = []; t0 = time.time()
    for scen, factor in SCENARIOS.items():
        rng = np.random.default_rng(SENS_SEED)
        for delta in SENS_DELTAS:
            for rep in range(SENS_REP):
                f = rng.normal(size=n)
                f[rng.choice(ctx["eligible"], SENS_N_CLASS, replace=False)] += delta
                odd = int(rng.integers(len(A)))
                f[A] += delta
                f[A[odd]] += (factor - 1.0) * delta
                obs, _, p = test_feature(f, ctx, list(A), "brightness_t90", "greater",
                                         pools=pools, n_null=500, seed=rep)
                rows.append({"scenario": scen, "delta": delta, "replicate": rep,
                             "odd_anchor": ctx["grbs"][A[odd]], "auc": obs, "p_value": p})
            d = pd.DataFrame(rows); d = d[(d.scenario == scen) & (d.delta == delta)]
            print(f"{scen:9s} delta {delta:.2f}: mean AUC {d.auc.mean():.3f}, "
                  f"power {(d.p_value < re_.ALPHA).mean():.3f} ({time.time() - t0:.0f} s)", flush=True)
    reps = pd.DataFrame(rows)
    g = reps.groupby(["scenario", "delta"], sort=False)
    summ = g.agg(mean_auc=("auc", "mean"), max_auc=("auc", "max"),
                 power=("p_value", lambda p: float((p < re_.ALPHA).mean()))).reset_index()
    summ["power_se"] = np.sqrt(summ.power * (1 - summ.power) / SENS_REP)
    summ.to_csv(RESULTS / "sensitivity_d18_one_anchor_data.csv", index=False, float_format="%.4f")
    out = {"script": "src/sensitivity_d18_one_anchor.py", "n_rep": SENS_REP, "n_null": 500,
           "k_null": re_.K_NULL, "alpha": re_.ALPHA, "seed": SENS_SEED, "n_class": SENS_N_CLASS,
           "scenarios": {s: f"odd anchor shift = {f:g} x delta" for s, f in SCENARIOS.items()},
           "max_power": {s: float(summ[summ.scenario == s].power.max()) for s in SCENARIOS},
           "delta_at_power_0p8": {s: (float(summ[(summ.scenario == s) & (summ.power >= 0.8)].delta.min())
                                      if (summ[(summ.scenario == s)].power >= 0.8).any() else None)
                                  for s in SCENARIOS},
           "note": "Synthetic feature only; no real feature value is used. 'all_five' repeats the "
                   "D18 sensitivity set-up with this script's random stream."}
    (RESULTS / "sensitivity_d18_one_anchor.json").write_text(json.dumps(out, indent=2))
    print(summ.round(3).to_string(index=False))
    print(json.dumps({k: out[k] for k in ("max_power", "delta_at_power_0p8")}, indent=2))


if __name__ == "__main__":
    main()
