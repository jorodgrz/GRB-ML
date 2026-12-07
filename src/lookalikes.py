"""Light-curve look-alikes of the consensus merger bursts (descriptive, not merger candidates).

Chosen by the user on 2026-12-07, after the D16 results (no representation passed the
brightness-and-T90 null), so this list is post hoc and carries no test. Definition: BAT bursts
in the D13 top 50 (mean cosine similarity to the five consensus merger anchors, ranking set,
query bursts excluded; `candidate_flags` in src/rank_evaluate.py) of all three encoder seeds
and of the Fourier features. For each: the four ranks, T90, brightness percentile in the
ranking set (log10 norm_counts), the D18 features F1 and F2, the D14 precursor flag, the
Jespersen et al. 2020 label, and the D13 flags (anchor role, extended emission in
Garcia-Cifuentes et al. 2023, kilonova claim). For scale, the overlap of each top 50 with the
T90+hardness top 50 is printed: a large overlap means the list follows duration and hardness.

Usage: .venv/bin/python src/lookalikes.py
Output: results/tables/lookalikes.csv and results/tables/lookalikes.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
PROC = ROOT / "data" / "processed"
LISTS = ["encoder_seed0", "encoder_seed1", "encoder_seed2", "fourier"]


def main():
    tops = {n: pd.read_csv(TABLES / f"top50_{n}.csv", dtype={"grb": str}) for n in LISTS}
    base = pd.read_csv(TABLES / "top50_t90_hardness.csv", dtype={"grb": str})
    for n, t in tops.items():
        assert len(t) == 50 and t.grb.is_unique, n
    common = set.intersection(*(set(t.grb) for t in tops.values()))
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str})
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce")
    rank_mask = (t90 > 2.0) & ~meta[[c for c in meta.columns if c.startswith("flag_")]].any(axis=1)
    lc = np.log10(pd.to_numeric(meta.norm_counts, errors="coerce"))
    pct = lc[rank_mask].rank(pct=True) * 100
    bright = dict(zip(meta.grb[rank_mask], pct))
    feat = pd.read_csv(PROC / "features.csv", dtype={"grb": str}).set_index("grb")
    prec = pd.read_csv(PROC / "precursor_flags.csv", dtype={"grb": str}).set_index("grb").precursor
    first = tops[LISTS[0]].set_index("grb")
    rows = []
    for g in sorted(common, key=lambda g: np.mean([tops[n].set_index("grb").loc[g, "rank"] for n in LISTS])):
        r = {"grb": g}
        for n in LISTS:
            r[f"rank_{n}"] = int(tops[n].set_index("grb").loc[g, "rank"])
        r.update({"t90_s": float(first.loc[g, "t90_s"]), "brightness_pct": round(float(bright[g]), 1),
                  "F1": round(float(feat.loc[g, "F1"]), 3), "F2": round(float(feat.loc[g, "F2"]), 3),
                  "no_tail": int(feat.loc[g, "no_tail"]), "precursor_flag": bool(prec.loc[g]),
                  "j20_label": first.loc[g, "j20_label"] if isinstance(first.loc[g, "j20_label"], str) else "",
                  "anchor_role": first.loc[g, "anchor_role"] if isinstance(first.loc[g, "anchor_role"], str) else "",
                  "gc2023_ee": first.loc[g, "gc2023_ee"] if isinstance(first.loc[g, "gc2023_ee"], str) else "",
                  "kilonova_claim": bool(first.loc[g, "kilonova_claim"])})
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "lookalikes.csv", index=False)
    ranked_f2 = feat.loc[[g for g in meta.grb[rank_mask] if g in feat.index], "F2"]
    out = {"definition": "in the D13 top 50 of " + ", ".join(LISTS) + " (post hoc, user decision 2026-12-07)",
           "n_lookalikes": len(df),
           "overlap_with_t90_hardness_top50": {n: len(set(t.grb) & set(base.grb)) for n, t in tops.items()},
           "pairwise_overlap": {f"{a}|{b}": len(set(tops[a].grb) & set(tops[b].grb))
                                for i, a in enumerate(LISTS) for b in LISTS[i + 1:]},
           "n_previously_known": int(((df.anchor_role != "") | (df.gc2023_ee != "") | df.kilonova_claim).sum()),
           "n_precursor_flag": int(df.precursor_flag.sum()),
           "median_brightness_pct": float(df.brightness_pct.median()) if len(df) else None,
           "median_t90_s": float(df.t90_s.median()) if len(df) else None,
           "median_F2": float(df.F2.median()) if len(df) else None,
           "median_F2_ranking_set": float(ranked_f2.median())}
    (TABLES / "lookalikes.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
