"""Checkpoint figure: T90 distribution of the preprocessed BAT sample, with anchors marked.

Inputs: data/processed/bat_t100_meta.csv (from src/preprocess_bat.py), anchors/anchors.csv.
Usage: .venv/bin/python src/fig_sample_overview.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plotstyle import OKABE_ITO, SINGLE_COLUMN_IN, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "processed" / "bat_t100_meta.csv"
ANCHORS = ROOT / "anchors" / "anchors.csv"
ROLE_STYLE = {  # color plus line style, so roles do not rely on color alone
    "merger_long": (OKABE_ITO["vermillion"], "-"),
    "merger_short_kn": (OKABE_ITO["blue"], "--"),
    "collapsar_sn": (OKABE_ITO["bluish_green"], ":"),
}


def main():
    m = pd.read_csv(META, dtype={"grb": str, "obsid": str})
    a = pd.read_csv(ANCHORS, dtype=str)
    flags = [c for c in m.columns if c.startswith("flag_")]
    m["flagged"] = m[flags].any(axis=1)
    t90 = pd.to_numeric(m.t90_batcat_s, errors="coerce")
    good = t90 > 0
    bins = np.arange(-2.0, 3.4, 0.1)

    apply_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.6))
    ax.hist(np.log10(t90[good & ~m.flagged]), bins=bins, histtype="stepfilled",
            color="0.8", ec="0.3", lw=0.6, label=f"Unflagged ({(good & ~m.flagged).sum()})")
    ax.hist(np.log10(t90[good & m.flagged]), bins=bins, histtype="step", color="k", lw=0.8,
            hatch="////", label=f"Flagged ({(good & m.flagged).sum()})")
    ax.axvline(np.log10(2.0), color="0.3", lw=0.6, ls=(0, (1, 1)))
    j = a.merge(m, on="grb")
    j = j[j.excluded_from_evaluation.isna() | (j.excluded_from_evaluation == "")]
    seen = set()
    for r in j.itertuples():
        if r.role not in ROLE_STYLE:
            continue
        c, ls = ROLE_STYLE[r.role]
        x = np.log10(float(r.t90_batcat_s))
        ax.axvline(x, color=c, ls=ls, lw=1.0, label=r.role if r.role not in seen else None)
        seen.add(r.role)
    ax.set_xlabel(r"$\log_{10}(T_{90}/\mathrm{s})$")
    ax.set_ylabel("Number of bursts")
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(loc="center left", fontsize=6, handlelength=2.2)

    n = len(m)
    caption = (
        f"Distribution of BAT GRB Catalog T90 for the {n} preprocessed Swift/BAT bursts "
        "(bursts with a catalog T100 window and both pipeline files). Gray: bursts with no "
        "quality flag. Hatched: bursts with at least one quality flag (missing or absent bins, "
        "window outside the light curve, trigger-time difference > 1 s, nonpositive total "
        "counts, or fewer than 3 bins). Vertical lines mark the evaluation anchors with BAT "
        "data (GRB 060218 excluded, decision D6), by role: "
        + "; ".join(f"{r.grb} ({r.role}, {float(r.t90_batcat_s):.3g} s)"
                    for r in j.sort_values("role").itertuples() if r.role in ROLE_STYLE)
        + ". Dotted gray line: T90 = 2 s."
    )
    save_figure(fig, "sample_overview_t90", caption,
                inputs=[META, ANCHORS], script=__file__,
                parameters={"bins_log10_s": [float(bins[0]), float(bins[-1]), 0.1],
                            "n_bursts": int(n), "n_flagged": int(m.flagged.sum()),
                            "n_t90_nonpositive": int((~good).sum())},
                data={"log10_t90": np.log10(t90.where(good)), "flagged": m.flagged.astype(int)},
                notes=["T90 from the BAT GRB Catalog summary_burst_durations table."])
    print(f"bursts {n}, flagged {m.flagged.sum()}, T90 <= 0 or missing {(~good).sum()}")


if __name__ == "__main__":
    main()
