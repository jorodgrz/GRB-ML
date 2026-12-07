"""Checkpoint figure: T90 distribution of the preprocessed BAT sample, with anchors marked.

Inputs: data/processed/bat_t100_meta.csv (from src/preprocess_bat.py), anchors/anchors.csv.
Usage: .venv/bin/python src/fig_sample_overview.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

from plotstyle import ROLE_STYLE, SINGLE_COLUMN_IN, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / "data" / "processed" / "bat_t100_meta.csv"
ANCHORS = ROOT / "anchors" / "anchors.csv"
ROLES = ["merger_long", "merger_short_kn", "collapsar_sn"]  # anchor roles shown (top to bottom)
BIN_DEX = 0.1


def main():
    m = pd.read_csv(META, dtype={"grb": str, "obsid": str})
    a = pd.read_csv(ANCHORS, dtype=str)
    flags = [c for c in m.columns if c.startswith("flag_")]
    m["flagged"] = m[flags].any(axis=1)
    t90 = pd.to_numeric(m.t90_batcat_s, errors="coerce")
    good = t90 > 0
    bins = np.arange(-2.0, 3.4, BIN_DEX)

    j = a.merge(m, on="grb")
    j = j[(j.excluded_from_evaluation.isna() | (j.excluded_from_evaluation == ""))
          & j.role.isin(ROLES)]

    apply_style()
    fig, (top, ax) = plt.subplots(2, 1, figsize=(SINGLE_COLUMN_IN, 3.0), sharex=True,
                                  gridspec_kw={"height_ratios": [1, 3.6]})
    # Top strip: one row per anchor role, one marker per anchor (shape and color by role).
    for k, role in enumerate(ROLES):
        c, mk, name = ROLE_STYLE[role]
        x = np.sort(np.log10(pd.to_numeric(j.t90_batcat_s[j.role == role]).to_numpy()))
        # Display only: markers closer than 0.08 dex alternate above and below the row line.
        dy, flip = np.zeros(x.size), 1
        for i in range(1, x.size):
            if x[i] - x[i - 1] < 0.08:
                dy[i] = 0.22 * flip
                flip = -flip
            else:
                flip = 1
        top.scatter(x, -k + dy, marker=mk, s=28 if mk == "*" else 14,
                    facecolor=c, edgecolor="k", lw=0.5, zorder=3)
    top.set_yticks(-np.arange(len(ROLES)))
    top.set_yticklabels([ROLE_STYLE[r][2].replace(" origin (consensus)", "")
                         .replace("Long GRB, merger", "Long merger") for r in ROLES], fontsize=7)
    top.set_ylim(-len(ROLES) + 0.4, 0.6)
    top.tick_params(axis="y", which="both", length=0, right=False)
    top.tick_params(axis="x", which="both", labelbottom=False)
    top.yaxis.set_minor_locator(plt.NullLocator())
    top.axvline(np.log10(2.0), color="0.3", lw=0.6, ls=(0, (1, 1)))

    ax.hist(np.log10(t90[good & ~m.flagged]), bins=bins, histtype="stepfilled",
            color="0.8", ec="0.3", lw=0.6, label=f"No quality flag ({(good & ~m.flagged).sum()})")
    ax.hist(np.log10(t90[good & m.flagged]), bins=bins, histtype="step", color="k", lw=0.8,
            hatch="////", label=f"Quality flag ({(good & m.flagged).sum()})")
    ax.axvline(np.log10(2.0), color="0.3", lw=0.6, ls=(0, (1, 1)))
    ax.set_xlabel(r"$\log_{10}(T_{90}/\mathrm{s})$")
    ax.set_ylabel(f"Bursts per {BIN_DEX:g} dex")
    ax.set_xlim(bins[0], bins[-1])
    ax.legend(loc="upper left", fontsize=7)

    n = len(m)
    caption = (
        f"Distribution of BAT GRB Catalog T90 for the {n} preprocessed Swift/BAT bursts "
        f"(bursts with a catalog T100 window and both pipeline files), in bins of {BIN_DEX:g} dex. "
        "Gray: bursts with no quality flag. Hatched: bursts with at least one quality flag "
        "(missing or absent bins, window outside the light curve, trigger-time difference "
        "> 1 s, nonpositive total counts, or fewer than 3 bins). Top: T90 of the evaluation "
        "anchors with BAT data, one row per role (GRB 060218 excluded, decision D6): "
        + "; ".join(f"{r.grb} ({ROLE_STYLE[r.role][2]}, {float(r.t90_batcat_s):.3g} s)"
                    for r in j.sort_values(["role", "grb"]).itertuples())
        + ". Dotted gray line: T90 = 2 s."
    )
    save_figure(fig, "sample_overview_t90", caption,
                inputs=[META, ANCHORS], script=__file__,
                parameters={"bins_log10_s": [float(bins[0]), float(bins[-1]), BIN_DEX],
                            "n_bursts": int(n), "n_flagged": int(m.flagged.sum()),
                            "n_t90_nonpositive": int((~good).sum())},
                data={"log10_t90": np.log10(t90.where(good)), "flagged": m.flagged.astype(int)},
                notes=["T90 from the BAT GRB Catalog summary_burst_durations table."])
    print(f"bursts {n}, flagged {m.flagged.sum()}, T90 <= 0 or missing {(~good).sum()}")


if __name__ == "__main__":
    main()
