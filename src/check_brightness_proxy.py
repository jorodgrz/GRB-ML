"""Check of the brightness proxy used by D14, D16 and D17 (decision D17(c)).

`norm_counts` (total mask-weighted counts in the T100 window, all four bands; D4) is compared
with the BAT GRB Catalog energy fluence over T100 (15-150 keV, power-law fit; Lien et al. 2016;
summary_cflux/summary_T100/summary_pow_energy_fluence.txt), matched by BAT trigger ID.
Metadata only: no representation or ranking result is read.

Reported: Spearman rho over the ranking set (T90 > 2 s), the scatter of log10 fluence about a
straight-line fit in log10 norm_counts (dex), and every anchor's percentile under both measures.
Outputs: results/figures/brightness_vs_fluence.{pdf,png,json} + _data.csv, results/tables/brightness_vs_fluence_anchors.csv
Usage: .venv/bin/python src/check_brightness_proxy.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from baseline_jespersen import load_sample
from plotstyle import J20_STYLE, ROLE_STYLE, SINGLE_COLUMN_IN, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
CATALOGS = ROOT / "data" / "raw" / "catalogs"
ANCHORS = ROOT / "anchors" / "anchors.csv"
SHOWN = ["merger_long", "collapsar_sn"]


def read_fluence(path):
    """Trigger ID -> 15-150 keV fluence (erg cm^-2). Columns from the file header (checked
    2026-12-06): GRBname | Trig_ID | ... | 15_150kev | 15_150kev_low | 15_150kev_hi | ..."""
    header, rows = None, {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("## GRBname"):
                header = [c.strip() for c in line[2:].split("|")]
                continue
            if line.startswith("#") or not line.strip():
                continue
            p = [c.strip() for c in line.split("|")]
            if header is None or not p[1].isdigit():
                continue
            v = dict(zip(header, p))
            try:
                rows[int(p[1])] = float(v["15_150kev"])
            except (KeyError, ValueError):
                continue
    assert header is not None and "15_150kev" in header, "fluence file header changed"
    return rows


def main():
    path = sorted(CATALOGS.glob("batgrbcat_summary_T100_pow_energy_fluence_*.txt"))[-1]
    flu = read_fluence(path)
    meta, _ = load_sample()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    rank = t90 > 2.0
    counts = pd.to_numeric(meta.norm_counts).to_numpy()
    f = np.array([flu.get(int(t), np.nan) for t in meta.trigger])
    ok = rank & np.isfinite(f) & (f > 0)
    x, y = np.log10(counts[ok]), np.log10(f[ok])
    rho = spearmanr(x, y).statistic
    slope, icpt = np.polyfit(x, y, 1)
    scatter = float(np.std(y - (slope * x + icpt)))
    print(f"fluence file {path.name}: {len(flu)} triggers; matched in ranking set {ok.sum()} "
          f"of {rank.sum()}")
    print(f"Spearman rho(log norm_counts, log fluence 15-150 keV) = {rho:.3f}; "
          f"fit slope {slope:.3f}; scatter {scatter:.3f} dex")

    an = pd.read_csv(ANCHORS, dtype=str)
    rows = []
    for r in an.itertuples():
        i = np.flatnonzero(meta.grb.to_numpy() == r.grb)
        if not len(i):
            continue
        i = i[0]
        rows.append({"grb": r.grb, "role": r.role, "in_ranking_set": bool(rank[i]),
                     "norm_counts": counts[i], "fluence_15_150_erg_cm2": f[i],
                     "pct_norm_counts": 100 * np.mean(np.log10(counts[rank]) < np.log10(counts[i])),
                     "pct_fluence": (100 * np.mean(y < np.log10(f[i])) if np.isfinite(f[i])
                                     else np.nan)})
    ad = pd.DataFrame(rows)
    ad.to_csv(ROOT / "results" / "tables" / "brightness_vs_fluence_anchors.csv", index=False,
              float_format="%.4g")
    print(ad[ad.role.isin(SHOWN)].round(1).to_string(index=False))

    apply_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 3.0))
    c, mk, sz, _ = J20_STYLE[""]
    ax.scatter(x, y, s=3, c="0.6", lw=0, label=f"Ranking set ({ok.sum()})")
    for role in SHOWN:
        col, m, name = ROLE_STYLE[role]
        sub = ad[(ad.role == role) & np.isfinite(ad.fluence_15_150_erg_cm2)]
        ax.scatter(np.log10(sub.norm_counts), np.log10(sub.fluence_15_150_erg_cm2),
                   s=40 if m == "*" else 16, marker=m, facecolor=col, edgecolor="k", lw=0.5,
                   zorder=5, label=f"{name} ({len(sub)})")
    xx = np.linspace(x.min(), x.max(), 2)
    ax.plot(xx, slope * xx + icpt, color="k", lw=0.6, ls=(0, (3, 2)))
    ax.set_xlabel(r"$\log_{10}$(total counts in $T_{100}$, 15–350 keV)")
    ax.set_ylabel(r"$\log_{10}(S_{\mathrm{15–150}}/\mathrm{erg\,cm^{-2}})$")
    ax.legend(loc="upper left", fontsize=7)
    caption = (
        "Brightness proxy check (decision D17(c)). Horizontal: total mask-weighted counts in the "
        "BAT GRB Catalog T100 window, summed over the four bands (norm_counts, decision D4). "
        "Vertical: BAT GRB Catalog energy fluence over T100, 15-150 keV, power-law fit (Lien et "
        f"al. 2016), matched by trigger ID. Gray: the {ok.sum()} ranking-set bursts with a catalog "
        f"fluence. Spearman rho = {rho:.3f}; dashed line: least-squares fit (slope {slope:.2f}), "
        f"scatter about it {scatter:.2f} dex."
    )
    save_figure(fig, "brightness_vs_fluence", caption,
                inputs=[ROOT / "data" / "processed" / "bat_t100_meta.csv", path, ANCHORS],
                script=__file__,
                parameters={"spearman_rho": float(rho), "fit_slope": float(slope),
                            "fit_intercept": float(icpt), "scatter_dex": scatter,
                            "n_matched": int(ok.sum()), "n_ranking_set": int(rank.sum())},
                data={"log10_norm_counts": x, "log10_fluence_15_150": y})


if __name__ == "__main__":
    main()
