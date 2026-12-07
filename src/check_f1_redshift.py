"""How much does redshift alone change the D18 hardness contrast F1?

F1 = log10 HR(spike) - log10 HR(tail), HR = photons(50-350 keV) / photons(15-50 keV). For a
burst with fixed rest-frame spectra, moving it to redshift z lowers both observed peak energies
by (1 + z). This script computes F1(z) for Band-function photon spectra (Band et al. 1993) in
three illustrative cases. The spectral parameters are assumptions chosen to span a hard spike
with a soft tail, mild softening, and no evolution; they are not fits to any burst.

Not modeled: the BAT detector response (HR here is in photon space), time dilation of the
light curve (which can move the D18 spike/tail split), and the fainter tail at higher z.

The anchor redshifts (5 consensus mergers, 17 supernova bursts in the evaluation) are drawn on
the figure for scale. Each value is checked against the text of the paper it comes from
(papers/html/), so none is typed in unchecked.

Usage: .venv/bin/python src/check_f1_redshift.py
Output: results/figures/redshift_effect_on_f1.{pdf,png,json} and _data.csv.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
from scipy.integrate import quad

from plotstyle import ROLE_STYLE, SINGLE_COLUMN_IN, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "papers" / "html"

# (alpha, beta, rest-frame Ep in keV) for spike and tail; illustrative assumptions
CASES = {
    "hard spike, soft tail": ((-0.7, -2.5, 800.0), (-1.5, -2.5, 60.0)),
    "mild softening": ((-1.0, -2.3, 300.0), (-1.1, -2.3, 150.0)),
    "no evolution": ((-1.0, -2.3, 300.0), (-1.0, -2.3, 300.0)),
}
Z_REF = 0.228  # median redshift of the five consensus merger anchors (below)

# Levan et al. 2026, Table 3 (z column): burst -> z as printed
LEVAN = {"050724": "0.257", "060614": "0.13", "191019A": "0.248", "211211A": "0.076",
         "211227A": "0.228", "100316D": "0.0591", "130427A": "0.34", "161219B": "0.147",
         "171205A": "0.0368", "190829A": "0.0785", "120422A": "0.28", "150818A": "0.282",
         "180728A": "0.117", "120714B": "0.398", "130831A": "0.479", "201015A": "0.426"}
# supernova anchors not in Levan Table 3: (z as printed, paper HTML, text that must occur)
OTHER = {"091127": ("0.490", "Berger2011_1106.3073", "GRB 091127 (z=0.490)"),
         "050525A": ("0.606", "DellaValle2006b_astro-ph_0604109", "its redshift to be z=0.606"),
         "081007": ("0.5295", "Jin2013_1306.4585", "at z=0.5295"),
         "101219B": ("0.55", "Sparre2011_1105.0422", "we measure a redshift of z=0.55"),
         "130215A": ("0.597", "Cano2014_1405.3114", "The redshift was measured to be z=0.597"),
         "240825A": ("0.659", "Schneider2026_2609.35697", "GRB 240825A at z=0.659")}
MERGERS = ["050724", "060614", "191019A", "211211A", "211227A"]


class _Cells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells, self.buf, self.inside = [], [], False

    def handle_starttag(self, tag, attrs):
        if tag in ("td", "th"):
            self.inside, self.buf = True, []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.inside:
            self.cells.append("".join(self.buf).strip())
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.buf.append(data)


def _text(name):
    t = (HTML / f"{name}.html").read_text(encoding="utf-8", errors="replace")
    t = re.sub(r"<(script|style|annotation)[^>]*>.*?</\1>", " ", t, flags=re.S)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", "", t.replace("&nbsp;", " "))


def checked_redshifts():
    """Anchor redshifts, each confirmed in its source; raises if any is not found."""
    p = _Cells()
    p.feed((HTML / "Levan2026_2607.26133.html").read_text(encoding="utf-8", errors="replace"))
    cells = p.cells
    z = {}
    for grb, val in LEVAN.items():
        idx = [i for i, c in enumerate(cells) if c == grb]
        assert any(val in cells[i + 1:i + 5] for i in idx), f"{grb} z={val} not in Levan Table 3"
        z[grb] = float(val)
    for grb, (val, paper, phrase) in OTHER.items():
        assert phrase.replace(" ", "") in _text(paper), f"{grb}: '{phrase}' not in {paper}"
        z[grb] = float(val)
    assert len(z) == 22 and all(m in z for m in MERGERS)
    return z


def band(E, a, b, ep):
    e0 = ep / (2 + a)
    eb = (a - b) * e0
    return np.where(E < eb, E ** a * np.exp(-E / e0), eb ** (a - b) * np.exp(b - a) * E ** b)


def log_hr(a, b, ep_obs):
    eb = (a - b) * ep_obs / (2 + a)  # break energy: tell quad where the kink is

    def n(lo, hi):
        pts = [eb] if lo < eb < hi else None
        return quad(lambda E: band(E, a, b, ep_obs), lo, hi, limit=200, points=pts)[0]

    return np.log10(n(50, 350) / n(15, 50))


def f1(spike, tail, z):
    return log_hr(spike[0], spike[1], spike[2] / (1 + z)) - log_hr(tail[0], tail[1], tail[2] / (1 + z))


def main():
    zs = checked_redshifts()
    z_m = np.array([zs[g] for g in MERGERS])
    z_s = np.array([v for g, v in zs.items() if g not in MERGERS])
    assert np.isclose(np.median(z_m), Z_REF) and len(z_s) == 17
    grid = np.round(np.geomspace(0.03, 3.0, 61), 4)
    data = {"z": grid}
    summary = {}
    for name, (sp, tl) in CASES.items():
        ref = f1(sp, tl, Z_REF)
        d = np.array([f1(sp, tl, z) for z in grid]) - ref
        dm = [f1(sp, tl, z) - ref for z in z_m]
        ds = [f1(sp, tl, z) - ref for z in z_s]
        data["dF1_" + name.replace(",", "").replace(" ", "_")] = d  # no commas: CSV header
        summary[name] = {"F1_at_z_ref": round(float(ref), 4),
                         "dF1_at_median_SN_z": round(float(f1(sp, tl, np.median(z_s)) - ref), 4),
                         "dF1_at_z_2": round(float(f1(sp, tl, 2.0) - ref), 4),
                         "dF1_range_merger_anchors": [round(float(min(dm)), 4), round(float(max(dm)), 4)],
                         "dF1_range_supernova_anchors": [round(float(min(ds)), 4), round(float(max(ds)), 4)],
                         "max_abs_dF1_on_grid": round(float(np.abs(d).max()), 4),
                         "z_of_max_dF1_on_grid": float(grid[d.argmax()]),
                         "increasing_up_to_max_anchor_z": bool(np.all(np.diff(
                             [f1(sp, tl, z) for z in np.linspace(z_s.min(), z_s.max(), 50)]) >= 0))}
    apply_style()
    fig, ax = plt.subplots(figsize=(SINGLE_COLUMN_IN, 2.8), layout="constrained")
    styles = [("-", "0.0"), ("--", "0.35"), (":", "0.55")]  # grays: role and J20 colors are reserved
    for (name, _), (ls, col) in zip(CASES.items(), styles):
        ax.plot(grid, data["dF1_" + name.replace(",", "").replace(" ", "_")], ls=ls, color=col, lw=1.2, label=name)
    ymin = ax.get_ylim()[0]
    for zz, role in [(z_m, "merger_long"), (z_s, "collapsar_sn")]:
        c, mk, label = ROLE_STYLE[role]
        ax.plot(zz, np.full(zz.size, ymin), ls="none", marker="|", ms=7, mew=1.0, color=c,
                label=f"{label}: z of {zz.size} anchors")
    ax.set_xscale("log")
    ax.set_xlabel("Redshift z")
    ax.set_ylabel(r"$F_1(z) - F_1(z = 0.228)$ (dex)")
    ax.legend(loc="upper left", fontsize=6.5, frameon=False)
    caption = ("Change of the D18 hardness contrast F1 with redshift alone, relative to z = 0.228 "
               "(median of the five consensus merger anchors), for Band-function photon spectra "
               "with assumed rest-frame parameters (alpha, beta, Ep in keV): hard spike and soft "
               "tail (-0.7, -2.5, 800; -1.5, -2.5, 60), mild softening (-1.0, -2.3, 300; -1.1, "
               "-2.3, 150), no evolution (both -1.0, -2.3, 300). HR = photons in 50-350 keV over "
               "15-50 keV; no detector response, no time dilation of the light curve. Ticks at "
               "the bottom: redshifts of the 5 consensus merger anchors and the 17 supernova "
               "anchors in the evaluation, each checked against its source paper.")
    save_figure(fig, "redshift_effect_on_f1", caption,
                inputs=[HTML / "Levan2026_2607.26133.html"] + [HTML / f"{v[1]}.html" for v in OTHER.values()],
                script=__file__,
                parameters={"cases": {k: {"spike": v[0], "tail": v[1]} for k, v in CASES.items()},
                            "z_ref": Z_REF, "median_z_supernova_anchors": float(np.median(z_s)),
                            "n_supernova_anchors_below_z_ref": int((z_s < Z_REF).sum()),
                            "n_supernova_anchors_beyond_max_merger_z": int((z_s > z_m.max()).sum()),
                            "summary": summary},
                data=data,
                notes=["Spectral parameters are illustrative assumptions, not fits.",
                       "Photon-space hardness: the BAT response is not applied."])
    print(f"median z: mergers {np.median(z_m):.3f}, supernova anchors {np.median(z_s):.3f}; "
          f"supernova anchors beyond z = {z_m.max()}: {(z_s > z_m.max()).sum()} of {z_s.size}; "
          f"below z = {Z_REF}: {(z_s < Z_REF).sum()}")
    for k, v in summary.items():
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
