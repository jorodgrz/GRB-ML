"""Shared figure style and figure provenance for this project.

Every figure goes through `save_figure`, which writes:
  <name>.pdf        vector version (AAS Graphics Guide prefers EPS/PDF)
  <name>.png        raster preview at 300 dpi (AAS minimum for raster)
  <name>.json       caption, input files and code files with SHA-256, script, package versions
  <name>_data.csv   the exact numbers drawn in the figure (optional, recommended)

Style sources:
  AAS Graphics Guide, https://journals.aas.org/graphics-guide (vector formats, >= 300 dpi
    raster, >= 6 pt fonts, >= 0.5 pt lines, do not rely on color alone, perceptually
    uniform color maps such as viridis, readable in grayscale).
  Rougier, Droettboom & Bourne 2014, PLoS Comput Biol 10, e1003833,
    doi:10.1371/journal.pcbi.1003833 ("Ten simple rules for better figures").
  Okabe & Ito 2008 color-blind-safe palette, as recommended by Wong 2011,
    Nature Methods 8, 441, doi:10.1038/nmeth.1618.
Our own choices (not from a journal rule): 9 pt text, figure widths below, inward ticks on
all four axes with minor ticks (common astronomy convention), no in-figure titles
(the information goes in the caption).

AAS Graphics Guide rules checked on 2026-12-06 (https://journals.aas.org/graphics-guide):
"A minimum of 6 pt. font size", lines "at minimum 0.5 points", "color as the only
distinguishing delimiter ... should be generally avoided", "colored symbols should be varied in
shape", panel letters "within the box around the figure", and "Spelling and use of numbers and
units in figures should conform to usage in the body of the text". The guide states no column
widths and says figures may be resized, so figures are saved at a fixed size (no tight bounding
box) and MIN_FONT_PT / MIN_LINE_PT are enforced by `check_figure` in `save_figure`.

One encoding for every figure: ROLE_STYLE (anchor roles) and J20_STYLE (Jespersen et al. 2020
classes) give the same color, marker and plain-language name everywhere. Vermillion always means
a long merger anchor.
"""
import datetime as dt
import hashlib
import json
import platform
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"   # PDF, PNG and provenance JSON of each figure
TABLES = RESULTS / "tables"     # every CSV and result JSON, including figure data

# Figure widths in inches (our choice; the AAS guide sets no fixed widths).
SINGLE_COLUMN_IN = 3.5
DOUBLE_COLUMN_IN = 7.1

# Okabe & Ito (2008) palette, color-blind safe. Black first for primary data.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

MIN_FONT_PT = 6.0   # AAS Graphics Guide
MIN_LINE_PT = 0.5   # AAS Graphics Guide

# Anchor roles (anchors/anchors.csv): (color, marker, plain-language name for legends).
# Yellow is not used: too little contrast on white.
ROLE_STYLE = {
    "merger_long": (OKABE_ITO["vermillion"], "*", "Long GRB, merger origin (consensus)"),
    "merger_long_disputed": (OKABE_ITO["orange"], "P", "Long GRB, merger origin (disputed)"),
    "merger_short_kn": (OKABE_ITO["blue"], "D", "Short GRB with kilonova"),
    "merger_short_kn_candidate": (OKABE_ITO["blue"], "v", "Short GRB, kilonova candidate"),
    "collapsar_sn": (OKABE_ITO["bluish_green"], "s", "GRB with supernova"),
}
# Jespersen et al. (2020) Table 1 classes: (color, marker, size in pt^2, name).
J20_STYLE = {
    "L": (OKABE_ITO["sky_blue"], "o", 3, "J20 type L"),
    "S": (OKABE_ITO["reddish_purple"], "^", 6, "J20 type S"),
    "Discarded": ("0.45", "x", 6, "Discarded by J20"),
    "": ("0.78", ".", 3, "Not in J20"),
}
# Representation names in src/rank_evaluate.py -> text used in figures and the paper.
REP_NAMES = {
    "fourier": "Fourier (J20)",
    "fourier_euclid": "Fourier (J20),\nEuclidean",
    "fourier_pca50": "Fourier, PCA 50",
    "t90_hardness": "$T_{90}$, hardness",
    "t90_hardness_counts": "$T_{90}$, hardness,\ncounts",
}


def rep_label(name):
    """Plain-language label of a representation (encoder_seed<S> -> 'Encoder, seed S')."""
    if name.startswith("encoder_seed"):
        return f"Encoder,\nseed {name.removeprefix('encoder_seed')}"
    return REP_NAMES.get(name, name)


def panel_label(ax, text):
    """Panel letter inside the axes box (AAS rule), on a white patch so data do not hide it."""
    ax.text(0.02, 0.98, text, transform=ax.transAxes, va="top", ha="left", fontsize=8,
            zorder=10, bbox=dict(fc="white", ec="none", pad=0.8, alpha=0.85))


def place_labels(ax, xy, texts, fontsize=6.0, avoid=None, radius_pt=4.0):
    """Greedy placement of short point labels so that they do not overlap one another or the
    points in `avoid` (default: xy). Tries 8 positions around each point; the axis limits must
    be final. Returns the Text objects."""
    fig = ax.figure
    fig.canvas.draw()
    to_pt = 72.0 / fig.dpi
    P = ax.transData.transform(np.asarray(xy, float)) * to_pt          # points in pt
    A = ax.transData.transform(np.asarray(xy if avoid is None else avoid, float)) * to_pt
    dirs = [(1, 1), (1, -1), (-1, 1), (-1, -1), (1, 0), (-1, 0), (0, 1), (0, -1)]
    placed, out = [], []
    for (px, py), t in zip(P, texts):
        w, h = 0.55 * fontsize * len(str(t)), 0.8 * fontsize
        best, best_cost = None, np.inf
        for dx, dy in dirs:
            ox, oy = dx * radius_pt, dy * radius_pt
            x0 = px + ox - (w if dx < 0 else 0 if dx > 0 else w / 2)
            y0 = py + oy - (h if dy < 0 else 0 if dy > 0 else h / 2)
            box = (x0, y0, x0 + w, y0 + h)
            cost = sum(max(0, min(box[2], b[2]) - max(box[0], b[0]))
                       * max(0, min(box[3], b[3]) - max(box[1], b[1])) for b in placed)
            inside = ((A[:, 0] > box[0] - 2) & (A[:, 0] < box[2] + 2)
                      & (A[:, 1] > box[1] - 2) & (A[:, 1] < box[3] + 2)).sum()
            cost += 30.0 * inside
            if cost < best_cost:
                best, best_cost = (ox, oy, dx, dy, box), cost
        ox, oy, dx, dy, box = best
        placed.append(box)
        out.append(ax.annotate(
            str(t), ax.transData.inverted().transform((px / to_pt, py / to_pt)),
            xytext=(ox, oy), textcoords="offset points", fontsize=fontsize, zorder=6,
            ha="left" if dx > 0 else "right" if dx < 0 else "center",
            va="bottom" if dy > 0 else "top" if dy < 0 else "center"))
    return out


def check_figure(fig):
    """Raise if any text is below MIN_FONT_PT or any drawn line/edge is below MIN_LINE_PT."""
    bad = []
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT - 1e-6:
            bad.append(f"text {t.get_text()[:20]!r} at {t.get_fontsize()} pt")
    for a in fig.findobj(matplotlib.lines.Line2D):
        if a.get_visible() and a.get_linestyle() not in ("None", "none", "") and len(a.get_xdata()):
            if 0 < a.get_linewidth() < MIN_LINE_PT - 1e-6:
                bad.append(f"line {a.get_label()!r} at {a.get_linewidth()} pt")
    for c in fig.findobj(matplotlib.collections.Collection):
        lws = np.atleast_1d(c.get_linewidths())
        ecs = c.get_edgecolors()
        drawn = len(c.get_paths()) > 0  # e.g. empty colorbar dividers draw nothing
        if (c.get_visible() and drawn and len(ecs)
                and np.any((lws > 0) & (lws < MIN_LINE_PT - 1e-6))):
            bad.append(f"collection {c.get_label()!r} edge at {lws.min()} pt")
    if bad:
        raise ValueError("AAS minimums violated: " + "; ".join(sorted(set(bad))[:10]))


STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5,
    "ytick.minor.width": 0.5,
    "legend.frameon": False,
    "axes.prop_cycle": matplotlib.cycler(color=list(OKABE_ITO.values())),
    "image.cmap": "viridis",
    "savefig.dpi": 300,
    "savefig.bbox": None,  # fixed size: the saved width is the width the figure was drawn at
    "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.02,
    "figure.constrained_layout.w_pad": 0.02,
    "pdf.fonttype": 42,  # embed TrueType fonts so text stays editable/searchable
    "ps.fonttype": 42,
}


def apply_style():
    plt.rcParams.update(STYLE)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _code_hashes(script):
    """SHA-256 of the figure script and of every project module it loaded from src/.

    The code version is recorded as file hashes, not a git commit: match these hashes against
    a commit (`git hash-object` is not SHA-256, so compare with `shasum -a 256` on a checkout).
    """
    src = ROOT / "src"
    files = {Path(script).resolve()}
    for mod in list(sys.modules.values()):
        f = getattr(mod, "__file__", None)
        if f and Path(f).resolve().parent == src:
            files.add(Path(f).resolve())
    return {str(p.relative_to(ROOT)): sha256(p) for p in sorted(files)}


def _versions():
    out = {"python": platform.python_version()}
    for mod in ("numpy", "scipy", "astropy", "matplotlib", "pandas", "torch", "sklearn"):
        if mod in sys.modules:
            out[mod] = getattr(sys.modules[mod], "__version__", "unknown")
    return out


def save_figure(fig, name, caption, inputs, script, parameters=None, data=None, notes=None):
    """Save PDF + PNG + provenance JSON (+ data CSV) for one figure.

    caption:    full figure caption (what is shown, units, binning, what lines/shading mean)
    inputs:     list of input file paths
    script:     path of the script that made the figure
    parameters: dict of all numbers/choices that affect the figure
    data:       dict of equal-length 1D arrays written to <name>_data.csv
    notes:      list of caveats (e.g. unverified items)
    """
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    check_figure(fig)
    paths = {"pdf": FIGURES / f"{name}.pdf", "png": FIGURES / f"{name}.png",
             "json": FIGURES / f"{name}.json"}
    fig.savefig(paths["pdf"], metadata={"CreationDate": None})  # identical bytes on rerun
    fig.savefig(paths["png"], dpi=300)
    if data is not None:
        paths["csv"] = TABLES / f"{name}_data.csv"
        cols = list(data)
        bad = [c for c in cols if "," in c]
        assert not bad, f"data column names must not contain commas (CSV header): {bad}"
        arr = np.column_stack([np.asarray(data[c], dtype=float) for c in cols])
        np.savetxt(paths["csv"], arr, delimiter=",", header=",".join(cols), comments="",
                   fmt="%.10g")
    meta = {
        "figure": name,
        "caption": caption,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "script": str(Path(script).resolve().relative_to(ROOT)),
        "code_sha256": _code_hashes(script),
        "inputs": [{"path": str(Path(p).resolve().relative_to(ROOT)), "sha256": sha256(p)}
                   for p in inputs],
        "parameters": parameters or {},
        "notes": notes or [],
        "software": _versions(),
        "outputs": {k: str(v.relative_to(ROOT)) for k, v in paths.items()},
    }
    with open(paths["json"], "w") as fh:
        json.dump(meta, fh, indent=2)
    return paths
