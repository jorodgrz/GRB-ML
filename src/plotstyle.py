"""Shared figure style and figure provenance for this project.

Every figure goes through `save_figure`, which writes:
  <name>.pdf        vector version (AAS Graphics Guide prefers EPS/PDF)
  <name>.png        raster preview at 300 dpi (AAS minimum for raster)
  <name>.json       caption, input files with SHA-256, script, git commit, package versions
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
"""
import datetime as dt
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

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
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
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


def _git_commit():
    """Read-only lookup of the current commit; marks uncommitted changes outside results/."""
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        # Outputs in results/ are being regenerated, so they do not count as code changes.
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".", ":!results"],
                               cwd=ROOT, capture_output=True, text=True,
                               check=True).stdout.strip()
        return rev + ("+uncommitted-changes" if dirty else "")
    except Exception:
        return "unknown"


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
    RESULTS.mkdir(exist_ok=True)
    paths = {"pdf": RESULTS / f"{name}.pdf", "png": RESULTS / f"{name}.png",
             "json": RESULTS / f"{name}.json"}
    fig.savefig(paths["pdf"], metadata={"CreationDate": None})  # identical bytes on rerun
    fig.savefig(paths["png"], dpi=300)
    if data is not None:
        paths["csv"] = RESULTS / f"{name}_data.csv"
        cols = list(data)
        arr = np.column_stack([np.asarray(data[c], dtype=float) for c in cols])
        np.savetxt(paths["csv"], arr, delimiter=",", header=",".join(cols), comments="",
                   fmt="%.10g")
    meta = {
        "figure": name,
        "caption": caption,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "script": str(Path(script).resolve().relative_to(ROOT)),
        "git_commit": _git_commit(),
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
