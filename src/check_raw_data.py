"""Independent check of the preprocessing.

Re-reads every processed burst's BAT light curve (sw<obsid>bevms.lc.gz) and the BAT GRB Catalog
duration table, rebuilds the T100 window and the counts and errors per 64 ms bin, and compares
them with data/processed/bat_t100.npz and bat_t100_meta.csv (number of bins, counts, errors,
total counts, catalog T90). Imports nothing from src/. Exit code 1 on any difference.
Usage: .venv/bin/python src/check_raw_data.py   (about 5 min)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

R = str(Path(__file__).resolve().parents[1]) + "/"
cat = {}
for line in open(R + "data/raw/catalogs/batgrbcat_summary_burst_durations_20261031.txt"):
    if line.startswith("#") or "|" not in line: continue
    f = [x.strip() for x in line.split("|")]
    def num(v):
        try: return float(v)
        except ValueError: return np.nan
    cat[f[0].replace("GRB", "")] = dict(met=num(f[2]), t100_0=num(f[3]), t100_1=num(f[4]), t90_0=num(f[5]), t90_1=num(f[6]))
meta = pd.read_csv(R + "data/processed/bat_t100_meta.csv", dtype={"grb": str, "grb_batcat": str, "obsid": str})
z = np.load(R + "data/processed/bat_t100.npz"); o = z["offsets"]
bad = {"counts": [], "errors": [], "t90": [], "norm": [], "nbins": [], "nocat": []}
for i, r in meta.iterrows():
    key = str(r.grb_batcat).replace("GRB", "")
    c = cat.get(key)
    if c is None: bad["nocat"].append(r.grb); continue
    with fits.open(R + f"data/raw/swift_bat/{r.obsid}/sw{r.obsid}bevms.lc.gz") as h:
        hd = h["RATE"].header; d = h["RATE"].data
        dt = hd["TIMEDEL"]; trig = hd["TRIGTIME"]
        t = d["TIME"] - hd.get("TIMEPIXR", 0.0) * dt - trig
        rate = np.atleast_2d(d["RATE"]).astype(float); err = np.atleast_2d(d["ERROR"]).astype(float)
    sh = c["met"] - trig
    w0, w1 = c["t100_0"] + sh, c["t100_1"] + sh
    keep = (t + dt > w0 + 1e-6) & (t < w1 - 1e-6)
    cnt, ce = rate[keep] * dt, err[keep] * dt
    C, E = z["counts"][o[i]:o[i + 1]], z["errors"][o[i]:o[i + 1]]
    if len(C) != len(cnt): bad["nbins"].append(r.grb); continue
    if not np.allclose(C, cnt, rtol=1e-6, atol=1e-9): bad["counts"].append(r.grb)
    if not np.allclose(E, ce, rtol=1e-6, atol=1e-9): bad["errors"].append(r.grb)
    t90 = c["t90_1"] - c["t90_0"]
    if np.isfinite(t90) and abs(t90 - float(r.t90_batcat_s)) > 1.5e-3: bad["t90"].append(r.grb)
    if abs(cnt.sum() - float(r.norm_counts)) > 1e-5 * max(1, abs(cnt.sum())): bad["norm"].append(r.grb)
print("bursts checked:", len(meta))
for k, v in bad.items(): print(f"{k}: {len(v)} {v[:10]}")
sys.exit(1 if any(bad.values()) else 0)
