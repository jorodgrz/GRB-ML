"""Independent re-extraction of the main-test features (F1, F1_150, F2, no_tail, split_bin).

Recomputes them for every unflagged burst from data/processed/bat_t100.npz with its own Bayesian
blocks (Scargle et al. 2013, point measures, ncp_prior from Sec. 3.3) and compares with
data/processed/features.csv. Imports nothing from src/.

Known difference: astropy's bayesian_blocks (8.0.2) drops the first change point when the best
partition gives every bin its own block, which happens only for light curves of a few bins. Such
bursts are reported as expected; any other difference fails the check (exit code 1).
Usage: .venv/bin/python src/check_features.py   (about 5 min)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = str(Path(__file__).resolve().parents[1]) + "/"

def bb_measures(x, s):
    """Optimal partition; returns block start indices. Fitness per block: b^2 / (4a),
    a = sum 1/(2 s^2), b = sum x / s^2 (Scargle 2013 eq. for normal errors)."""
    n = len(x)
    if n == 1:
        return np.array([0])
    prior = 1.32 + 0.577 * np.log10(n)
    a = 0.5 / s**2; b = x / s**2
    best = np.zeros(n); last = np.zeros(n, int)
    A = np.concatenate([[0.0], np.cumsum(a)]); B = np.concatenate([[0.0], np.cumsum(b)])
    for r in range(n):
        aa = A[r + 1] - A[:r + 1]; bbb = B[r + 1] - B[:r + 1]
        fit = bbb**2 / (4 * aa) - prior + np.concatenate([[0.0], best[:r]])
        k = int(np.argmax(fit)); best[r] = fit[k]; last[r] = k
    cps = []; i = n
    while i > 0:
        k = last[i - 1]; cps.append(k); i = k
    return np.array(sorted(cps))

def feats(c, e):
    x = c.sum(1); s = np.sqrt((e**2).sum(1))
    st = bb_measures(x, s); sp = np.append(st[1:], len(x))
    every_bin = len(st) == len(x)
    w = 1 / s**2
    rate = np.array([(x[i:j] * w[i:j]).sum() / w[i:j].sum() for i, j in zip(st, sp)])
    p = int(np.argmax(rate))
    low = [k for k in range(p + 1, len(rate)) if rate[k] < 0.3 * rate[p]]
    def none(split=-1): return dict(F1=0.0, F1_150=0.0, F2=0.0, no_tail=1, split_bin=split, every_bin=every_bin)
    if not low: return none()
    t0 = int(st[low[0]])
    if x[t0:].sum() / np.sqrt((s[t0:]**2).sum()) < 3: return none()
    S, T = c[:t0].sum(0), c[t0:].sum(0)
    if S[0] + S[1] <= 0 or T[0] + T[1] <= 0 or c.sum() <= 0: return none(t0)
    hr = lambda v: max((v[2] + v[3]) / (v[0] + v[1]), 1e-3)
    h150 = lambda v: max(v[2] / (v[0] + v[1]), 1e-3)
    return dict(F1=np.log10(hr(S)) - np.log10(hr(T)), F1_150=np.log10(h150(S)) - np.log10(h150(T)),
                F2=T.sum() / c.sum(), no_tail=0, split_bin=t0, every_bin=every_bin)

meta = pd.read_csv(R + "data/processed/bat_t100_meta.csv", dtype={"grb": str})
z = np.load(R + "data/processed/bat_t100.npz")
keep = np.flatnonzero(~meta[[k for k in meta.columns if k.startswith("flag_")]].any(axis=1).to_numpy())
rows = []
for i in keep:
    g = meta.grb.iloc[i]
    o = z["offsets"]; r = feats(z["counts"][o[i]:o[i+1]].astype(float), z["errors"][o[i]:o[i+1]].astype(float))
    r["grb"] = g; rows.append(r)
mine = pd.DataFrame(rows).set_index("grb")
ref = pd.read_csv(R + "data/processed/features.csv", dtype={"grb": str}).set_index("grb").loc[mine.index]
diff = pd.Series(False, index=mine.index)
for col in ["no_tail", "split_bin"]:
    diff |= mine[col] != ref[col]
for col in ["F1", "F1_150", "F2"]:
    diff |= (mine[col] - ref[col]).abs() > 1e-5 * np.maximum(1, ref[col].abs())
expected = diff & mine.every_bin
other = diff & ~mine.every_bin
print(f"{len(mine)} bursts; identical: {int((~diff).sum())}; "
      f"astropy every-bin case: {int(expected.sum())} {list(mine.index[expected])}; other differences: {int(other.sum())}")
if other.any():
    print("differ:", list(mine.index[other][:20]))
sys.exit(1 if other.any() else 0)
