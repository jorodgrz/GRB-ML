"""Physical light-curve features for the D18 primary test (decision D18).

Computed the same way for every unflagged burst (D7) from its catalog-T100, 64 ms, four-band
light curve; parameters are fixed by D18 and never tuned on anchors.

Spike/tail split: Bayesian blocks on the summed 15-350 keV light curve with the D14 settings
(src/precursor.py). Peak block = block with the highest rate. The spike ends at the start of the
first block after the peak block whose rate is below TAIL_FRAC (0.3) of the peak block rate
(the 30 % value appears in Kaneko et al. 2015, Sec. 2.1, as a rule for selecting spike-like
long bursts, not as their spike definition). Spike = T100 start to that block; tail = the rest.
A tail is "detected" only if such a block exists and the summed tail counts are at least
SIG_TAIL (3) times their error; otherwise F1 = 0, F2 = 0 and no_tail = 1.

  F1 (primary)  log10 HR(spike) - log10 HR(tail); HR = counts(50-350 keV) / counts(15-50 keV),
                as in the t90_hardness baseline (each HR clipped at 1e-3). F1 = 0 if no tail.
  F1_150 (D22)  as F1 but with HR = counts(50-100 keV) / counts(15-50 keV), inside the 15-150 keV
                range of the BAT calibration (Garcia-Cifuentes et al. 2023); same split; secondary.
  F2            tail counts / total counts (all bands); 0 if no tail.
  F3            spectral lag of the spike, 15-25 keV relative to 50-100 keV (positive = soft
                band later), Ukwatta et al. 2010: CCF without mean subtraction (their Eq. 2),
                Gaussian fitted to the CCF points around the peak with CCF >= 0.5 x peak,
                uncertainty from N_MC Monte Carlo realizations (counts + N(0,1) x error).
                Missing if the spike has fewer than 8 bins, the fit fails, or the peak CCF is
                below CCF_MIN (0.5; our choice: the CCF peak tracks signal-to-noise, Ukwatta et
                al. 2010 Sec. II.3.1).

Output (data/processed/, not in git): features_d18.csv, one row per unflagged burst. This
script prints only sample-wide counts, never values for anchors.
Usage: .venv/bin/python src/features_d18.py [--n-mc 1000]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

from precursor import blocks

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
DT = 0.064
TAIL_FRAC = 0.3     # D18; value from the Kaneko et al. 2015 selection rule (Sec. 2.1)
SIG_TAIL = 3.0      # D18, same threshold as D14 emission blocks
HR_CLIP = 1e-3      # as t90_hardness in src/rank_evaluate.py
CCF_MIN = 0.5       # D18 (F3 reliability)
MIN_SPIKE_BINS = 8  # D18 (F3)
MAX_LAG_BINS = 160  # D18 (F3): CCF evaluated for |delay| <= 10.24 s


def hardness(c):
    """c: [T, 4] counts. (50-350 keV) / (15-50 keV), clipped at HR_CLIP."""
    s = c.sum(0)
    return max((s[2] + s[3]) / (s[0] + s[1]), HR_CLIP) if (s[0] + s[1]) > 0 else np.nan


def hardness_150(c):
    """D22. c: [T, 4] counts. (50-100 keV) / (15-50 keV), clipped at HR_CLIP."""
    s = c.sum(0)
    return max(s[2] / (s[0] + s[1]), HR_CLIP) if (s[0] + s[1]) > 0 else np.nan


def split_spike_tail(counts, errors):
    """Index of the first tail bin (or None if no tail is detected), following D18."""
    x = counts.sum(1)
    s = np.sqrt((errors ** 2).sum(1))
    starts, stops, rate, _ = blocks(x, s)
    p = int(np.argmax(rate))
    after = np.flatnonzero((np.arange(len(rate)) > p) & (rate < TAIL_FRAC * rate[p]))
    if not len(after):
        return None
    t0 = int(starts[after[0]])
    tail_sig = x[t0:].sum() / np.sqrt((s[t0:] ** 2).sum())
    return t0 if tail_sig >= SIG_TAIL else None


def ccf_band(x, y, max_d):
    """Ukwatta et al. 2010 Eq. 2 for delays -max_d..max_d: sum_i x_i y_{i+d} / sqrt(sum x^2 sum y^2)."""
    n = len(x)
    norm = np.sqrt((x * x).sum() * (y * y).sum())
    full = np.correlate(y, x, mode="full")  # index n-1 + d  <->  sum_i x_i y_{i+d}
    d = np.arange(-min(max_d, n - 1), min(max_d, n - 1) + 1)
    return d, full[n - 1 + d] / norm if norm > 0 else np.full(d.size, np.nan)


def gauss(d, a, mu, sig, c):
    return a * np.exp(-0.5 * ((d - mu) / sig) ** 2) + c


def lag_once(hard, soft, max_d=MAX_LAG_BINS):
    """Lag in seconds (positive = soft later) and the peak CCF value, or (nan, peak)."""
    d, c = ccf_band(hard, soft, max_d)
    if not np.isfinite(c).all():
        return np.nan, np.nan
    k = int(np.argmax(c))
    peak = c[k]
    lo = k
    while lo > 0 and c[lo - 1] >= 0.5 * peak:
        lo -= 1
    hi = k
    while hi < len(c) - 1 and c[hi + 1] >= 0.5 * peak:
        hi += 1
    if hi - lo < 3:
        return float(d[k]) * DT, peak
    try:
        popt, _ = curve_fit(gauss, d[lo:hi + 1], c[lo:hi + 1],
                            p0=[peak, d[k], max((hi - lo) / 2, 1.0), 0.0], maxfev=2000)
    except (RuntimeError, ValueError):
        return np.nan, peak
    mu = popt[1]
    if not (d[lo] <= mu <= d[hi]):
        return np.nan, peak
    return float(mu) * DT, peak


def spike_lag(counts, errors, rng, n_mc):
    """F3 for the spike bins: lag (s), MC standard deviation (s), peak CCF."""
    if len(counts) < MIN_SPIKE_BINS:
        return np.nan, np.nan, np.nan
    hard, soft = counts[:, 2], counts[:, 0]
    lag, peak = lag_once(hard, soft)
    if not np.isfinite(lag) or not np.isfinite(peak) or peak < CCF_MIN:
        return np.nan, np.nan, peak
    sims = []
    for _ in range(n_mc):
        h = hard + rng.standard_normal(hard.size) * errors[:, 2]
        s = soft + rng.standard_normal(soft.size) * errors[:, 0]
        sims.append(lag_once(h, s)[0])
    sims = np.asarray(sims)
    return lag, float(np.nanstd(sims)), peak


def burst_features(counts, errors, rng, n_mc):
    counts = np.asarray(counts, float); errors = np.asarray(errors, float)
    t0 = split_spike_tail(counts, errors)
    end = len(counts) if t0 is None else t0
    lag, lag_err, ccf_peak = spike_lag(counts[:end], errors[:end], rng, n_mc)
    if t0 is None:
        return {"F1": 0.0, "F1_150": 0.0, "F2": 0.0, "no_tail": 1, "split_bin": -1,
                "F3_lag_s": lag, "F3_err_s": lag_err, "F3_ccf_peak": ccf_peak}
    hs, ht = hardness(counts[:t0]), hardness(counts[t0:])
    tot = counts.sum()
    if not (np.isfinite(hs) and np.isfinite(ht)) or tot <= 0:
        return {"F1": 0.0, "F1_150": 0.0, "F2": 0.0, "no_tail": 1, "split_bin": t0,
                "F3_lag_s": lag, "F3_err_s": lag_err, "F3_ccf_peak": ccf_peak}
    hs2, ht2 = hardness_150(counts[:t0]), hardness_150(counts[t0:])
    f1_150 = float(np.log10(hs2) - np.log10(ht2)) if np.isfinite(hs2) and np.isfinite(ht2) else 0.0
    return {"F1": float(np.log10(hs) - np.log10(ht)), "F1_150": f1_150,
            "F2": float(counts[t0:].sum() / tot),
            "no_tail": 0, "split_bin": t0,
            "F3_lag_s": lag, "F3_err_s": lag_err, "F3_ccf_peak": ccf_peak}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-mc", type=int, default=1000)
    args = ap.parse_args()
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str, "obsid": str})
    z = np.load(PROC / "bat_t100.npz")
    flags = [c for c in meta.columns if c.startswith("flag_")]
    keep = np.flatnonzero(~meta[flags].any(axis=1).to_numpy())
    off, C, E = z["offsets"], z["counts"], z["errors"]
    rng = np.random.default_rng(0)
    rows = []
    for k, i in enumerate(keep):
        r = burst_features(C[off[i]:off[i + 1]], E[off[i]:off[i + 1]], rng, args.n_mc)
        r["grb"] = meta.grb.iloc[i]
        rows.append(r)
        if (k + 1) % 200 == 0:
            print(f"  {k + 1}/{len(keep)} bursts", flush=True)
    df = pd.DataFrame(rows)
    df = df[["grb"] + [c for c in df.columns if c != "grb"]]
    df.to_csv(PROC / "features_d18.csv", index=False, float_format="%.6g")
    print(f"wrote data/processed/features_d18.csv: {len(df)} bursts; no tail {int(df.no_tail.sum())}; "
          f"F3 defined {int(df.F3_lag_s.notna().sum())}")


if __name__ == "__main__":
    main()
