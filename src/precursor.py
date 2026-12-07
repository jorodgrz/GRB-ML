"""Precursor flag (decision D14) and its check against Li & Mao 2022 (decision D15).
Parameters are fixed by D14 and are never tuned on anchors or on the
Li & Mao list.

D14 flag, per burst, on the summed 15-350 keV light curve inside the catalog T100 window:
1. Sum the four bands (counts per 64 ms bin); error = square root of the summed band variances
   (bands treated as independent).
2. Bayesian blocks (astropy `bayesian_blocks`, fitness='measures') with
   ncp_prior = 1.32 + 0.577 log10 N, N = number of bins (Scargle et al. 2013, Sec. 3.3, point
   measures, false-positive rate 0.05). Set explicitly because astropy's `p0` uses the
   event-data formula (eq. 21) for every fitness (checked in the installed astropy source).
3. Block rate and its error: the model of the `measures` fitness is a constant per block, whose
   maximum-likelihood value is the inverse-variance weighted mean sum(x/s^2)/sum(1/s^2), with
   error 1/sqrt(sum(1/s^2)). D14's "mean rate / its error" is read as this ratio (significance).
4. Emission block: significance >= 3. Quiescent block: significance < 3.
5. Precursor: emission, then a run of consecutive quiescent blocks lasting >= 8 bins (0.512 s),
   then emission whose peak block rate is higher than the peak block rate of all emission before
   the gap. Any gap that satisfies this flags the burst; the first such gap is reported.

Outputs (data/processed/, not in git): precursor_flags.csv, one row per unflagged burst (D7).
The D15 check (`--limao-check`) reads anchors/precursors_limao2022.csv (src/extract_limao2022.py). The D14
enrichment test is in src/rank_evaluate.py.

Usage: .venv/bin/python src/precursor.py           # flags -> data/processed/precursor_flags.csv
       .venv/bin/python src/precursor.py --limao-check     # also the D15 check -> results/tables/precursor_recall_limao2022.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.stats import bayesian_blocks

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
SIG_EMISSION = 3.0       # D14
MIN_GAP_BINS = 8         # D14: 8 x 64 ms = 0.512 s
DT = 0.064               # s per bin (checked in preprocess_bat.py)


def ncp_prior_measures(n):
    """Scargle et al. 2013, Sec. 3.3: ncp_prior = 1.32 + 0.577 log10 N (point measures)."""
    return 1.32 + 0.577 * np.log10(n)


def blocks(x, s):
    """Bayesian blocks on a binned series. Returns block start and stop bin indices
    (stop exclusive), weighted-mean rate and its error per block."""
    n = len(x)
    if n == 1:
        starts, stops = np.array([0]), np.array([1])
    else:
        # Bin indices as times: astropy puts edges at midpoints (k + 0.5), first at 0 and last
        # at n - 1, so ceil() maps every edge to the first bin of the next block.
        edges = bayesian_blocks(np.arange(n, dtype=float), x, s, fitness="measures",
                                ncp_prior=ncp_prior_measures(n))
        b = np.ceil(edges - 1e-9).astype(int)
        b[0], b[-1] = 0, n
        b = np.unique(b)
        starts, stops = b[:-1], b[1:]
    w = 1.0 / s ** 2
    cw = np.concatenate([[0.0], np.cumsum(w)])
    cxw = np.concatenate([[0.0], np.cumsum(x * w)])
    sw = cw[stops] - cw[starts]
    rate = (cxw[stops] - cxw[starts]) / sw
    err = 1.0 / np.sqrt(sw)
    return starts, stops, rate, err


def precursor_flag(counts, errors):
    """D14 flag for one burst. counts, errors: [T, 4] counts per bin and 1-sigma errors."""
    x = np.asarray(counts, float).sum(1)
    s = np.sqrt((np.asarray(errors, float) ** 2).sum(1))
    if (s <= 0).any():
        raise ValueError("non-positive error; Bayesian blocks needs sigma > 0")
    starts, stops, rate, err = blocks(x, s)
    emis = rate / err >= SIG_EMISSION
    out = {"n_bins": len(x), "n_blocks": len(starts), "n_emission_blocks": int(emis.sum()),
           "precursor": False, "pre_end_bin": -1, "gap_bins": 0, "main_start_bin": -1,
           "peak_ratio_main_to_pre": np.nan}
    k = 0
    nb = len(starts)
    while k < nb:
        if emis[k]:
            k += 1
            continue
        j = k
        while j < nb and not emis[j]:
            j += 1
        # quiescent run = blocks k .. j-1
        gap = int(stops[j - 1] - starts[k])
        if k > 0 and j < nb and gap >= MIN_GAP_BINS:
            pre_peak = rate[:k][emis[:k]].max()
            main_peak = rate[j:][emis[j:]].max()
            if main_peak > pre_peak:
                out.update(precursor=True, pre_end_bin=int(stops[k - 1]), gap_bins=gap,
                           main_start_bin=int(starts[j]),
                           peak_ratio_main_to_pre=float(main_peak / pre_peak))
                return out
        k = j
    return out


def limao_recall_check(flags, limao, t100_start, rank_set):
    """D15: recall of the D14 flag on the Li & Mao 2022 bursts in the ranking set. A miss is
    'precursor outside T100' if their first precursor pulse peaks before our T100 window starts
    (peak, not the fitted start t_s, which can precede any visible emission), else 'not flagged'.
    flags: DataFrame indexed by grb with column precursor; limao: anchors/precursors_limao2022.csv;
    t100_start: Series indexed by grb (s since trigger); rank_set: set of ranking-set grb names."""
    rows = []
    for r in limao.itertuples():
        if r.grb not in rank_set:
            continue
        hit = bool(flags.loc[r.grb, "precursor"])
        outside = bool(r.precursor_first_peak_s < t100_start.loc[r.grb])
        rows.append({"grb": r.grb, "flagged": hit, "precursor_first_peak_s": r.precursor_first_peak_s,
                     "t100_start_s": t100_start.loc[r.grb],
                     "miss_reason": "" if hit else ("precursor outside T100" if outside
                                                    else "not flagged")})
    return pd.DataFrame(rows)


def limao_recall_report(flags_csv=PROC / "precursor_flags.csv"):
    """Writes results/tables/precursor_recall_limao2022.csv and prints recall, the miss split and the flag
    fraction in the ranking set next to the published rates (Li & Mao 2022: 13.8 % of BAT
    GRBs with redshift; Burlon et al. 2008: 15 of 105). Not tuned on anything (D15)."""
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str})
    fl = pd.read_csv(flags_csv, dtype={"grb": str}).set_index("grb")
    t90 = pd.to_numeric(meta.set_index("grb").t90_batcat_s)
    rank = set(fl.index[(t90.reindex(fl.index) > 2.0).to_numpy()])
    limao = pd.read_csv(ROOT / "anchors" / "precursors_limao2022.csv", dtype={"grb": str})
    t0 = pd.to_numeric(meta.set_index("grb").t100_start_s)
    d = limao_recall_check(fl, limao, t0, rank)
    d.to_csv(ROOT / "results" / "tables" / "precursor_recall_limao2022.csv", index=False, float_format="%.4g")
    frac = fl.loc[sorted(rank), "precursor"].mean()
    print(f"D15: {len(d)} Li & Mao bursts in the ranking set; flagged {d.flagged.sum()} "
          f"(recall {d.flagged.mean():.3f}); misses: {d.miss_reason[d.miss_reason != ''].value_counts().to_dict()}")
    print(f"D15: flag fraction in the ranking set {frac:.3f} ({int(fl.loc[sorted(rank), 'precursor'].sum())}"
          f"/{len(rank)}); published: Li & Mao 2022 0.138, Burlon et al. 2008 15/105 = 0.143")
    return d


def main():
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str, "obsid": str})
    z = np.load(PROC / "bat_t100.npz")
    flags = [c for c in meta.columns if c.startswith("flag_")]
    keep = np.flatnonzero(~meta[flags].any(axis=1).to_numpy())
    off, C, E, T = z["offsets"], z["counts"], z["errors"], z["t_start"]
    rows = []
    for i in keep:
        a, b = off[i], off[i + 1]
        r = precursor_flag(C[a:b], E[a:b])
        t = T[a:b]
        r["grb"] = meta.grb.iloc[i]
        r["pre_end_s"] = t[r["pre_end_bin"] - 1] + DT if r["precursor"] else np.nan
        r["main_start_s"] = t[r["main_start_bin"]] if r["precursor"] else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["grb"] + [c for c in df.columns if c != "grb"]
    df[cols].to_csv(PROC / "precursor_flags.csv", index=False, float_format="%.6g")
    print(f"wrote {PROC.relative_to(ROOT)}/precursor_flags.csv: {len(df)} bursts")
    if "--limao-check" in sys.argv:
        limao_recall_report()


if __name__ == "__main__":
    main()
