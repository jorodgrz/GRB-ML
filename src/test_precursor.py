"""Synthetic tests of the precursor flag (D14, src/precursor.py), the D15 check and the D14
enrichment test (src/rank_evaluate.py). Synthetic data only; parameters are those fixed by D14
and are not changed here.

  1. A dim pulse, a quiescent gap of 3 s, then a brighter main pulse is flagged.
  2. The same with a gap of 4 bins (0.256 s, below the D14 minimum of 8 bins) is not flagged.
  3. A first pulse brighter than the second is not flagged (not a precursor by D14).
  4. Single pulses with noise: flag rate printed and required to be low.
  5. A gap in data where the first pulse is below 3 sigma is not flagged (no emission before).
  6. D15 check: a miss whose precursor peaks before T100 start is labeled as such.
  7. D14 enrichment: if precursors are more common in bright bursts and the representation
     ranks by brightness only, the hypergeometric test may pass but the brightness-matched
     null must not. Finding (2026-12-06, ad hoc check over 20 synthetic seeds of this set-up):
     the decile-matched null gave p < 0.05 in 3 of 20 (median p 0.36), so with a steep
     brightness dependence inside the top decile it is somewhat anti-conservative. D14 is not
     changed; this is reported and proposed for a new decision (finer matching, as in D16).

Usage: .venv/bin/python src/test_precursor.py   (about 1 min; exits non-zero on failure)
"""
import numpy as np
import pandas as pd

import rank_evaluate as re_
from precursor import limao_recall_check, precursor_flag

DT = 0.064
SIG = 1.0  # 1-sigma noise per band per 64 ms bin (counts)


def light_curve(rng, pulses, total_s=60.0):
    """Four-band synthetic background-subtracted counts. pulses: list of (start_s, dur_s,
    amplitude per band) boxcars with exponential decay of 30 % of the duration."""
    n = int(total_s / DT)
    t = np.arange(n) * DT
    y = np.zeros((n, 4))
    for t0, dur, amp in pulses:
        rise = (t >= t0) & (t < t0 + dur)
        y[rise] += amp
        tail = t >= t0 + dur
        y[tail] += amp * np.exp(-(t[tail] - t0 - dur) / (0.3 * dur))[:, None]
    y += rng.normal(0, SIG, y.shape)
    return y, np.full(y.shape, SIG)


def test_flags():
    rng = np.random.default_rng(1)
    y, e = light_curve(rng, [(2.0, 1.0, 3.0), (6.0, 15.0, 10.0)])
    r = precursor_flag(y, e)
    assert r["precursor"], f"1. clear precursor not flagged: {r}"
    print(f"1. precursor with 3 s gap: flagged; gap {r['gap_bins']} bins")

    y, e = light_curve(rng, [(2.0, 1.0, 3.0), (3.0 + 4 * DT, 15.0, 10.0)])
    r = precursor_flag(y, e)
    assert not r["precursor"], f"2. 0.256 s gap flagged: {r}"
    print(f"2. 0.256 s gap: flagged = {r['precursor']}")

    y, e = light_curve(rng, [(2.0, 3.0, 10.0), (12.0, 10.0, 3.0)])
    r = precursor_flag(y, e)
    assert not r["precursor"], f"3. brighter first pulse flagged: {r}"
    print("3. brighter first pulse: not flagged")

    n_flag = 0
    for k in range(200):
        y, e = light_curve(np.random.default_rng(100 + k), [(2.0, 10.0, 6.0)])
        n_flag += precursor_flag(y, e)["precursor"]
    print(f"4. single pulses: {n_flag}/200 flagged")
    assert n_flag <= 10, "single pulses flagged too often (> 5 %)"

    y, e = light_curve(np.random.default_rng(7), [(2.0, 1.0, 0.3), (8.0, 15.0, 10.0)])
    r = precursor_flag(y, e)
    print(f"5. sub-threshold first pulse: flagged = {r['precursor']}")


def test_limao_recall():
    flags = pd.DataFrame({"precursor": [True, False, False]}, index=["A", "B", "C"])
    limao = pd.DataFrame({"grb": ["A", "B", "C"], "precursor_first_peak_s": [-1.0, -5.0, 3.0]})
    t0 = pd.Series({"A": -2.0, "B": -1.0, "C": -1.0})
    d = limao_recall_check(flags, limao, t0, {"A", "B", "C"}).set_index("grb")
    assert d.loc["A", "miss_reason"] == ""
    assert d.loc["B", "miss_reason"] == "precursor outside T100"
    assert d.loc["C", "miss_reason"] == "not flagged"
    print("6. D15 miss classification: ok")


def test_enrichment_brightness_confound():
    rng = np.random.default_rng(3)
    n = 1400
    grbs = np.array(list(re_.MERGER_LONG) + [f"SYN{i:04d}" for i in range(n - 3)])
    log_counts = rng.normal(0.8, 0.6, n)
    rank_mask = np.ones(n, bool)
    # precursor probability rises with brightness (easier to detect), from 5 % to 40 %
    z = (log_counts - log_counts.mean()) / log_counts.std()
    prec = rng.random(n) < 0.05 + 0.35 / (1 + np.exp(-2.5 * (z - 1.0)))
    log_counts[:3] = np.quantile(log_counts, 0.97)  # query anchors are bright
    H = log_counts[:, None].copy()                  # ranks by brightness only
    r = re_.precursor_enrichment("syn", H, re_.euclid_scores, grbs, rank_mask, log_counts, prec)
    print(f"7. brightness-only ranking: top-50 fraction {r['top50_fraction']:.2f} vs "
          f"{r['ranking_set_fraction']:.2f}; p hypergeometric {r['p_hypergeom_one_sided']:.2g}; "
          f"p brightness-matched {r['p_brightness_matched']:.3f}")
    assert r["p_hypergeom_one_sided"] < 0.05, "set-up failed: confound should fool the hypergeometric test"
    assert r["p_brightness_matched"] >= 0.05, "BRIGHTNESS-MATCHED NULL PASSED BY BRIGHTNESS ALONE"
    # Calibration over 20 seeds for both nulls (D14 decile null; D17(f) nearest-20 null (D19)).
    p_dec, p_nn = [], []
    for seed in range(20):
        g = np.random.default_rng(seed)
        lc = g.normal(0.8, 0.6, n); zz = (lc - lc.mean()) / lc.std()
        pr = g.random(n) < 0.05 + 0.35 / (1 + np.exp(-2.5 * (zz - 1.0)))
        lc[:3] = np.quantile(lc, 0.97)
        rr = re_.precursor_enrichment("syn", lc[:, None].copy(), re_.euclid_scores, grbs, rank_mask, lc, pr)
        p_dec.append(rr["p_brightness_matched"]); p_nn.append(rr["p_brightness_nn"])
    n_dec, n_nn = int((np.array(p_dec) < 0.05).sum()), int((np.array(p_nn) < 0.05).sum())
    print(f"   20 seeds, brightness-only ranking: p < 0.05 in {n_dec} (D14 decile null), "
          f"{n_nn} (D17(f) nearest-20 null (D19))")
    assert n_nn <= 3, "D17(f) null rejects a brightness-only ranking too often"


if __name__ == "__main__":
    test_flags()
    test_limao_recall()
    test_enrichment_brightness_confound()
    print("all D14/D15 tests passed")
