"""Synthetic tests of the D18 features (src/features.py), the D18 test and the D19 leak
checks (src/evaluate_features.py). No real light curve, feature value or representation is used:
light curves are synthetic; the null checks use the real catalog metadata (T90, norm_counts,
hardness, anchors, ranking set) with synthetic feature values.

Usage: .venv/bin/python src/test_features.py   (about 3-5 min)
"""
import time

import numpy as np

import evaluate_features as ev
import features as fd
import rank_evaluate as re_

DT = fd.DT
N_SEED = 20          # draws per leak check
MAX_PASS = 3         # of 20: allowed passes for a confounder-only feature (nominal 1; binomial
                     # P(X >= 4 | n=20, p=0.05) = 0.016)


def pulse(t, t0, rise, decay):
    y = np.where(t < t0, np.exp(-((t - t0) / rise) ** 2), np.exp(-(t - t0) / decay))
    return y


def synth_lc(rng, n_bins, comps, bkg_sd=1.0):
    """comps: list of (amplitude per band [4], profile [n_bins]). Gaussian noise with sd
    sqrt(bkg_sd^2 + signal) per bin and band (mask-weighted counts are background-subtracted)."""
    sig = np.zeros((n_bins, 4))
    for amp, prof in comps:
        sig += np.outer(prof, amp)
    err = np.sqrt(bkg_sd ** 2 + np.clip(sig, 0, None))
    return sig + rng.standard_normal(sig.shape) * err, err


HARD = np.array([1.0, 1.5, 2.0, 3.0])    # HR = 5 / 2.5 = 2
SOFT = np.array([3.0, 2.0, 0.6, 0.4])    # HR = 1 / 5 = 0.2


def test_features():
    rng = np.random.default_rng(1)
    t = np.arange(800) * DT  # 51.2 s
    # 1. hard spike (about 1 s) + soft tail (about 30 s), as for 211211A-like bursts
    f1, f2, nt = [], [], []
    for _ in range(20):
        c, e = synth_lc(rng, t.size, [(20 * HARD, pulse(t, 2.0, 0.2, 0.8)),
                                      (3 * SOFT, pulse(t, 8.0, 3.0, 15.0))])
        r = fd.burst_features(c, e, rng, n_mc=0)
        f1.append(r["F1"]); f2.append(r["F2"]); nt.append(r["no_tail"])
    print(f"1. hard spike + soft tail: F1 median {np.median(f1):.2f} (true log10 HR contrast "
          f"{np.log10(2 / 0.2):.2f}), F2 median {np.median(f2):.2f}, no tail in {sum(nt)}/20")
    assert sum(nt) == 0 and np.median(f1) > 0.5, "spike/tail contrast not recovered"
    # 1b (D22). F1_150 on the same kind of burst: true log10 contrast log10(0.8 / 0.12) = 0.82
    g = []
    for _ in range(20):
        c, e = synth_lc(rng, t.size, [(20 * HARD, pulse(t, 2.0, 0.2, 0.8)),
                                      (3 * SOFT, pulse(t, 8.0, 3.0, 15.0))])
        g.append(fd.burst_features(c, e, rng, n_mc=0)["F1_150"])
    print(f"1b. F1_150 median {np.median(g):.2f} (true {np.log10(0.8 / 0.12):.2f})")
    assert np.median(g) > 0.5, "F1_150 contrast not recovered"
    # 1c (D22). spike and tail differ only in the 100-350 keV channel: F1 sees it, F1_150 must not
    a, b = np.array([1.0, 1.5, 2.0, 6.0]), np.array([1.0, 1.5, 2.0, 0.5])
    h1, h2 = [], []
    for _ in range(20):
        c, e = synth_lc(rng, t.size, [(20 * a, pulse(t, 2.0, 0.2, 0.8)), (3 * b, pulse(t, 8.0, 3.0, 15.0))])
        r = fd.burst_features(c, e, rng, n_mc=0); h1.append(r["F1"]); h2.append(r["F1_150"])
    print(f"1c. contrast only above 100 keV: F1 median {np.median(h1):.2f}, F1_150 median {np.median(h2):.3f}")
    assert np.median(h1) > 0.2 and abs(np.median(h2)) < 0.1, "F1_150 responds to 100-350 keV"
    # 2. two pulses of the same hardness: no contrast
    f1 = []
    for _ in range(20):
        c, e = synth_lc(rng, t.size, [(20 * HARD, pulse(t, 2.0, 0.2, 0.8)),
                                      (3 * HARD, pulse(t, 8.0, 3.0, 15.0))])
        f1.append(fd.burst_features(c, e, rng, n_mc=0)["F1"])
    print(f"2. same hardness in spike and tail: F1 median {np.median(f1):.3f}, "
          f"max |F1| {np.max(np.abs(f1)):.3f}")
    assert abs(np.median(f1)) < 0.1, "spurious contrast for uniform hardness"
    # 3a. spike that ends abruptly, then background only: no tail detected
    nt = []
    for _ in range(50):
        c, e = synth_lc(rng, t.size, [(20 * HARD, pulse(t, 2.0, 0.2, 0.05))])
        nt.append(fd.burst_features(c, e, rng, n_mc=0)["no_tail"])
    print(f"3a. spike, then background only: no tail in {sum(nt)}/50")
    assert sum(nt) >= 45, "tail detected in background"
    # 3b. by definition (D18) the decay of a single pulse below 30 % of its peak is a "tail";
    # with constant hardness its F1 is about 0 (test 2). Reported, not asserted.
    nt, f1 = [], []
    for _ in range(50):
        c, e = synth_lc(rng, t.size, [(20 * HARD, pulse(t, 2.0, 0.2, 0.3))])
        r = fd.burst_features(c, e, rng, n_mc=0); nt.append(r["no_tail"]); f1.append(r["F1"])
    print(f"3b. single pulse, 0.3 s decay: no tail in {sum(nt)}/50; F1 median {np.median(f1):.3f}")
    assert abs(np.median(f1)) < 0.1
    # 4. lag: soft band (15-25 keV) delayed by 0.32 s relative to 50-100 keV
    lags = []
    for _ in range(20):
        prof = pulse(t, 5.0, 0.6, 1.5)
        prof_late = pulse(t, 5.32, 0.6, 1.5)
        c, e = synth_lc(rng, t.size, [(np.array([0, 40, 40, 40.]), prof),
                                      (np.array([40, 0, 0, 0.]), prof_late)])
        lag, err, peak = fd.spike_lag(c, e, rng, n_mc=50)
        lags.append(lag)
    lags = np.array(lags)
    print(f"4. injected lag 0.320 s: recovered median {np.nanmedian(lags):.3f} s, "
          f"sd {np.nanstd(lags):.3f} s, defined in {np.isfinite(lags).sum()}/20")
    assert np.isfinite(lags).sum() >= 18 and abs(np.nanmedian(lags) - 0.32) < 0.05
    # 5. zero lag
    lags = []
    for _ in range(20):
        c, e = synth_lc(rng, t.size, [(np.array([40, 40, 40, 40.]), pulse(t, 5.0, 0.6, 1.5))])
        lags.append(fd.spike_lag(c, e, rng, n_mc=0)[0])
    print(f"5. zero lag: recovered median {np.nanmedian(lags):.3f} s")
    assert abs(np.nanmedian(lags)) < 0.03
    # 6. faint burst: F1 noisier but not biased by more than 0.15 dex
    f1b, f1f = [], []
    for _ in range(40):
        for amp, out in ((1.0, f1b), (0.25, f1f)):
            c, e = synth_lc(rng, t.size, [(amp * 20 * HARD, pulse(t, 2.0, 0.2, 0.8)),
                                          (amp * 3 * SOFT, pulse(t, 8.0, 3.0, 15.0))])
            r = fd.burst_features(c, e, rng, n_mc=0)
            if not r["no_tail"]:
                out.append(r["F1"])
    print(f"6. 4x fainter: F1 median {np.median(f1f):.2f} (bright {np.median(f1b):.2f}); tail "
          f"detected in {len(f1f)}/40 faint, {len(f1b)}/40 bright")
    print("   NOTE: F1 depends on brightness through tail detection and noise; this is why the "
          "D18 null is brightness-matched (D19).")


def test_stats():
    assert ev.auc([2, 3], [1, 1]) == 1.0 and ev.auc([1], [1]) == 0.0
    assert ev.auc([0], [1], "less") == 1.0 and np.isnan(ev.auc([np.nan], [1]))
    adj = ev.holm([0.01, 0.04])
    assert np.allclose(adj, [0.02, 0.04]), adj
    null = np.linspace(0, 1, 999)
    assert abs(ev.p_value(0.5, null, "two-sided") - 1.0) < 0.01
    assert ev.p_value(1.1, null, "greater") == 1 / 1000
    print("7. auc, holm and p_value: ok")


def leak_checks(ctx):
    n = len(ctx["grbs"])
    rm = ctx["rank_mask"]
    z = lambda x: (x - x[rm].mean()) / x[rm].std()
    lc, lt, lh = z(ctx["log_counts"]), z(np.log10(ctx["t90"])), z(ctx["log_hard"])
    pools = re_.matched_pools(ctx["A"], ctx["eligible"], ctx["log_counts"], ctx["t90"], rm,
                              k=re_.K_NULL, log_hard=ctx["log_hard"])
    out = {}
    cases = {"brightness x6": 6 * lc, "T90 x6": 6 * lt, "hardness x6": 6 * lh,
             "brightness+hardness x6": 6 * (lc + lh) / np.sqrt(2)}
    for name, base in cases.items():
        for kind in ("brightness_t90", "brightness_t90_hardness"):
            ps = []
            for s in range(N_SEED):
                f = base + np.random.default_rng(100 + s).normal(size=n)
                ps.append(ev.test_feature(f, ctx, ctx["A"], kind, "greater",
                                          pools=pools[kind], n_null=500, seed=s)[2])
            out[(name, kind)] = int((np.array(ps) < re_.ALPHA).sum())
    return out, pools


def test_nulls():
    t0 = time.time()
    ctx = ev.sample_context()
    n = len(ctx["grbs"])
    out, pools = leak_checks(ctx)
    print(f"8. D19 leak checks, confounder-only features (6 x standardized + N(0,1)), "
          f"p < 0.05 in N of {N_SEED} draws (k = {re_.K_NULL}):")
    for (name, kind), k in out.items():
        print(f"   {name:24s} {kind:26s} {k:2d}")
    # Required (D19): a confounder that the null matches on must not pass it.
    fails = [(nm, kd, k) for (nm, kd), k in out.items()
             if k > MAX_PASS and (kd == "brightness_t90_hardness" or "hardness" not in nm)]
    # 9. noise calibration
    ps = [ev.test_feature(np.random.default_rng(500 + s).normal(size=n), ctx, ctx["A"],
                          "brightness_t90", "greater", pools=pools["brightness_t90"],
                          n_null=500, seed=s)[2] for s in range(100)]
    rate = float((np.array(ps) < re_.ALPHA).mean())
    print(f"9. noise features, 100 draws: p < 0.05 in {rate:.2f} (nominal 0.05)")
    assert rate <= 0.10, "primary null rejects noise too often"
    # 10. real signal independent of the confounders
    rng = np.random.default_rng(7)
    f = rng.normal(size=n)
    f[np.concatenate([ctx["A"], rng.choice(ctx["eligible"], 50, replace=False)])] += 3.0
    obs, _, p = ev.test_feature(f, ctx, ctx["A"], "brightness_t90", "greater",
                                pools=pools["brightness_t90"], n_null=500)
    print(f"10. signal delta = 3: AUC {obs:.3f}, p {p:.4f}")
    assert p < 0.05
    # 11 (D23(a)): the same null with the six disputed bursts as positives
    D = ctx["D"]
    rm = ctx["rank_mask"]
    z = lambda x: (x - x[rm].mean()) / x[rm].std()
    poolsD = re_.matched_pools(D, ctx["eligible"], ctx["log_counts"], ctx["t90"], rm,
                               k=re_.K_NULL)["brightness_t90"]
    leak = {}
    for name, base in {"brightness x6": 6 * z(ctx["log_counts"]), "T90 x6": 6 * z(np.log10(ctx["t90"]))}.items():
        ps = [ev.test_feature(base + np.random.default_rng(300 + s).normal(size=n), ctx, D, "brightness_t90",
                              "greater", pools=poolsD, n_null=500, seed=s)[2] for s in range(N_SEED)]
        leak[name] = int((np.array(ps) < re_.ALPHA).sum())
    ps = [ev.test_feature(np.random.default_rng(700 + s).normal(size=n), ctx, D, "brightness_t90",
                          "greater", pools=poolsD, n_null=500, seed=s)[2] for s in range(100)]
    rateD = float((np.array(ps) < re_.ALPHA).mean())
    f = rng.normal(size=n); f[np.concatenate([D, rng.choice(ctx["eligible"], 50, replace=False)])] += 3.0
    pD = ev.test_feature(f, ctx, D, "brightness_t90", "greater", pools=poolsD, n_null=500)[2]
    print(f"11. D23(a) null, six disputed positives: brightness x6 passes {leak['brightness x6']}/{N_SEED}, "
          f"T90 x6 {leak['T90 x6']}/{N_SEED}; noise rate {rateD:.2f}; signal delta = 3: p {pD:.4f}")
    assert max(leak.values()) <= MAX_PASS and rateD <= 0.10 and pD < 0.05, "D23(a) null fails its checks"
    print(f"   ({time.time() - t0:.0f} s)")
    return fails


def main():
    t0 = time.time()
    test_features()
    test_stats()
    fails = test_nulls()
    if fails:
        print("D19 LEAK CHECK FAILED (null not usable as specified): "
              + "; ".join(f"{nm} vs {kd}: {k}/{N_SEED}" for nm, kd, k in fails))
        raise SystemExit(1)
    print(f"all D18 tests passed ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
