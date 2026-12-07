"""Synthetic tests of the evaluation code in src/rank_evaluate.py (D12(a), D13, D16).

Synthetic data only: no real representation is loaded, so the tests cannot be tuned to the
real result. The tests check that the code does what the decisions say, not what the result will be:
  1. Helpers: pct_many equals percentile_rank; sim_matrix equals cosine/euclid scores;
     brightness deciles have equal counts on the ranking set.
  2. A representation that encodes only brightness and duration separates the synthetic merger
     anchors from the collapsars (the unmatched random null is passed), but must NOT pass the
     D16 primary null (brightness and T90 matched).
  3. A representation with a real hidden class shared by the merger anchors, independent of
     brightness and duration, must pass the D16 primary null.
  4. Calibration: for pure-noise representations the primary p-value is not small too often.
  5. representation_verdict applies the D16(d) reading rule mechanically.
  6. The D16 figure renders and meets the AAS minimums (not saved).
  7. D17(d): a representation that encodes brightness, duration and hardness, with harder merger
     anchors, passes the D16 primary null but must NOT pass the hardness-matched null.
  8. D17(b): the anchor bootstrap gives a zero interval for identical representations and an
     interval above zero for a real signal against noise. D17(c) balance rows are complete.
  9. euclid_scores (dot-product form) equals the direct formula.

Usage: .venv/bin/python src/test_nulls.py   (about 2-4 min; exits non-zero on failure)
"""
import time

import numpy as np
import pandas as pd

import rank_evaluate as re_
from plotstyle import check_figure

RNG = np.random.default_rng(12345)
N = 1400


def synthetic_sample(rng, n=N):
    """Names, log10 counts, T90, ranking mask, anchor indices. Merger anchors are bright and
    about 50-110 s long, as the real consensus anchors; supernova anchors follow the population."""
    names = list(re_.CONSENSUS) + list(re_.SUPERNOVA) + list(re_.DISPUTED)
    names = list(dict.fromkeys(names))
    others = [f"SYN{i:04d}" for i in range(n - len(names))]
    grbs = np.array(names + others)
    log_counts = rng.normal(0.8, 0.6, n)
    log_t90 = rng.normal(1.5, 0.5, n)
    short =rng.choice(np.arange(len(names), n), 80, replace=False)
    log_t90[short] = rng.normal(-0.4, 0.3, short.size)
    idx = {g: i for i, g in enumerate(grbs)}
    m = [idx[g] for g in re_.CONSENSUS]
    log_counts[m] = np.quantile(log_counts, 0.93) + rng.normal(0, 0.15, len(m))
    log_t90[m] = rng.uniform(np.log10(50), np.log10(110), len(m))
    c = [idx[g] for g in re_.SUPERNOVA]
    log_counts[c] = rng.normal(0.6, 0.6, len(c))
    log_t90[c] = rng.uniform(np.log10(6), np.log10(500), len(c))
    t90 = 10 ** log_t90
    rank_mask = t90 > 2.0
    anchor_idx = np.array(sorted(idx[g] for g in names))
    return grbs, log_counts, t90, rank_mask, anchor_idx, m


def synthetic_hardness(rng, n, merger_idx):
    """log10 hardness, independent of brightness and T90; merger anchors are harder."""
    log_hard = rng.normal(0.0, 0.25, n)
    log_hard[merger_idx] = np.quantile(log_hard, 0.95) + rng.normal(0, 0.05, len(merger_idx))
    return log_hard


def standardized(X):
    return (X - X.mean(0)) / X.std(0)


def run_representation_nulls(H, kind, grbs, log_counts, t90, rank_mask, anchor_idx, name="syn"):
    S = re_.sim_matrix(H, kind)
    rows = re_.representation_nulls(name, S, grbs, rank_mask, t90, log_counts, anchor_idx)
    rows_t90m = re_.t90_matched_test(name, S, grbs, rank_mask, t90, anchor_idx)
    out = {r["test"]: r for r in rows + rows_t90m}
    return out


def test_helpers(grbs, log_counts, t90, rank_mask):
    H = RNG.normal(size=(len(grbs), 8))
    q = [0, 1, 2]
    s = re_.cosine_scores(H, q)
    S = re_.sim_matrix(H, "cosine")
    assert np.allclose(S[:, q].mean(1), s), "sim_matrix cosine != cosine_scores"
    Se = re_.sim_matrix(H, "euclid")
    assert np.allclose(Se[:, q].mean(1), re_.euclid_scores(H, q), atol=1e-6), "euclid mismatch"
    targets = np.array([3, 10, 50, 400])
    a = re_.pct_many(s, rank_mask, q, targets)
    b = [re_.percentile_rank(s, rank_mask, q, t) for t in targets]
    assert np.allclose(a, b), "pct_many != percentile_rank"
    dec = re_.brightness_deciles(log_counts, rank_mask)
    counts = np.bincount(dec[rank_mask], minlength=10)
    assert counts.min() >= rank_mask.sum() // 10 - 1 and counts.max() <= rank_mask.sum() // 10 + 2, counts
    print("1. helpers: ok")


def test_brightness_only(grbs, log_counts, t90, rank_mask, anchor_idx):
    H = standardized(np.column_stack([log_counts, np.log10(t90)]))
    r = run_representation_nulls(H, "euclid", grbs, log_counts, t90, rank_mask, anchor_idx)
    stat = r["null_brightness_t90"]["frac_pairs_consensus_ranks_higher"]
    p_rand = r["null_random"]["p_value"]
    p_prim = r["null_brightness_t90"]["p_value"]
    print(f"2. brightness+duration only: statistic {stat:.3f}; p random null {p_rand:.4f}; "
          f"p primary null {p_prim:.4f}")
    assert stat > 0.7, "synthetic set-up failed: brightness should separate mergers here"
    assert p_rand < 0.05, "unmatched null should be passed by a brightness-only representation"
    assert p_prim >= 0.05, "PRIMARY NULL PASSED BY A BRIGHTNESS-ONLY REPRESENTATION"


def test_real_signal(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx):
    n = len(grbs)
    hidden = np.zeros(n, bool)
    pool = np.setdiff1d(np.flatnonzero(rank_mask), anchor_idx)
    hidden[RNG.choice(pool, 40, replace=False)] = True  # 40 unlabeled bursts of the same class
    hidden[merger_idx] = True
    H = RNG.normal(size=(n, 16))
    H[hidden, 0] += 3.0
    r = run_representation_nulls(H, "cosine", grbs, log_counts, t90, rank_mask, anchor_idx)
    p_prim = r["null_brightness_t90"]["p_value"]
    stat = r["null_brightness_t90"]["frac_pairs_consensus_ranks_higher"]
    print(f"3. hidden class independent of brightness: statistic {stat:.3f}; "
          f"p primary null {p_prim:.4f}")
    assert p_prim < 0.05, "a real brightness-independent signal failed the primary null"


def test_calibration(grbs, log_counts, t90, rank_mask, anchor_idx, n_rep=20):
    ps = []
    for k in range(n_rep):
        H = np.random.default_rng(1000 + k).normal(size=(len(grbs), 16))
        r = run_representation_nulls(H, "cosine", grbs, log_counts, t90, rank_mask, anchor_idx)
        ps.append(r["null_brightness_t90"]["p_value"])
    ps = np.array(ps)
    n_small = int((ps < 0.05).sum())
    print(f"4. calibration, {n_rep} noise representations: p < 0.05 in {n_small}; "
          f"median p {np.median(ps):.3f}")
    # Binomial(20, 0.05): P(X >= 4) = 0.016. A failure here means the null is anti-conservative.
    assert n_small <= 3, "primary null rejects too often on noise"


def test_verdict():
    rows = []
    for rep, stat, p in [("encoder_seed0", 0.8, 0.01), ("encoder_seed1", 0.75, 0.02),
                         ("encoder_seed2", 0.7, 0.04), ("t90_hardness", 0.6, 0.3),
                         ("t90_hardness_counts", 0.65, 0.2)]:
        rows.append({"representation": rep, "test": "null_brightness_t90",
                     "frac_pairs_consensus_ranks_higher": stat, "p_value": p})
    v = re_.representation_verdict(pd.DataFrame(rows)).set_index("representation")
    assert bool(v.loc["encoder_all_seeds", "encoder_better_than_t90_baselines"])
    rows[2]["p_value"] = 0.06  # one seed fails -> encoder not called better
    v = re_.representation_verdict(pd.DataFrame(rows)).set_index("representation")
    assert not bool(v.loc["encoder_all_seeds", "encoder_better_than_t90_baselines"])
    rows[2]["p_value"] = 0.01; rows[2]["frac_pairs_consensus_ranks_higher"] = 0.6
    v = re_.representation_verdict(pd.DataFrame(rows)).set_index("representation")
    assert not bool(v.loc["encoder_all_seeds", "encoder_better_than_t90_baselines"]), \
        "statistic below a baseline must not count as better"
    print("5. representation_verdict reading rule: ok")


def test_figure():
    reps = ["encoder_seed0", "fourier", "t90_hardness", "t90_hardness_counts"]
    rng = np.random.default_rng(0)
    rows, nulls = [], {}
    for rep in reps:
        for kind in ("brightness_t90", "brightness_decile"):
            nulls[(rep, kind)] = rng.beta(5, 5, 1000)
            rows.append({"representation": rep, "test": f"null_{kind}",
                         "frac_pairs_consensus_ranks_higher": 0.7, "p_value": 0.123})
    for rep in reps:
        nulls[(rep, "brightness_t90_hardness")] = rng.beta(5, 5, 1000)
        rows.append({"representation": rep, "test": "null_brightness_t90_hardness",
                     "frac_pairs_consensus_ranks_higher": 0.7, "p_value": 0.123})
    fig, data = re_.fig_representation_nulls(pd.DataFrame(rows), nulls)
    check_figure(fig)
    assert len(data["q50"]) == 3 * len(reps)
    print("6. D16 figure renders and meets the AAS minimums: ok")


def test_hardness_null(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx, n_seed=10):
    """A representation dominated by hardness (plus brightness and T90 at unit weight), with
    harder merger anchors, over n_seed hardness draws: the D16 brightness-and-T90 null is
    passed in most draws (set-up check). The D17(d) hardness-matched null should be passed in
    about 5 % or fewer; it is not (reported), hence D21."""
    p_prim, p_hard, extras = [], [], {}
    for k in range(n_seed):
        log_hard = synthetic_hardness(np.random.default_rng(70 + k), len(grbs), merger_idx)
        H = standardized(np.column_stack([log_counts, np.log10(t90), log_hard]))
        H[:, 2] *= 6.0
        S = re_.sim_matrix(H, "euclid")
        ex = {} if k else extras
        rows = {r["test"]: r for r in re_.representation_nulls("hard", S, grbs, rank_mask, t90, log_counts,
                                              anchor_idx, log_hard=log_hard, extras=ex,
                                              hardness_null=True)}
        p_prim.append(rows["null_brightness_t90"]["p_value"])
        p_hard.append(rows["null_brightness_t90_hardness"]["p_value"])
    n_prim = int((np.array(p_prim) < 0.05).sum()); n_hard = int((np.array(p_hard) < 0.05).sum())
    print(f"7. hardness-dominated representation, {n_seed} draws: p < 0.05 in {n_prim} (D16 "
          f"primary null), {n_hard} (D17(d) hardness-matched null)")
    assert n_prim >= n_seed - 2, "set-up failed: hardness should pass the brightness+T90 null"
    # The merger anchors sit in the bright, hard corner, so the nearest bursts are on average
    # fainter and softer; a representation that amplifies hardness passes this null in 6 of 10
    # draws at k = 50 and 4 of 10 at k = 20 (D19). So D21 drops D17(d) for representations;
    # it is computed here only to document that (hardness_null=True).
    print(f"   D17(d) fails the D19 leak check for representations ({n_hard}/{n_seed}); "
          "not run in the evaluation (D21)")
    ex2 = {}
    rows2 = {r["test"]: r for r in re_.representation_nulls("hard", S, grbs, rank_mask, t90, log_counts,
                                             anchor_idx, log_hard=log_hard, extras=ex2)}
    assert "null_brightness_t90_hardness" not in rows2, "D21: hardness null must be off by default"
    bal = pd.DataFrame(extras["balance"])
    assert len(bal) == 3 * len(re_.CONSENSUS) and bal.notna().all().all(), "balance rows incomplete"
    print("   D17(c) balance, median over anchors of median |d log10 counts|: "
          + ", ".join(f"{k} {v:.3f}" for k, v in
                      bal.groupby("null").median_abs_d_log10_norm_counts.median().items()))


def test_bootstrap(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx):
    idx = {g: i for i, g in enumerate(grbs)}
    A = [idx[g] for g in re_.CONSENSUS]
    C = [idx[g] for g in re_.SUPERNOVA]
    hc = {}
    Hn = np.random.default_rng(5).normal(size=(len(grbs), 16))
    hc["noise"] = re_.loo(re_.sim_matrix(Hn, "cosine"), A, C, rank_mask)
    hc["noise_copy"] = hc["noise"]
    for delta in (3.0, 8.0):
        Hs = np.random.default_rng(6).normal(size=(len(grbs), 16))
        Hs[merger_idx, 0] += delta
        hc[f"signal{delta:g}"] = re_.loo(re_.sim_matrix(Hs, "cosine"), A, C, rank_mask)
    b = pd.DataFrame(re_.anchor_bootstrap(hc, ["noise", "signal3", "signal8"], ["noise_copy"],
                                          n_boot=500)).set_index("representation")
    same = b.loc["noise"]
    print(f"8. bootstrap: identical representations {same.ci95_low:.3f}..{same.ci95_high:.3f}")
    for r in ("signal3", "signal8"):
        x = b.loc[r]
        print(f"   {r} minus noise: {x.difference:.3f} [{x.ci95_low:.3f}, {x.ci95_high:.3f}]")
    assert same.ci95_low == 0 and same.ci95_high == 0
    assert b.loc["signal8"].ci95_low > 0, "strong real signal not above noise in the bootstrap"
    # signal3 (difference about 0.3) gives an interval that reaches 0: with 5 anchors only
    # large differences between representations are resolved (reported, not asserted).


def test_euclid():
    H = np.random.default_rng(9).normal(size=(300, 40))
    q = [1, 7, 50]
    direct = -np.linalg.norm(H[:, None, :] - H[q][None], axis=2).mean(1)
    assert np.allclose(re_.euclid_scores(H, q), direct, rtol=1e-10, atol=1e-10)
    print("9. euclid_scores equals the direct formula: ok")


def main():
    t0 = time.time()
    grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx = synthetic_sample(RNG)
    test_helpers(grbs, log_counts, t90, rank_mask)
    test_brightness_only(grbs, log_counts, t90, rank_mask, anchor_idx)
    test_real_signal(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx)
    test_calibration(grbs, log_counts, t90, rank_mask, anchor_idx)
    test_verdict()
    test_figure()
    test_hardness_null(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx)
    test_bootstrap(grbs, log_counts, t90, rank_mask, anchor_idx, merger_idx)
    test_euclid()
    print(f"all D16 tests passed ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
