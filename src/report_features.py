"""Descriptive companions to the D18 run (no new test): intervals, balance, figure.

Reads data/processed/features.csv and results/tables/feature_tests.csv (written by
`evaluate_features.py --run`) and adds what the project rules ask to be reported with every result:
- AUC bootstrap intervals over anchors (5 consensus merger anchors and 17 supernova anchors
  resampled with replacement, 10,000 times; percentile intervals), for F1, F1_150 and F2;
- matching balance of the primary null (pool minus anchor, per anchor, in log10 norm_counts,
  log10 T90 and log10 hardness; D17(c));
- the share of bursts without a detected tail (F1 = F2 = 0 there) per group;
- a figure of the feature values and of each null distribution with the observed AUC.
The null draws are recomputed with the run's seed and checked against feature_tests.csv.

Usage: .venv/bin/python src/report_features.py
Output: results/tables/feature_tests_summary.json, results/figures/main_test_result.{pdf,png,json} and _data.csv.
"""
import json

import numpy as np
import pandas as pd

import plotstyle as ps
import rank_evaluate as re_
from evaluate_features import DIRECTION, FEATURES, TABLES, auc, null_draws, sample_context

N_BOOT = 10000
BOOT_SEED = 7
SHOW = ["F1", "F2"]  # figure panels: primary feature and the secondary with p_holm < 0.05


def main():
    ctx = sample_context()
    feat = pd.read_csv(FEATURES, dtype={"grb": str}).set_index("grb")
    assert list(feat.index) == list(ctx["grbs"])
    ev = pd.read_csv(TABLES / "feature_tests.csv")
    A, C = np.asarray(ctx["A"]), np.asarray(ctx["C"])
    pools = re_.matched_pools(list(A), ctx["eligible"], ctx["log_counts"], ctx["t90"],
                              ctx["rank_mask"], k=re_.K_NULL)["brightness_t90"]
    rng = np.random.default_rng(BOOT_SEED)
    out = {"n_merger": len(A), "n_supernova": len(C), "n_boot": N_BOOT, "boot_seed": BOOT_SEED,
           "features": {}}
    nulls = {}
    for name in ["F1", "F1_150", "F2"]:
        f = feat[name].to_numpy(float)
        d = "less" if DIRECTION[name] == "less" else "greater"
        obs = auc(f[A], f[C], d)
        row = ev[(ev.feature == name) & (ev.positives == "consensus") & (ev.null == "brightness_t90")].iloc[0]
        assert np.isclose(obs, row.auc, atol=1e-4), (name, obs, row.auc)
        null = null_draws(f, pools, list(C), DIRECTION[name])
        assert np.isclose(null.mean(), row.null_mean, atol=1e-4), (name, null.mean(), row.null_mean)
        nulls[name] = null
        boot = np.array([auc(f[rng.choice(A, len(A))], f[rng.choice(C, len(C))], d) for _ in range(N_BOOT)])
        out["features"][name] = {
            "auc": round(float(obs), 4), "p_value": float(row.p_value),
            "p_holm_secondary": None if pd.isna(row.p_holm_secondary) else float(row.p_holm_secondary),
            "null_mean": round(float(null.mean()), 4), "null_p95": round(float(np.percentile(null, 95)), 4),
            "auc_boot_p16_p84": [round(float(x), 4) for x in np.percentile(boot, [16, 84])],
            "auc_boot_p2.5_p97.5": [round(float(x), 4) for x in np.percentile(boot, [2.5, 97.5])],
            "median_merger": round(float(np.median(f[A])), 4),
            "median_supernova": round(float(np.median(f[C])), 4)}
    nt = feat.no_tail.to_numpy()
    rank = np.flatnonzero(ctx["rank_mask"])
    out["no_tail"] = {"merger": int(nt[A].sum()), "supernova": int(nt[C].sum()),
                      "ranking_set": int(nt[rank].sum()), "ranking_set_n": int(len(rank))}
    bal = []
    lt = np.log10(ctx["t90"])
    for a, pool in zip(A, pools):
        r = {"anchor": ctx["grbs"][a]}
        for var, x in (("log10_norm_counts", ctx["log_counts"]), ("log10_t90", lt),
                       ("log10_hardness", ctx["log_hard"])):
            r[f"median_signed_d_{var}"] = round(float(np.median(x[pool] - x[a])), 3)
            r[f"median_abs_d_{var}"] = round(float(np.median(np.abs(x[pool] - x[a]))), 3)
        bal.append(r)
    out["balance_primary_null"] = bal
    (TABLES / "feature_tests_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "balance_primary_null"}, indent=1))
    print(pd.DataFrame(bal).to_string(index=False))

    # figure: values (left) and null distributions (right) for F1 (top) and F2 (bottom)
    ps.apply_style()
    fig, axes = ps.plt.subplots(2, 2, figsize=(ps.DOUBLE_COLUMN_IN, 4.4), layout="constrained")
    labels = {"F1": r"$F_1$, hardness contrast (dex)", "F2": r"$F_2$, tail fraction of counts"}
    jit = np.random.default_rng(3)
    letters = iter("abcd")
    for row_ax, name in zip(axes, SHOW):
        f = feat[name].to_numpy(float)
        ax = row_ax[0]
        for x0, idx, role in ((0, A, "merger_long"), (1, C, "collapsar_sn")):
            col, mk, lab = ps.ROLE_STYLE[role]
            ax.plot(x0 + jit.uniform(-0.12, 0.12, len(idx)), f[idx], ls="none", marker=mk, ms=6 if mk == "*" else 4.5,
                    mfc=col, mec="k", mew=0.5, label=f"{lab} ({len(idx)})")
        ax.set_xticks([0, 1], ["Merger anchors", "Supernova anchors"])
        ax.set_xlim(-0.5, 1.5)
        ax.set_ylabel(labels[name])
        ps.panel_label(ax, f"({next(letters)})")
        ax = row_ax[1]
        r = out["features"][name]
        ax.hist(nulls[name], bins=np.linspace(0, 1, 35), color="0.75", edgecolor="0.4", lw=0.5,
                label=f"null, {len(nulls[name])} draws")
        ax.axvline(r["auc"], color=ps.ROLE_STYLE["merger_long"][0], lw=1.5, label=f"observed AUC {r['auc']:.3f}")
        lo, hi = r["auc_boot_p16_p84"]
        ax.axvspan(lo, hi, color=ps.ROLE_STYLE["merger_long"][0], alpha=0.15, lw=0,
                   label="bootstrap 16th-84th percentile")
        ax.set_xlabel("AUC (merger vs supernova anchors)")
        ax.set_ylabel("Null draws")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.55 * np.histogram(nulls[name], bins=np.linspace(0, 1, 35))[0].max())
        ax.legend(**({"loc": "upper right"} if r["auc"] < 0.5 else {"loc": "upper left", "bbox_to_anchor": (0.08, 1.0)}),
                  fontsize=6.5, frameon=False)  # keep the legend off the observed line
        ps.panel_label(ax, f"({next(letters)})")
    axes[0][0].legend(loc="lower left", fontsize=6.5, frameon=False)
    f1, f2 = out["features"]["F1"], out["features"]["F2"]
    caption = (
        "Result of the pre-registered primary test (D18) and its secondary tail fraction. (a) Spike-to-"
        "tail hardness contrast F1 (log10 of 50-350 keV over 15-50 keV counts, spike minus tail) of the "
        f"{len(A)} consensus merger anchors and {len(C)} supernova anchors; points spread horizontally "
        f"at random for visibility; bursts without a detected tail have F1 = 0 ({out['no_tail']['merger']} "
        f"merger, {out['no_tail']['supernova']} supernova anchors). (b) AUC of merger against supernova "
        f"anchors (observed {f1['auc']:.3f}, line) and its null distribution: each merger anchor replaced "
        f"by one of its {re_.K_NULL} nearest bursts in brightness and T90 (D19), {len(nulls['F1'])} draws "
        f"(histogram); one-sided p = {f1['p_value']:.3f}, not detected at 0.05. Shading: 16th-84th "
        f"percentile of the AUC over {N_BOOT} bootstrap resamples of the anchors. (c, d) Same for the "
        f"tail fraction F2 (secondary, two-sided p = {f2['p_value']:.3f}, Holm-corrected over three "
        f"secondary features p = {f2['p_holm_secondary']:.3f}). Five merger anchors."
    )
    ps.save_figure(fig, "main_test_result", caption,
                   inputs=[FEATURES, TABLES / "feature_tests.csv", re_.ANCHORS_CSV],
                   script=__file__,
                   parameters={"report": out},
                   data={f"null_auc_{n}": nulls[n] for n in SHOW},
                   notes=["Bootstrap intervals are descriptive; the test is the matched null (D18, D19)."])


if __name__ == "__main__":
    main()
