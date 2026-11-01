"""Baseline: reproduce Jespersen et al. 2020 (ApJL 896, L20) on our preprocessed BAT sample.

Method (Jespersen et al. 2020, Sec. 2.2-2.3; Fourier step as implemented in ClassiPyGRB,
Garcia-Cifuentes et al. 2023, https://github.com/KenethGarcia/ClassiPyGRB, _swift.py):
1. Sample: bursts kept after D7 (data/processed/bat_t100_meta.csv without flags).
2. Each burst: counts per 64 ms bin in the catalog T100 window, four bands (D3), divided by the
   total counts over all bands (D4).
3. Zero-pad every band to the length of the longest window in the sample.
4. Concatenate the four bands (band-major, 15-25 keV first) and take one discrete Fourier
   transform of the concatenated vector. Feature = |FFT| / n for the first n // 2 frequencies.
5. t-SNE (scikit-learn, exact method): perplexity 30 (Jespersen et al. 2020), early
   exaggeration 12 for 250 iterations then 750 more, learning rate 200, random Gaussian
   initialization (Garcia-Cifuentes et al. 2023, Sec. 2). Seeds 0-4 (project rule).
Differences from the original work (stated, not hidden):
   - Our light curves are the Swift archive pipeline products (D1); theirs are the BAT GRB
     Catalog products. For GRB 211211A these agree to a median 0.08 sigma per bin.
   - ClassiPyGRB by default also includes the summed 15-350 keV band; we use four bands
     as described in the Jespersen et al. text.
   - Our sample runs to GRB 250605A; theirs to GRB 190727B.

Evaluation, fixed before the run:
   Labels: Jespersen et al. 2020 Table 1 (VizieR J/ApJ/896/L20), type S or L; "Discarded" and
   bursts not in their table are unlabeled.
   For each labeled burst, take the k = 15 nearest other labeled bursts and check whether the
   majority has the burst's own label. Report the agreement fraction separately for S and L,
   (a) on each 2D t-SNE map and (b) in the full Fourier feature space (Euclidean distance).
   The 2D-map numbers only test whether the map reproduces their figure; per the project
   rules, ranking will never use 2D map distances.
   Also report, for each anchor, its Jespersen label and its neighbor-majority label.

Outputs: results/baseline_jespersen_tsne.{pdf,png,json} and _data.csv (embeddings for all
seeds, labels, T90), plus a printed summary.
Usage: .venv/bin/python src/baseline_jespersen.py [--seeds 0 1 2 3 4]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors

from plotstyle import DOUBLE_COLUMN_IN, OKABE_ITO, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
JESPERSEN = ROOT / "data" / "raw" / "catalogs" / "jespersen2020" / "table1_vizier_20261031.tsv"
ANCHORS = ROOT / "anchors" / "anchors.csv"
K = 15
TSNE_KW = dict(n_components=2, perplexity=30.0, early_exaggeration=12.0, learning_rate=200.0,
               max_iter=1000, init="random", method="exact")


def load_sample():
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str, "obsid": str})
    z = np.load(PROC / "bat_t100.npz")
    flags = [c for c in meta.columns if c.startswith("flag_")]
    keep = ~meta[flags].any(axis=1).to_numpy()
    off = z["offsets"]
    C = z["counts"]  # read once: each z[...] access decompresses the whole array
    lcs = [C[off[i]:off[i + 1]].astype(np.float64) for i in np.flatnonzero(keep)]
    return meta[keep].reset_index(drop=True), lcs


def fourier_features(lcs):
    L = max(len(c) for c in lcs)
    n = 4 * L
    X = np.empty((len(lcs), n // 2), dtype=np.float32)
    for i, c in enumerate(lcs):
        norm = c.sum()
        padded = np.zeros((L, 4))
        padded[: len(c)] = c / norm
        v = padded.reshape(-1, order="F")  # band-major concatenation
        X[i] = (np.abs(np.fft.rfft(v)) / n)[: n // 2]
    return X, L


def jespersen_labels(grbs, grbs_batcat):
    """J20 label by Swift GRB table name, falling back to the BAT GRB Catalog name
    (J20 used catalog names, e.g. 090529A where the Swift table has 090529)."""
    t = pd.read_csv(JESPERSEN, sep="\t", comment="#", dtype=str)
    t = t[t.recno.str.strip().str.isdigit()]
    lab = dict(zip(t.GRB.str.strip(), t.Type.str.strip()))
    return np.array([lab.get(g, lab.get(c, "")) for g, c in zip(grbs, grbs_batcat)])


def knn_agreement(Z, labels, k=K):
    """Labeled points: fraction whose k nearest other labeled points have a majority of the same
    label. Also returns the neighbor-majority label of every point (labeled or not), using its
    k nearest labeled points (excluding itself)."""
    lab_idx = np.flatnonzero(np.isin(labels, ["S", "L"]))
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Z[lab_idx])
    _, ind = nn.kneighbors(Z)
    is_self = lab_idx[ind] == np.arange(len(Z))[:, None]
    neigh_idx = np.array([row[~m][:k] for row, m in zip(ind, is_self)])
    neigh = labels[lab_idx][neigh_idx]
    maj = np.where((neigh == "S").sum(1) > k / 2, "S", "L")
    own = labels
    out = {c: float((maj[own == c] == c).mean()) for c in ("S", "L")}
    return out, dict(enumerate(maj))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = ap.parse_args()

    meta, lcs = load_sample()
    X, L = fourier_features(lcs)
    labels = jespersen_labels(meta.grb, meta.grb_batcat)
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    print(f"sample {len(meta)} bursts; pad length {L} bins ({L * 0.064:.1f} s); features {X.shape[1]}")
    print(f"Jespersen labels in sample: S {np.sum(labels == 'S')}, L {np.sum(labels == 'L')}, "
          f"Discarded {np.sum(labels == 'Discarded')}, not in their table {np.sum(labels == '')}")

    feat_agree, feat_maj = knn_agreement(X, labels)
    print(f"feature space, k={K} neighbor agreement: S {feat_agree['S']:.3f}, L {feat_agree['L']:.3f}")

    embeds, map_agree = {}, {}
    for s in args.seeds:
        t0 = time.time()
        Z = TSNE(random_state=s, **TSNE_KW).fit_transform(X)
        embeds[s] = Z
        map_agree[s], _ = knn_agreement(Z, labels)
        print(f"seed {s}: t-SNE {time.time() - t0:.0f} s; map neighbor agreement "
              f"S {map_agree[s]['S']:.3f}, L {map_agree[s]['L']:.3f}")

    anchors = pd.read_csv(ANCHORS, dtype=str)
    print("\nanchors: Jespersen label | feature-space neighbor majority")
    rows = []
    for r in anchors.itertuples():
        idx = np.flatnonzero(meta.grb.to_numpy() == r.grb)
        if len(idx) == 0:
            continue
        i = idx[0]
        rows.append((r.grb, r.role, labels[i] or "-", feat_maj.get(i, "-")))
        print(f"  {r.grb:8s} {r.role:16s} {labels[i] or '-':10s} {feat_maj.get(i, '-')}")

    # Figure: seed 0 map colored by log10 T90 (left) and by Jespersen label (right).
    s0 = args.seeds[0]
    Z = embeds[s0]
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_IN, 3.3))
    sc = axes[0].scatter(Z[:, 0], Z[:, 1], c=np.log10(t90), s=3, cmap="viridis", lw=0)
    cb = fig.colorbar(sc, ax=axes[0], pad=0.01)
    cb.set_label(r"$\log_{10}(T_{90}/\mathrm{s})$")
    styles = {"L": (OKABE_ITO["sky_blue"], "o", 3), "S": (OKABE_ITO["vermillion"], "^", 7),
              "Discarded": ("0.5", "x", 6), "": ("0.75", ".", 3)}
    names = {"L": "type-L", "S": "type-S", "Discarded": "discarded by J20",
             "": "not in J20"}
    for lab in ("", "Discarded", "L", "S"):
        sel = labels == lab
        c, mk, sz = styles[lab]
        axes[1].scatter(Z[sel, 0], Z[sel, 1], s=sz, c=c, marker=mk, lw=0.4 if mk == "x" else 0,
                        label=f"{names[lab]} ({sel.sum()})")
    axes[1].legend(loc="lower left", fontsize=6, markerscale=1.5, handletextpad=0.2)
    for ax, letter in zip(axes, "ab"):
        ax.set_xticks([]); ax.set_yticks([])
        ax.minorticks_off()
        ax.text(0.02, 0.97, f"({letter})", transform=ax.transAxes, va="top")
    fig.subplots_adjust(wspace=0.08)

    caption = (
        f"t-SNE map (seed {s0}) of the {len(meta)} Swift/BAT bursts after quality cuts, "
        "reproducing the method of Jespersen et al. (2020): catalog T100 windows, four bands, "
        "normalized by total counts, zero-padded, concatenated, and Fourier amplitudes "
        f"({X.shape[1]} features). Perplexity 30. Axes have no physical meaning. (a) Color: "
        "BAT GRB Catalog T90. (b) Jespersen et al. (2020) Table 1 classification "
        "(J20; marker shape and color). Neighbor agreement with J20 labels (k = 15): "
        + "; ".join(f"seed {s}: S {map_agree[s]['S']:.2f}, L {map_agree[s]['L']:.2f}" for s in args.seeds)
        + f". In the full Fourier feature space: S {feat_agree['S']:.2f}, L {feat_agree['L']:.2f}."
    )
    data = {"t90_s": t90, "label_j20_code": np.select([labels == "S", labels == "L",
                                                       labels == "Discarded"], [1, 0, 2], -1)}
    for s, Zs in embeds.items():
        data[f"x_seed{s}"], data[f"y_seed{s}"] = Zs[:, 0], Zs[:, 1]
    save_figure(fig, "baseline_jespersen_tsne", caption,
                inputs=[PROC / "bat_t100.npz", PROC / "bat_t100_meta.csv", JESPERSEN, ANCHORS],
                script=__file__,
                parameters={"tsne": TSNE_KW, "seeds": args.seeds, "k_neighbors": K,
                            "pad_length_bins": int(L), "n_features": int(X.shape[1]),
                            "n_bursts": int(len(meta)),
                            "agreement_feature_space": feat_agree,
                            "agreement_map": {str(s): v for s, v in map_agree.items()},
                            "anchors": [dict(zip(["grb", "role", "j20_label", "feature_knn_majority"], r)) for r in rows]},
                data=data,
                notes=["label_j20_code: 1 = type-S, 0 = type-L, 2 = discarded by J20, -1 = not in J20.",
                       "Row order matches the unflagged rows of data/processed/bat_t100_meta.csv.",
                       "2D map distances are for this reproduction check only, never for ranking."])


if __name__ == "__main__":
    main()
