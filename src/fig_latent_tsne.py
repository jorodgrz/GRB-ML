"""Figure: t-SNE maps of the encoder representation h (src/encoder.py), for visual inspection only.

Per the project rules, ranking and evaluation use the 64-d h directly (src/rank_evaluate.py),
never distances on these maps.

Method:
1. h for every training burst (D8) from data/processed/encoder/embeddings_seed<E>.npz.
2. Each h divided by its l2 norm, so Euclidean distance on the map input is a monotone function
   of the cosine similarity used for ranking (D11).
3. t-SNE with the same settings as the Jespersen et al. (2020) baseline
   (src/baseline_jespersen.py, TSNE_KW): perplexity 30, exact method, random init.
   t-SNE seeds 0-2 for each encoder seed (project rule: several seeds).
4. Neighbor agreement with Jespersen et al. (2020) S/L labels (k = 15), in the 64-d space and on
   each map, computed as in the baseline so the numbers are directly comparable.

Outputs: results/latent_tsne.{pdf,png,json} + _data.csv (all map coordinates).
Usage: .venv/bin/python src/fig_latent_tsne.py [--encoder-seeds 0 1] [--tsne-seeds 0 1 2]
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE

from baseline_jespersen import ANCHORS, JESPERSEN, TSNE_KW, jespersen_labels, knn_agreement, load_sample
from plotstyle import DOUBLE_COLUMN_IN, OKABE_ITO, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
ENC = ROOT / "data" / "processed" / "encoder"
ANCHOR_STYLE = {  # role: (color, marker, legend text)
    "merger_long": (OKABE_ITO["vermillion"], "*", "merger_long anchor"),
    "merger_long_disputed": (OKABE_ITO["yellow"], "P", "merger_long_disputed anchor"),
    "merger_short_kn": (OKABE_ITO["orange"], "^", "merger_short_kn anchor"),
    "merger_short_kn_candidate": (OKABE_ITO["blue"], "v", "merger_short_kn_candidate anchor"),
    "collapsar_sn": (OKABE_ITO["bluish_green"], "s", "collapsar_sn anchor"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder-seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--tsne-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()

    meta, _ = load_sample()
    grbs = meta.grb.to_numpy()
    t90 = pd.to_numeric(meta.t90_batcat_s, errors="coerce").to_numpy()
    labels = jespersen_labels(meta.grb, meta.grb_batcat)
    anchors = pd.read_csv(ANCHORS, dtype=str)
    anchors = anchors[anchors.role.isin(ANCHOR_STYLE) & anchors.grb.isin(set(grbs))]
    anchors = anchors.assign(order=anchors.role.map(list(ANCHOR_STYLE).index)).sort_values(
        ["order", "grb"], kind="stable")
    number = {g: k + 1 for k, g in enumerate(anchors.grb)}  # anchor numbers shown on the maps
    idx = {g: i for i, g in enumerate(grbs)}

    maps, feat_agree, map_agree = {}, {}, {}
    for e in args.encoder_seeds:
        z = np.load(ENC / f"embeddings_seed{e}.npz", allow_pickle=True)
        assert list(z["grb"]) == list(grbs), "embedding order differs from sample order"
        H = z["h"].astype(np.float64)
        Hn = H / np.linalg.norm(H, axis=1, keepdims=True)
        feat_agree[e], _ = knn_agreement(Hn, labels)
        print(f"encoder seed {e}: 64-d neighbor agreement S {feat_agree[e]['S']:.3f}, "
              f"L {feat_agree[e]['L']:.3f}")
        for s in args.tsne_seeds:
            t0 = time.time()
            Z = TSNE(random_state=s, **TSNE_KW).fit_transform(Hn)
            maps[(e, s)] = Z
            map_agree[(e, s)], _ = knn_agreement(Z, labels)
            print(f"  t-SNE seed {s}: {time.time() - t0:.0f} s; map agreement "
                  f"S {map_agree[(e, s)]['S']:.3f}, L {map_agree[(e, s)]['L']:.3f}", flush=True)

    # Figure: one row per encoder seed (t-SNE seed = first); (left) log T90, (right) J20 label.
    s0 = args.tsne_seeds[0]
    apply_style()
    nrow = len(args.encoder_seeds)
    fig, axes = plt.subplots(nrow, 2, figsize=(DOUBLE_COLUMN_IN, 3.2 * nrow + 0.6), squeeze=False)
    lab_style = {"L": (OKABE_ITO["sky_blue"], "o", 3), "S": (OKABE_ITO["reddish_purple"], "o", 5),
                 "Discarded": ("0.55", "x", 6), "": ("0.8", ".", 3)}
    lab_name = {"L": "J20 type-L", "S": "J20 type-S", "Discarded": "discarded by J20",
                "": "not in J20"}
    letters = iter("abcdefgh")
    for r, e in enumerate(args.encoder_seeds):
        Z = maps[(e, s0)]
        ax = axes[r, 0]
        sc = ax.scatter(Z[:, 0], Z[:, 1], c=np.log10(t90), s=3, cmap="viridis", lw=0)
        cb = fig.colorbar(sc, ax=ax, pad=0.01)
        cb.set_label(r"$\log_{10}(T_{90}/\mathrm{s})$")
        ax = axes[r, 1]
        for lab in ("", "Discarded", "L", "S"):
            sel = labels == lab
            c, mk, sz = lab_style[lab]
            ax.scatter(Z[sel, 0], Z[sel, 1], s=sz, c=c, marker=mk, lw=0.4 if mk == "x" else 0,
                       label=f"{lab_name[lab]} ({sel.sum()})")
        for ax in axes[r]:
            for role, (c, mk, txt) in ANCHOR_STYLE.items():
                sub = anchors[anchors.role == role]
                pts = np.array([Z[idx[g]] for g in sub.grb])
                ax.scatter(pts[:, 0], pts[:, 1], s=45 if mk == "*" else 22, marker=mk,
                           facecolor=c, edgecolor="k", lw=0.5, zorder=5,
                           label=f"{txt} ({len(sub)})")
                for g, p in zip(sub.grb, pts):
                    ax.annotate(str(number[g]), p, xytext=(3, 2), textcoords="offset points",
                                fontsize=5.5, zorder=6)
            ax.set_xticks([]); ax.set_yticks([]); ax.minorticks_off()
            ax.text(0.02, 0.97, f"({next(letters)}) encoder seed {e}", transform=ax.transAxes,
                    va="top", fontsize=7)
    handles, labs = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=3, fontsize=6, markerscale=1.2,
               handletextpad=0.2, columnspacing=1.0, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(wspace=0.08, hspace=0.06, bottom=0.11)

    agree_txt = "; ".join(
        f"encoder seed {e}: 64-d S {feat_agree[e]['S']:.2f}, L {feat_agree[e]['L']:.2f}, maps S "
        + "/".join(f"{map_agree[(e, s)]['S']:.2f}" for s in args.tsne_seeds) + ", L "
        + "/".join(f"{map_agree[(e, s)]['L']:.2f}" for s in args.tsne_seeds)
        for e in args.encoder_seeds)
    caption = (
        f"t-SNE maps (t-SNE seed {s0}) of the 64-dimensional contrastive encoder representation "
        f"of the {len(meta)} Swift/BAT training bursts, one row per independently trained "
        "encoder. Representations are l2-normalized before t-SNE (perplexity 30, same settings "
        "as the Jespersen et al. 2020 baseline). Axes have no physical meaning; ranking uses "
        "the 64-d representation, not these maps. Left: color is BAT GRB Catalog T90. Right: "
        "Jespersen et al. (2020) Table 1 classification. Large markers: anchors (anchors/anchors.csv; "
        "no anchor was used in training; anchor roles from decision D12), numbered: "
        + ", ".join(f"{number[g]} = {g}" for g in anchors.grb) + ". Neighbor agreement with J20 labels (k = 15) for t-SNE seeds "
        f"{'/'.join(map(str, args.tsne_seeds))}: {agree_txt}. Encoder seed 2 not shown: its "
        "training was stopped before completion."
    )
    data = {"t90_s": t90, "label_j20_code": np.select(
        [labels == "S", labels == "L", labels == "Discarded"], [1, 0, 2], -1)}
    for (e, s), Z in maps.items():
        data[f"x_enc{e}_tsne{s}"], data[f"y_enc{e}_tsne{s}"] = Z[:, 0], Z[:, 1]
    save_figure(fig, "latent_tsne", caption,
                inputs=[ENC / f"embeddings_seed{e}.npz" for e in args.encoder_seeds]
                + [ROOT / "data" / "processed" / "bat_t100_meta.csv", JESPERSEN, ANCHORS],
                script=__file__,
                parameters={"tsne": TSNE_KW, "encoder_seeds": args.encoder_seeds,
                            "tsne_seeds": args.tsne_seeds, "input": "h / ||h||",
                            "agreement_64d": {str(e): v for e, v in feat_agree.items()},
                            "agreement_map": {f"enc{e}_tsne{s}": v for (e, s), v in map_agree.items()}},
                data=data,
                notes=["label_j20_code: 1 = type-S, 0 = type-L, 2 = discarded by J20, -1 = not in J20.",
                       "Row order matches the unflagged rows of data/processed/bat_t100_meta.csv.",
                       "Visualization only; never used for ranking."])


if __name__ == "__main__":
    main()
