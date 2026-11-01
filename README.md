# grb-hidden-mergers

Searching the Swift/BAT catalog for long gamma-ray bursts (GRBs) that come from
compact-object mergers but look like ordinary long bursts from massive-star collapse
("collapsars").

GRB 211211A and GRB 230307A lasted tens of seconds, normally the sign of a collapsar, yet both
were followed by a kilonova, the sign of a merger (Rastinejad et al. 2022; Levan et al. 2024).
This project asks how many similar bursts are in the Swift/BAT catalog, and later the
Fermi/GBM catalog.

## Method
1. Cut every Swift/BAT light curve to its BAT GRB Catalog T100 window, in four energy bands.
2. Train a contrastive encoder (SimCLR) on the light curves, without labels. Each burst becomes
   a 64-dimensional vector (its position in the "latent space").
3. Rank long bursts by similarity to known merger-origin bursts ("anchors").
4. Test the ranking on anchors left out one at a time, against baselines and controls.
5. Compare the number of merger-like candidates with a population-synthesis prediction.

Rules:
- Anchors (`anchors/anchors.csv`) are used only for evaluation, never for training, tuning or
  model selection. The `compare_only` bursts (Zhu et al. 2025) are never used as labels.
- Ranking uses the full latent space. 2D t-SNE/UMAP maps are for display only and are made with
  several random seeds.
- Augmentations: noise from the measured errors, brightness scaling and time shifts. No time
  stretching, because duration carries physical information.
- Brightness is normalized per burst. Candidate lists are checked for bias toward bright
  bursts, bursts with T90 near 2 s, and duration in general.
- Every evaluation is fixed before its results are seen (see Decisions).
- Random seeds are fixed.

## Status
| Step | State |
|---|---|
| BAT download: 1,758 entries, 1,631 with pipeline files | Done |
| Preprocessing: 1,550 with catalog T100, 1,497 after quality cuts, 1,384 with T90 > 2 s | Done |
| Baseline: Jespersen et al. 2020 (Fourier amplitudes + t-SNE) | Done |
| Encoder: 3 seeds on Apple GPU (Metal) | Seeds 0 and 1 done, seed 2 training |
| Evaluation (D11, D12, D13) | Runs after seed 2 |
| Fermi/GBM extension | Not started |

## Setup
Requires [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon) only.
```bash
git clone https://github.com/jorodgrz/GRB-ML.git grb-hidden-mergers
cd grb-hidden-mergers
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/gdt-data init
```
All commands call `.venv/bin/python` directly, so they work even if another environment (such
as conda `base`) is active.

Main packages (all 134 pinned in `requirements.txt`): Python 3.11.15, numpy 2.4.6, scipy 1.17.1,
pandas 3.1.0, astropy 8.0.2, matplotlib 3.11.2, scikit-learn 1.9.1, umap-learn 0.5.12,
openTSNE 1.0.4, torch 2.15.0 (CPU and Apple Metal), astro-gdt 2.1.0, astro-gdt-fermi 2.1.1,
astro-gdt-swift 1.0.1.

## Reproduce
One command per step:
```bash
.venv/bin/python src/fetch_bat_catalog.py     # catalogs and BAT light curves (about 1.7 GB, cached)
.venv/bin/python src/preprocess_bat.py        # cut to catalog T100, quality flags (about 30 s)
.venv/bin/python src/fig_sample_overview.py   # results/sample_overview_t90
.venv/bin/python src/baseline_jespersen.py    # results/baseline_jespersen_tsne (about 3.5 min)
for s in 0 1 2; do .venv/bin/python src/encoder.py --seed $s --device mps; done   # about 2.5-3 h per seed on an M3; --device cpu for an exact rerun
.venv/bin/python src/rank_evaluate.py         # evaluation D11-D13, results/ranking_*
.venv/bin/python src/fig_latent_tsne.py       # results/latent_tsne
```
Smoke test (one BAT light curve for GRB 211211A, one GBM trigger lookup for GRB 230307A; first
run downloads 0.7 MB):
```bash
.venv/bin/python src/smoke_test.py            # add --skip-gbm to skip the GBM lookup
```
Expected output includes `T90 = 50.75 s, [2.964, 53.716] s since trigger` and
`GBM trigger bn230307656 found: 130 files`.

## Repository layout
```
src/fetch_bat_catalog.py     download catalogs and BAT light curves
src/preprocess_bat.py        cut light curves to the catalog T100 window, quality flags
src/fig_sample_overview.py   T90 distribution of the sample, with anchors
src/baseline_jespersen.py    Jespersen et al. 2020 baseline (Fourier amplitudes, t-SNE, 5 seeds)
src/encoder.py               contrastive encoder (D9, D10)
src/rank_evaluate.py         ranking, evaluation (D11-D13), baselines, candidate lists
src/fig_latent_tsne.py       t-SNE maps of the latent space (display only)
src/plotstyle.py             figure style and provenance writer
src/smoke_test.py            smoke test
anchors/anchors.csv          known bursts for evaluation, with trigger IDs and how each was checked
anchors/known_ee_gc2023.csv  extended-emission bursts (Garcia-Cifuentes et al. 2023), for D13 flags
papers/README.md             index of cited papers (PDFs not in git)
papers/NOTES.md              what each paper says that we use, and where
results/                     figures, plotted data and provenance
notebooks/                   exploration only; results come from src/
requirements.txt             pinned package versions
data/                        downloads and derived arrays (not in git, created on first run)
```

## Anchors
`anchors/anchors.csv` lists 41 bursts with their role, instruments, trigger IDs and how each
was checked (Swift GRB table, HEASARC `fermigbrst`, GCN circulars; triggers matched by time and
position).

| Role | Bursts | Basis |
|---|---|---|
| merger_long | 050724, 060614, 191019A, 211211A, 211227A; 230307A (GBM only) | Merger-origin in both Yang et al. 2026 and Levan et al. 2026 |
| merger_long_disputed | 050219A, 061021, 060428B, 200716C, 051109B, 111005A | Merger in only one of the two studies, or (050219A) on host evidence alone; reported, not summarized |
| merger_short_kn | 130603B, 160821B | Kilonova after a short GRB |
| merger_short_kn_candidate | 200522A, 070809 | Kilonova claimed, evidence weaker; shown on maps only |
| collapsar_sn | 100316D, 130427A, 161219B, 171205A, 190829A, 120422A, 150818A, 180728A, 120714B, 130831A, 091127, 201015A, 050525A, 081007, 101219B, 130215A, 240825A; 060218 (not evaluated, D6) | Supernova confirmed with spectra, undisputed |
| short_collapsar | 200826A (GBM only) | Supernova after a short GRB |
| compare_only | 090831, 170228A, 180605A, 200311A, 200914A, 211019A (GBM) | Zhu et al. 2025 candidates; never labels |

Anchors are not counted as new candidates. GBM trigger IDs for 090831, 180605A, 200311A and
211019A are matched by date only and marked "unverified". For GRB 230307A, GBM data must be
masked in NaI detector na (n10) 2.5-7.5 s and BGO detector b1 2.5-11.0 s after trigger
(GCN 33551).

## Decisions
Each choice that affects the science has a number, cited in the code and in `papers/NOTES.md`.
A changed decision gets a new number; old ones are not edited.

| ID | Date | Choice | Main reason or source |
|---|---|---|---|
| D1 | 2026-10-31 | Light curves from the Swift archive pipeline (`bevms.lc`), not the BAT GRB Catalog products | Covers all BAT-triggered GRBs; agrees with the catalog for GRB 211211A (median 0.08 sigma per bin) |
| D2 | 2026-10-31 | Window = pipeline `GTI_TOT` (superseded by D5) | Followed the T100 cut of Jespersen et al. 2020 |
| D3 | 2026-10-31 | All four bands (15-25, 25-50, 50-100, 100-350 keV) | As Jespersen et al. 2020 and Garcia-Cifuentes et al. 2023; caveat: BAT is designed for 15-150 keV |
| D4 | 2026-10-31 | Divide all bands by the burst's total counts over all bands | Removes brightness, keeps band ratios (hardness); as Jespersen et al. 2020 |
| D5 | 2026-10-31 | Window = BAT GRB Catalog T100 only (Lien et al. 2016); times converted through absolute MET | Pipeline `GTI_TOT` matches catalog T100 for only 25.5 % of bursts |
| D6 | 2026-10-31 | GRB 060218 excluded from evaluation | No catalog T100; no hand-set windows for anchors |
| D7 | 2026-10-31 | Exclude every burst with a quality flag (gaps, missing bins, too short, window outside data) | Simple and transparent; 53 excluded after N1 |
| D8 | 2026-10-31 | Train on all bursts (1,497); rank only bursts with catalog T90 > 2 s (1,384) | Jespersen et al. 2020 embed all bursts; 2 s from Kouveliotou et al. 1993 |
| N1 | 2026-10-31 | Fix: download list includes multi-value and ground-analysis triggers (1,758 entries) | 60 labeled bursts had been missed; D7 and D8 counts updated |
| D9 | 2026-10-31 | Augmentations: Gaussian noise from the pipeline errors, brightness scaling to a fainter detection (factor 0.25-1, log-uniform), time shift by 0-31 bins; no time stretching | Data are background-subtracted, so Poisson resampling is undefined |
| D10 | 2026-10-31 | 1D dilated residual CNN, 64-d representation h, SimCLR loss (temperature 0.1), AdamW, 150 epochs, seeds 0-2; ranking uses h | Chen et al. 2020 (Table 5, Sec. 4.2); no tuning on anchors |
| N2 | 2026-10-31 | Engineering only: padding-invariant layers, final h in float64 per burst, training on the Apple GPU (Metal) | No change to D10 |
| D11 | 2026-10-31 | Leave-one-out test over 060614, 211211A, 211227A against 5 collapsars; mean cosine similarity; baselines Fourier, Fourier PCA-50, T90+hardness; brightness and T90 diagnostics | Fixed before training |
| D12 | 2026-11-01 | Anchors extended: 5 merger anchors (050724, 060614, 191019A, 211211A, 211227A); 6 disputed bursts reported separately; 17 collapsars | Fixed before any D12 result; 050219A moved to disputed (host evidence only) |
| D13 | 2026-11-01 | Added: duration-matched test (50 nearest bursts in T90), nearest-anchor score, random-anchor null (1,000 draws), flags for already-known bursts in candidate lists | Controls for duration and chance; fixed before any D12 or D13 result |

## Data notes
- Swift obsID = BAT trigger number zero-padded to 8 digits, then `000`.
- `bevms.lc`: 64 ms bins, four bands. Rates are mask-weighted and background-subtracted
  (FLUXMETH = WEIGHTED, HDUCLAS2 = NET), in count/s; TIME is the bin start (TIMEPIXR = 0.0).
  Whether rates are also per fully illuminated detector is unverified.
- Pipeline burst intervals (`GTI_TOT`, `GTI_T90` in `bevbu.gti`) are not used as windows (D5);
  only the smoke test reads them.
- Downloads are cached in `data/raw/` and never deleted. Failed downloads go to
  `data/raw/failed_downloads.log`.
- astro-gdt-swift 1.0.1 (latest on PyPI) differs from its online documentation. This project
  uses `BatDataProductsFtp` for single files and HTTPS for bulk downloads.

## Figures and provenance
Figures follow the AAS Graphics Guide: vector PDF and 300 dpi PNG, 9 pt text, color-blind-safe
colors (Okabe and Ito; Wong 2011), no reliance on color alone, units from the data files,
uncertainties where available, no titles inside figures.

Each `results/<name>` has `<name>.json` (caption, input files with SHA-256, script, git commit,
parameters, software versions, caveats) and `<name>_data.csv` (the plotted numbers). The commit
gets `+uncommitted-changes` if files outside `results/` had uncommitted edits. PDFs carry no
creation date, so unchanged code gives identical files. For clean provenance: commit code,
rerun, then commit results.

## References
- Rastinejad et al. 2022, Nature 612, 223, doi:10.1038/s41586-022-05390-w (GRB 211211A kilonova).
- Levan et al. 2024, Nature 626, 737, doi:10.1038/s41586-023-06759-1 (GRB 230307A, JWST).
- Jespersen et al. 2020, ApJL 896, L20, doi:10.3847/2041-8213/ab964d (method we build on).
- Garcia-Cifuentes et al. 2023, ApJ 951, 4, doi:10.3847/1538-4357/acd176 (extended emission).
- Lien et al. 2016, ApJ 829, 7, doi:10.3847/0004-637X/829/1/7 (BAT GRB Catalog).
- Chen et al. 2020, ICML, arXiv:2002.05709 (SimCLR).
- Yang et al. 2026, arXiv:2609.20787; Levan et al. 2026, arXiv:2607.26133 (merger anchors).
- Cano et al. 2017, Adv. Astron. 2017, 8929054 (GRB-supernova review).
- Zhu et al. 2025, MNRAS 541, 3236, doi:10.1093/mnras/staf954 (`compare_only` candidates).
- Kouveliotou et al. 1993, ApJ 413, L101, doi:10.1086/186969 (2 s short/long division).
- Dalessi et al. 2023, GCN Circular 33551 (GRB 230307A GBM bad time intervals).
- Rougier, Droettboom & Bourne 2014, PLoS Comput. Biol. 10, e1003833 (figure design).
- Wong 2011, Nature Methods 8, 441, doi:10.1038/nmeth.1618 (color palette).
- AAS Graphics Guide, https://journals.aas.org/graphics-guide.
- Gamma-ray Data Tools, https://github.com/USRA-STI/gdt-swift.

All papers, with reading notes, are listed in `papers/README.md` and `papers/NOTES.md`.
