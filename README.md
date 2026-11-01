# grb-hidden-mergers

A search for long gamma-ray bursts (GRBs) that come from compact-object mergers but are
hidden among ordinary long bursts from massive-star collapse ("collapsars").

GRB 211211A and GRB 230307A lasted tens of seconds, which is normally the signature of a
collapsar, yet both were followed by a kilonova, which points to a merger (Rastinejad et al.
2022; Levan et al. 2024). This project asks
how many similar bursts sit unrecognized in the Swift/BAT catalog (and later the Fermi/GBM
catalog).

## Method
1. Build light curves for all Swift/BAT long GRBs from the BAT pipeline products.
2. Train an unsupervised encoder on the light curves to map each burst to a vector in a
   high-dimensional "latent space". No labels are used in training.
3. Rank bursts by their latent-space distance to known merger-origin bursts.
4. Compare the number of merger-like candidates with a population-synthesis prediction.

Rules that keep the result honest:
- **Known bursts (`anchors/anchors.csv`) are used for evaluation only**, never for training,
  tuning or model selection. The six `compare_only` candidates from Zhu et al. (2025) are
  never used as labels.
- Ranking uses distances in the full latent space. 2D t-SNE/UMAP maps are for display only
  and are run with several random seeds to show their stability.
- Training augmentations are limited to Poisson resampling, time shifts and brightness
  scaling. Time stretching is not used because burst duration carries physical information.
- Brightness is normalized per burst. Candidate lists are checked for bias toward the
  brightest bursts and toward bursts with T90 near 2 s (the conventional short/long
  boundary; Kouveliotou et al. 1993).
- Random seeds are fixed throughout.

## Status
| Step | State |
|---|---|
| Environment, repository layout, anchor table | Done |
| Smoke test (one BAT light curve, one GBM trigger lookup) | Done, reproduces from a fresh clone |
| BAT download (1,758 entries; 1,631 with pipeline files) | Done |
| BAT preprocessing (1,550 with catalog T100; 1,497 after quality cuts) | Done |
| Baseline: reproduce Jespersen et al. 2020 (Fourier amplitudes + t-SNE) | Done |
| Encoder (SimCLR, 3 seeds on Metal) | Seeds 0, 1 done; seed 2 retraining (first run stopped by low system memory) |
| Ranking and evaluation (D11, D12, D13) | Runs after seed 2 |
| Fermi/GBM extension | Not started |

## Setup
Requires [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon) only.
```bash
git clone <repo-url> grb-hidden-mergers
cd grb-hidden-mergers
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/gdt-data init
```
Commands below call `.venv/bin/python` directly so they work even if another environment
(for example conda `base`) is active.

Main packages (exact versions of all 134 packages are in `requirements.txt`):
Python 3.11.15, numpy 2.4.6, scipy 1.17.1, pandas 3.1.0, astropy 8.0.2, matplotlib 3.11.2,
scikit-learn 1.9.1, umap-learn 0.5.12, openTSNE 1.0.4, torch 2.15.0 (CPU),
astro-gdt 2.1.0, astro-gdt-fermi 2.1.1, astro-gdt-swift 1.0.1.

## Reproduce
Full pipeline so far, one command per step:
```bash
.venv/bin/python src/fetch_bat_catalog.py     # Swift GRB table, BAT catalog durations, BAT light curves (about 1.7 GB, cached)
.venv/bin/python src/preprocess_bat.py        # cut to catalog T100, flags (about 30 s)
.venv/bin/python src/fig_sample_overview.py   # results/sample_overview_t90
.venv/bin/python src/baseline_jespersen.py    # results/baseline_jespersen_tsne (about 3.5 min)
for s in 0 1 2; do .venv/bin/python src/encoder.py --seed $s --device mps; done   # about 2.5-3 h per seed on an Apple M3; use --device cpu for an exact rerun
.venv/bin/python src/rank_evaluate.py         # D11-D13 evaluation, results/ranking_*
.venv/bin/python src/fig_latent_tsne.py       # results/latent_tsne
```
Smoke test:
```bash
.venv/bin/python src/smoke_test.py             # full smoke test
.venv/bin/python src/smoke_test.py --skip-gbm  # skip the GBM trigger lookup
```
The first run downloads 0.7 MB. With the data cached, a run took 2.8 s on the test machine.
Expected output includes:
```
T90 = 50.75 s, [2.964, 53.716] s since trigger
GBM trigger bn230307656 found: 130 files
```
The smoke test downloads the Swift/BAT pipeline light curve (`sw01088940000bevms.lc.gz`) and
burst-interval file (`sw01088940000bevbu.gti.gz`) for GRB 211211A (BAT trigger 1088940,
obsID 01088940000), plots the four energy bands with the pipeline T90 interval, and checks
that the GBM trigger for GRB 230307A can be found. GBM data are not downloaded.

## Repository layout
```
anchors/anchors.csv    known bursts for evaluation, with instruments and trigger IDs
src/plotstyle.py       figure style and provenance writer used by every figure
src/smoke_test.py      smoke test described above
src/fetch_bat_catalog.py   download catalogs and BAT light curves
src/preprocess_bat.py      cut light curves to the catalog T100 window, record quality flags
src/fig_sample_overview.py T90 distribution of the processed sample with anchors
src/baseline_jespersen.py  Jespersen et al. 2020 baseline: Fourier amplitudes, t-SNE, 5 seeds
src/encoder.py             contrastive encoder (D9, D10): training and per-burst representations
src/rank_evaluate.py       ranking and evaluation (D11, D12, D13), baselines, candidate lists
src/fig_latent_tsne.py     t-SNE maps of the latent space (display only)
anchors/known_ee_gc2023.csv  extended-emission bursts from Garcia-Cifuentes et al. 2023 (D13 flags)
papers/README.md       index of cited papers (PDFs are not in git)
papers/NOTES.md        reading notes: what each paper says that we use, and where
results/               figures and their provenance files
notebooks/             exploration only; results come from scripts in src/
data/raw/              cached downloads (not in git, created on first run)
data/processed/        derived arrays (not in git)
requirements.txt       pinned package versions
```
Downloads are cached in `data/raw/` and never deleted. Failed downloads are written to
`data/raw/failed_downloads.log`.

## Anchors
`anchors/anchors.csv` lists 41 bursts. `anchors/known_ee_gc2023.csv` lists the
extended-emission bursts of Garcia-Cifuentes et al. 2023 (Tables 2-4), used only to flag
candidates that are already known (D13). Columns: `grb`, `role`, `notes`, `instruments`,
`swift_bat_trigger`, `fermi_gbm_trigger`, `instrument_check` (how each entry was verified).

| Role | Bursts |
|---|---|
| merger_long | 060614, 211211A, 211227A, 050724, 191019A, 230307A (GBM only) |
| merger_long_disputed | 050219A, 061021, 060428B, 200716C, 051109B, 111005A |
| merger_short_kn | 130603B, 160821B |
| merger_short_kn_candidate | 200522A, 070809 |
| collapsar_sn | 060218 (not evaluated, D6), 100316D, 130427A, 161219B, 171205A, 190829A; added in D12: 120422A, 150818A, 180728A, 120714B, 130831A, 091127, 201015A, 050525A, 081007, 101219B, 130215A, 240825A |
| short_collapsar | 200826A (GBM only) |
| compare_only | 090831, 170228A, 180605A, 200311A, 200914A, 211019A (Zhu et al. 2025; GBM) |

Instrument coverage was checked against the Swift GRB table
(https://swift.gsfc.nasa.gov/archive/grb_table/), the HEASARC Fermi GBM burst catalog
(`fermigbrst`), and GCN circulars, matching BAT and GBM triggers by time and position.
GBM trigger IDs for 090831, 180605A, 200311A and 211019A are matched by date only and are
marked "unverified".

Added 2026-11-01 (decision D12): merger_long now holds the BAT bursts that both
Yang et al. 2026 (arXiv:2609.20787) and Levan et al. 2026 (arXiv:2607.26133) classify as
merger-origin long GRBs. 050219A (merger in both, on host evidence alone) and bursts that only one of the two
studies calls a merger are
`merger_long_disputed` and are reported separately. 200522A (Fong et al. 2021) and 070809
(Jin et al. 2020) are kilonova candidates after short GRBs; their evidence is weaker than for
130603B and 160821B. collapsar_sn now holds every Swift/BAT burst with a spectroscopically
confirmed, undisputed supernova and usable BAT data (D12). Bursts used as anchors cannot also
be counted as new candidates.

For GRB 230307A, GBM data in these intervals after the trigger must be excluded:
NaI detector na (n10) 2.5 to 7.5 s, BGO detector b1 2.5 to 11.0 s (GCN 33551).

## Decisions
Every choice that affects the science has a number, cited in the code and in `papers/NOTES.md`.
The full log, with the options considered for each choice, is kept outside the repository; the
table below states each choice and its main reason. Decisions are never edited after the fact:
a change gets a new number.

| ID | Date | Choice | Main reason or source |
|---|---|---|---|
| D1 | 2026-10-31 | Light curves from the Swift archive pipeline (`bevms.lc`), not the BAT GRB Catalog products | Covers all BAT-triggered GRBs; agrees with the catalog for GRB 211211A (median 0.08 sigma per bin) |
| D2 | 2026-10-31 | Window = pipeline `GTI_TOT` (superseded by D5) | Followed the T100 cut of Jespersen et al. 2020 |
| D3 | 2026-10-31 | All four bands (15-25, 25-50, 50-100, 100-350 keV) | As Jespersen et al. 2020 and Garcia-Cifuentes et al. 2023; caveat: BAT is designed for 15-150 keV |
| D4 | 2026-10-31 | Divide all bands by the burst's total counts over all bands | Removes brightness, keeps band ratios (hardness); as Jespersen et al. 2020 |
| D5 | 2026-10-31 | Window = BAT GRB Catalog T100 only (Lien et al. 2016); times converted through absolute MET | Pipeline `GTI_TOT` matches catalog T100 for only 25.5 % of bursts |
| D6 | 2026-10-31 | GRB 060218 excluded from evaluation | No catalog T100; no hand-set windows for anchors |
| D7 | 2026-10-31 | Exclude every burst with a quality flag (gaps, missing bins, too short, window outside data) | Simple and transparent; final count 53 excluded (see N1) |
| D8 | 2026-10-31 | Train on all bursts (1,497); rank only bursts with catalog T90 > 2 s (1,384) | Jespersen et al. 2020 embed all bursts; 2 s from Kouveliotou et al. 1993 |
| N1 | 2026-10-31 | Fix: download list now includes multi-value and ground-analysis triggers (1,758 entries) | 60 labeled bursts had been missed; counts in D7 and D8 updated |
| D9 | 2026-10-31 | Augmentations: Gaussian noise from the pipeline errors, brightness scaling to a fainter detection (factor 0.25-1, log-uniform), time shift by 0-31 bins; no time stretching | Project rules; our data are background-subtracted, so true Poisson resampling is undefined |
| D10 | 2026-10-31 | 1D dilated residual CNN, 64-d representation h, SimCLR loss (temperature 0.1), AdamW, 150 epochs, seeds 0-2; ranking uses h | Chen et al. 2020 (Table 5, Sec. 4.2); no tuning on anchors |
| N2 | 2026-10-31 | Engineering only: padding-invariant layers, final h in float64 per burst, training on the Apple GPU (Metal) | No change to D10 |
| D11 | 2026-10-31 | Leave-one-out test over 060614, 211211A, 211227A against 5 collapsars; mean cosine similarity; baselines Fourier, Fourier PCA-50, T90+hardness; brightness and T90 diagnostics | Fixed before training |
| D12 | 2026-11-01 | Anchors extended: 5 merger anchors that both Yang et al. 2026 and Levan et al. 2026 classify as mergers (050724, 060614, 191019A, 211211A, 211227A); 6 disputed bursts reported separately; 17 collapsars with spectroscopic supernovae | Fixed before any D12 result; 050219A moved to disputed (host evidence only) |
| D13 | 2026-11-01 | Added: duration-matched test (50 nearest bursts in T90), nearest-anchor score, random-anchor null (1,000 draws), flags for already-known bursts in candidate lists | Controls for duration and chance; fixed before any D12 or D13 result |

## Data notes
- Preprocessing follows Jespersen et al. 2020 and Garcia-Cifuentes et al. 2023: four bands,
  BAT GRB Catalog T100 window, normalization by total counts over all bands (decisions D3-D5;
  see Decisions above).
- Pipeline burst intervals (`GTI_TOT`, `GTI_T90`) are not used as windows: they match the
  catalog T100 for only 25.5 % of bursts (decision D5).
- Swift obsID = BAT trigger number zero-padded to 8 digits, followed by `000`.
- `bevms.lc` has 64 ms bins in four bands (15 to 25, 25 to 50, 50 to 100, 100 to 350 keV).
  Rates are mask-weighted and background-subtracted (header: FLUXMETH = WEIGHTED,
  HDUCLAS2 = NET), in count/s (TUNIT). TIME marks the start of each bin (TIMEPIXR = 0.0).
  Whether the rates are also per fully illuminated detector is not stated in the BAT tool
  documentation and is treated as unverified.
- `bevbu.gti` holds the pipeline burst intervals (extensions `GTI_T90`, `GTI_T50`, `GTI_TOT`,
  and others). Used only in the smoke test.
- astro-gdt-swift 1.0.1 (latest on PyPI) differs from its online documentation, which
  describes unreleased code. This project uses `BatDataProductsFtp`. It downloads over FTP,
  which HEASARC reports as unreliable under load.

## Figures and provenance
Figures follow the AAS Graphics Guide (https://journals.aas.org/graphics-guide): vector PDF
plus 300 dpi PNG, text of 9 pt, a color-blind-safe palette (Okabe and Ito; Wong 2011), no
reliance on color alone, units taken from the data files, uncertainties shown where
available, and no titles inside figures.

Each figure `results/<name>` comes with:
- `<name>.json`: caption, input files with SHA-256 checksums, script, git commit, every
  parameter used, software versions, and known caveats.
- `<name>_data.csv`: the exact numbers plotted.

The git commit in the JSON is the one checked out when the figure was made, with
`+uncommitted-changes` added if any file outside `results/` had uncommitted edits. PDFs
are saved without a creation date, so rerunning unchanged code gives identical files.
For clean provenance, commit code changes first, then rerun the script, then commit
the results.

## References
- Rastinejad et al. 2022, "A kilonova following a long-duration gamma-ray burst at 350 Mpc",
  Nature 612, 223, doi:10.1038/s41586-022-05390-w, arXiv:2204.10864.
- Levan et al. 2024, "Heavy-element production in a compact object merger observed by JWST",
  Nature 626, 737, doi:10.1038/s41586-023-06759-1, arXiv:2307.02098.
- Kouveliotou et al. 1993, ApJ 413, L101, doi:10.1086/186969.
- Zhu et al. 2025, "Identifying Merger-Driven Long Gamma-Ray Bursts based on Machine
  Learning", MNRAS 541, 3236, doi:10.1093/mnras/staf954, arXiv:2506.08675 (source of the
  `compare_only` candidates).
- Dalessi et al. (Fermi GBM team) 2023, GCN Circular 33551, "GRB 230307A: Bad Time
  Intervals for Fermi GBM data".
- AAS Journals Graphics Guide, https://journals.aas.org/graphics-guide.
- Rougier, Droettboom & Bourne 2014, PLoS Comput. Biol. 10, e1003833,
  doi:10.1371/journal.pcbi.1003833.
- Wong 2011, Nature Methods 8, 441, doi:10.1038/nmeth.1618.
- Gamma-ray Data Tools: https://github.com/USRA-STI/gdt-swift and astro-gdt-fermi on PyPI.
