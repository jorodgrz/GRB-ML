# grb-hidden-mergers

Can you tell a merger-driven long gamma-ray burst (GRB) apart from a collapsar using only its
gamma-ray light curve?

**Short answer: not with Swift/BAT light curves and the five known cases.** Once brightness and
duration are matched, nothing we tested separates the merger bursts from bursts with a supernova.

## Why ask
Some long GRBs come from compact-object mergers (involving at least one neutron star), not from
collapsing massive stars. GRB 211211A and 230307A lasted tens of seconds, yet a kilonova followed
both (Rastinejad et al. 2022; Levan et al. 2024). Right now these are only found with deep optical
follow-up, which reaches z of about 0.35-0.5 (Yang et al. 2026; Levan et al. 2026). If the gamma
rays gave them away, you could search the whole archive.

## What we did
- **Data:** 1,384 BAT bursts with T90 > 2 s, each cut to its catalog T100 window, four energy
  bands from 15 to 350 keV.
- **Known bursts, used only for scoring (never for training or tuning):** 5 long merger bursts
  (050724, 060614, 191019A, 211211A, 211227A) and 17 long bursts with a confirmed supernova.
  230307A was seen by Fermi/GBM, not BAT, so it isn't in this sample.
- **Main test, fixed before any result:** F1, how much harder the first spike is than the rest of
  the burst. Score: AUC of the 5 mergers against the 17 supernova bursts (the fraction of the 85
  merger-supernova pairs where the merger scores higher). Null: each merger is swapped for one of
  the 20 bursts closest to it in brightness and T90. Detected if one-sided p < 0.05.
- **Secondary tests:** F1 inside BAT's calibrated 15-150 keV range, the tail fraction F2 (share of
  counts after the first spike), the spike's spectral lag F3, and two learned representations
  scored against the same null: the Fourier features of Jespersen et al. (2020), used by Dimple et
  al. (2023), and a contrastive encoder trained without labels (3 seeds).

Decision IDs (D1-D23) in the code comments say where each choice was fixed.

## Results
| Test | AUC | p | Verdict |
|---|---|---|---|
| **Main: hardness contrast F1** | 0.494 | 0.817 | not detected |
| F1, 15-150 keV only | 0.588 | 0.540* | not detected |
| Tail fraction F2 | 0.929 | 0.012* | passes (secondary) |
| F2 on 6 disputed merger bursts | 0.578 | 0.324 | not confirmed |
| Spectral lag F3 (4 mergers, 7 supernova bursts measured) | 0.500 | 0.298* | not detected |
| Encoder, seeds 0 / 1 / 2 | 0.812 / 0.929 / 0.800 | 0.548 / 0.063 / 0.205 | not detected |
| Fourier features (Dimple et al. 2023) | 0.859 | 0.135 | not detected |

\* Holm-corrected over the three secondary features. Two-sided for F2, one-sided otherwise.
Sources: `results/tables/feature_tests_summary.json`, `feature_tests.csv`, `disputed_check.json`,
`representation_nulls.csv`.

What it means:
1. **Light-curve shape doesn't pick out the mergers** once brightness and duration are matched.
2. **The learned representations follow brightness and duration.** That includes the Fourier
   features where Dimple et al. (2023) saw a separation. The encoder doesn't beat T90 plus
   hardness: for every seed the 95 % interval on the difference includes 0
   (`results/tables/encoder_vs_baselines.csv`).
3. **F2 probably tracks extended emission.** Four of the five mergers are
   a short spike plus extended emission (Kaneko et al. 2015; Dinatolo et al. 2026), which pushes F2
   up. It didn't hold on the disputed bursts.
4. **Only large effects were testable.** With 5 mergers, the main test has 80 % power only at a mean
   AUC of 0.806 (`results/figures/power_main_test.json`). Smaller differences aren't ruled out.

Only GRB 210818A is in the top 50 of all four representations
(`results/tables/lookalikes.json`). We don't treat it as a merger candidate.

## Caveats
- Only 5 mergers, all at z = 0.076-0.257, compared in the observer frame.
- Our automatic spike/tail split ends 1.1-2.4 s earlier than Kaneko et al. (2015) in 6 of 14
  checked bursts (`results/tables/split_check_kaneko2015.csv`).
- F1 uses the 100-350 keV channel, outside BAT's calibrated range; the 15-150 keV version is
  reported next to it.
- Collapsars may also make kilonova-like emission (Ristic et al. 2026), so even a merger-like
  light curve wouldn't prove a merger.

## Figures
All in `results/figures/` (PDF, 300 dpi PNG, and a JSON with caption, inputs and code hashes).

| File | Shows |
|---|---|
| `main_test_result` | F1 and F2 for mergers vs supernova bursts, with their matched nulls |
| `representation_null_test` | each representation against the brightness-and-T90 null |
| `merger_rank_by_representation` | early leave-one-out check: rank of 3 held-out mergers and 5 supernova bursts |
| `power_main_test` | power of the main test vs injected effect size |
| `power_representation_test` | the same for the representation test |
| `redshift_effect_on_f1` | how much redshift alone moves F1 (assumed spectra) |
| `brightness_vs_fluence` | our brightness measure against catalog fluence |
| `tsne_encoder`, `tsne_fourier_features` | 2D maps of the two representations (display only) |
| `t90_distribution` | durations of the sample, known bursts marked |
| `lightcurve_grb211211a` | example BAT light curve, four bands |

Every CSV and result JSON (including the data behind each figure, `<figure>_data.csv`) is in
`results/tables/`.

## Setup
Requires [uv](https://docs.astral.sh/uv/). Tested on macOS (Apple silicon) only.
```bash
git clone https://github.com/jorodgrz/GRB-ML.git grb-hidden-mergers
cd grb-hidden-mergers
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/gdt-data init
```
Commands call `.venv/bin/python` directly, so they work even with another environment (such as
conda `base`) active. Package versions are pinned in `requirements.txt`.

## Run
```bash
P=.venv/bin/python
$P src/fetch_bat_catalog.py            # catalogs and BAT light curves (1.7 GB)
$P src/preprocess_bat.py               # cut to T100, quality flags
for s in 0 1 2; do $P src/encoder.py --seed $s --device mps; done   # 2.5-3 h per seed
$P src/extract_limao2022.py            # published precursor list
$P src/precursor.py --limao-check      # precursor flags and recall check
$P src/test_nulls.py                   # synthetic tests of the nulls
$P src/test_precursor.py               # synthetic tests of the precursor flags
$P src/test_features.py                # synthetic tests of F1, F2, F3
$P src/features.py                     # F1, F2, F3 for every burst
$P src/evaluate_features.py --sensitivity   # power of the main test
$P src/power_one_anchor.py             # power if one merger lacks the signal
$P src/evaluate_features.py --run      # main and secondary tests
$P src/report_features.py              # intervals and main figure
$P src/evaluate_features.py --disputed # F2 on the disputed bursts
$P src/rank_evaluate.py                # representation tests
$P src/lookalikes.py                   # bursts in every top-50 list
$P src/power_representations.py        # power of the representation test
$P src/check_brightness_proxy.py       # counts vs catalog fluence
$P src/check_split_kaneko2015.py       # our spike/tail split vs Kaneko et al. 2015
$P src/check_f1_redshift.py            # redshift effect on F1
$P src/fig_sample_overview.py          # T90 figure
$P src/baseline_jespersen.py           # Fourier features and their map
$P src/fig_latent_tsne.py              # encoder map
$P src/check_results.py                # recompute every reported number independently
$P src/check_features.py               # re-extract the main-test features with independent code
$P src/check_raw_data.py               # rebuild every light curve from the raw BAT files
```
Three scripts read arXiv HTML copies of papers that are not in the repo (save them as
`papers/html/<name>.html`, names in each script): `extract_limao2022.py`,
`check_split_kaneko2015.py` and `check_f1_redshift.py`.

Quick check: `$P src/smoke_test.py --skip-gbm` should print
`T90 = 50.75 s, [2.964, 53.716] s since trigger`.

## Where things are
```
src/                  all code; every number above comes from a script here
anchors/anchors.csv   the 48 known bursts, their roles and how each was checked
results/figures/      figures and their provenance
results/tables/       every table and result file, including the earlier leave-one-out checks
                      (loo_*), null matching balance and the top-20/top-50 lists
data/                 downloads and derived arrays (not in git, made on first run)
```
