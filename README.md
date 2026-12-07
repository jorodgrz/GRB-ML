# grb-hidden-mergers

Some long gamma-ray bursts (GRBs) come from compact-object mergers (involving at least one
neutron star), not from collapsing massive stars. GRB 211211A and GRB 230307A lasted tens of
seconds, which normally means a collapsar, yet both were followed by a kilonova, the signature
of a merger (Rastinejad et al. 2022; Levan et al. 2024). Today these bursts are only found with
deep optical follow-up, which reaches z of about 0.35-0.5 (Yang et al. 2026; Levan et al. 2026).
So we're asking: does the gamma-ray light curve alone give them away?

## The question
Do Swift/BAT light curves of known long merger bursts look different from those of long bursts
with a supernova, once you account for brightness and duration?

## How we test it
- **Data:** 1,384 BAT bursts with T90 > 2 s, each cut to its catalog T100 window, in four
  energy bands (15-350 keV).
- **Known bursts (only for scoring, never for training or tuning):** 5 long merger bursts
  (050724, 060614, 191019A, 211211A, 211227A) and 17 long bursts with a spectroscopically
  confirmed supernova. GRB 230307A was seen by Fermi/GBM, not BAT, so it waits for the GBM part.
- **Main test (fixed before any result):** one number per burst, F1 = how much harder the
  first spike is than the rest of the burst. We score it with the AUC of the 5 merger bursts
  against the 17 supernova bursts. For the null, each merger burst is swapped for one of the 20
  bursts closest to it in brightness and T90. It counts as detected if p < 0.05 (one-sided).
- **Secondary:** the same contrast measured only inside BAT's calibrated 15-150 keV range
  (D22), and the same test on two learned representations (the Fourier features of
  Jespersen et al. 2020, used by Dimple et al. 2023, and a contrastive encoder trained without
  labels), plus a ranked list of the BAT bursts that look most like the mergers.

Decision IDs (D1-D22) are cited in the code comments; the full decision log is kept locally.

## Why this hasn't been done
Earlier work groups or picks out these bursts from their prompt emission (Dimple et al. 2023,
2024; Negro et al. 2025; Maccary et al. 2026), or classifies them with rest-frame quantities
that need a redshift (Zhang et al. 2026). None tests the light curves on held-out bursts against
a null matched in brightness, and Dimple et al. (2024) find that brightness still separates
their clusters after fluence normalization.

## What could come out
- **Detected:** the hardness contrast separates merger bursts from supernova bursts beyond
  brightness and duration. Then the prompt emission carries a merger-like signature, and the
  ranked list points to BAT bursts worth a closer look.
- **Not detected:** we say "not detected at the stated sensitivity", not "no difference". From
  synthetic injections, the test has 80 % power once the shift in F1 is 1.25 noise standard
  deviations (mean AUC 0.806, `results/sensitivity_d18.json`). If one merger burst shows no
  shift, that becomes 1.5; if one goes the opposite way, 3.0
  (`results/sensitivity_d18_one_anchor.json`). Smaller differences aren't ruled out.
- **Either way:** we report every test, passed or failed, and whether the learned
  representations add anything beyond F1.

## Caveats
- Only 5 merger bursts, all at z = 0.076-0.257. Everything is in the observer frame, so the test
  looks for bursts like *nearby* mergers.
- Four of the five (050724, 060614, 211211A, 211227A) are a short spike plus extended emission
  (Kaneko et al. 2015; Dinatolo et al. 2026), so the test may pick up that class rather than
  mergers as such.
- The main test may be underpowered:
  - our automatic spike/tail split ends 1.1-2.4 s earlier than a published split in 6 of 14
    checked bursts (`results/split_check_kaneko2015.csv`);
  - for 211227A the extended emission as a whole is harder than the first pulse (Dinatolo et
    al. 2026);
  - collapsars soften over a burst too.
- F1 uses the 100-350 keV channel, which is beyond BAT's calibrated 15-150 keV range; the
  15-150 keV version (D22) is reported next to it.
- A merger-like light curve isn't a merger. Kilonova-like emission may also come from
  collapsars (Ristic et al. 2026).

## Status
- **Main test: done (2026-12-07), not detected.** F1 gives AUC 0.494 against a null mean of 0.580,
  one-sided p = 0.817 (`results/report_d18.json`, figure `results/d18_result`). The 15-150 keV
  version (D22) isn't detected either (AUC 0.588, p = 0.541).
- **One secondary stands out:** the tail fraction F2 (share of counts after the first spike) is
  higher for the merger burst in 79 of the 85 merger-supernova pairs (AUC 0.929), p = 0.004,
  0.012 after correcting for three secondary tests. It's secondary and can't be promoted, and it's what you'd
  expect from the spike-plus-extended-emission shape of four of the five (see Caveats).
- **Learned representations (secondary): nothing beyond brightness and duration.** The merger
  bursts rank high in every representation (0.80-0.93 of pairs), but so do bursts matched in
  brightness and T90: no representation passes that null (encoder seeds p = 0.549, 0.063,
  0.205; Fourier features p = 0.135). That includes the Fourier features on which Dimple et al.
  (2023) reported a separation. The encoder doesn't beat T90 plus hardness
  (`results/ranking_eval_d16.csv`, `results/ranking_eval_d17_bootstrap.csv`).
- **Data:** 1,758 BAT triggers, 1,550 with a catalog T100, 1,497 after quality cuts (training
  set), 1,384 with T90 > 2 s (ranking set). Done.
- **Look-alikes (descriptive, chosen after the results):** the four top-50 lists (three encoder
  seeds, Fourier) barely agree; only GRB 210818A is in all four (`results/lookalikes.json`).
  Not a merger candidate.
- **Precursors (D14):** no representation's top 50 is enriched in precursor bursts
  (`results/ranking_eval_d14.csv`).
- **D23 (F2 on the six disputed bursts): not confirmed** (run 2026-12-07 after your commit). AUC
  0.578 against a null mean of 0.504, p = 0.324; their median tail fraction (0.36) is close to
  the supernova bursts' (0.39) (`results/evaluation_d23.json`).
- **Letter:** first draft in `paper/letter.md`.
- **Encoder:** all three seeds trained (seed 2 finished 2026-12-07).
- **Fermi/GBM extension (for 230307A):** not started.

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
.venv/bin/python src/fetch_bat_catalog.py     # catalogs and BAT light curves (about 1.7 GB, cached)
.venv/bin/python src/preprocess_bat.py        # cut to catalog T100, quality flags (about 30 s)
.venv/bin/python src/fig_sample_overview.py   # results/sample_overview_t90
.venv/bin/python src/baseline_jespersen.py    # results/baseline_jespersen_tsne (about 3.5 min)
for s in 0 1 2; do .venv/bin/python src/encoder.py --seed $s --device mps; done   # about 2.5-3 h per seed on an M3; --device cpu for an exact rerun
.venv/bin/python src/extract_limao2022.py     # anchors/precursors_limao2022.csv from the arXiv HTML (D15)
.venv/bin/python src/precursor.py --d15       # D14 flags (data/processed/precursor_flags.csv), D15 check
.venv/bin/python src/test_d16_nulls.py        # synthetic tests of the evaluation code (about 1 min)
.venv/bin/python src/test_d14_precursor.py    # synthetic tests of D14, D15 (about 1 min)
.venv/bin/python src/check_brightness_proxy.py  # D17(c): norm_counts vs catalog fluence
.venv/bin/python src/sensitivity_d17.py       # D17(a): power of the D16 test (about 10 min)
.venv/bin/python src/test_d18.py              # synthetic tests of D18 features and D19 leak checks
.venv/bin/python src/check_quotes.py          # quotes in the local paper notes match the papers (needs papers/)
.venv/bin/python src/check_split_kaneko2015.py  # D18 spike/tail split vs Kaneko et al. 2015 (no anchors)
.venv/bin/python src/check_f1_redshift.py     # how much redshift alone moves F1 (assumed spectra)
.venv/bin/python src/features_d18.py          # D18 features, data/processed/features_d18.csv
.venv/bin/python src/evaluate_d18.py --sensitivity  # power of the main test (synthetic)
.venv/bin/python src/sensitivity_d18_one_anchor.py  # power if one merger anchor lacks the signal (synthetic)
.venv/bin/python src/evaluate_d18.py --run    # main test D18-D20, D22 secondary; results/evaluation_d18.csv
.venv/bin/python src/report_d18.py           # intervals, null balance, figure results/d18_result
.venv/bin/python src/lookalikes.py           # bursts in every top-50 list (descriptive)
.venv/bin/python src/evaluate_d18.py --d23   # D23: F2 on the six disputed bursts
.venv/bin/python src/rank_evaluate.py         # secondary tests D11-D17, results/ranking_*
.venv/bin/python src/fig_latent_tsne.py       # results/latent_tsne
```
Quick check (one BAT light curve for GRB 211211A, one GBM lookup for GRB 230307A; downloads
0.7 MB on first run): `.venv/bin/python src/smoke_test.py` (add `--skip-gbm` to skip the GBM
lookup). Expected output includes `T90 = 50.75 s, [2.964, 53.716] s since trigger` and
`GBM trigger bn230307656 found: 130 files`.

## Where things are
```
src/                  all code; every reported number comes from a script here
anchors/anchors.csv   the 48 known bursts, their roles and how each was checked
papers/               papers, their index and reading notes (not in git, kept locally)
results/              figures (PDF, PNG), plotted data and provenance
data/                 downloads and derived arrays (not in git, created on first run)
```
