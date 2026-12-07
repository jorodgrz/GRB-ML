# Do Swift/BAT prompt light curves single out long gamma-ray bursts from compact-object mergers? A pre-registered test with brightness- and duration-matched nulls

Draft 1, 2026-12-07. Target: ApJ Letters. Markdown for editing; converted to AASTeX before submission.
Every number below is taken from a file in `results/`; the source is given in brackets
[file: key] and these markers are removed in the AASTeX version.

## Abstract

Several long gamma-ray bursts (GRBs), among them GRB 211211A and GRB 230307A, came from compact-object
mergers rather than collapsing massive stars. If such bursts had a distinctive prompt light curve,
archival catalogs could be searched for more of them. Earlier work found merger bursts grouped
together in unsupervised maps of Swift/BAT light curves, but did not test whether the grouping
survives control of brightness and duration. We test this on 1,384 BAT bursts with T90 > 2 s, using
five consensus long merger bursts and 17 long bursts with spectroscopic supernovae as held-out
references. All tests and thresholds were fixed before the data were examined. The primary
test, a spike-to-tail hardness contrast, does not separate the two groups (AUC = 0.494, one-sided
p = 0.817 against a brightness- and T90-matched null); the test reaches 80 % power only for a mean
AUC of 0.806. Neither the Fourier light-curve features used in earlier work nor a contrastive neural
encoder (three seeds) separates the groups beyond brightness and duration (p = 0.063 to 0.549), and the
encoder does no better than T90 and hardness alone. One secondary feature, the fraction of counts
after the initial spike, is higher in the merger bursts (AUC = 0.929, Holm-corrected p = 0.012),
most likely from the extended emission of four of the five; it is not seen in six disputed
bursts (p = 0.324). With five merger references,
prompt BAT light curves alone do not identify long merger bursts once brightness and duration are
controlled.

## 1. Introduction

GRBs have long been divided at T90 ≈ 2 s into short bursts from compact-object mergers and long
bursts from the collapse of massive stars (Kouveliotou et al. 1993). That division has broken down.
GRB 060614 lasted about 102 s and showed no supernova to deep limits (Gehrels et al. 2006; Fynbo et
al. 2006; Della Valle et al. 2006). GRB 211211A and GRB 230307A were long bursts followed by kilonova
emission (Rastinejad et al. 2022; Troja et al. 2022; Yang et al. 2022; Levan et al. 2024).
Recent compilations list a handful of such "long merger" or "non-collapsar" bursts (Yang et al.
2026; Levan et al. 2026). Most were recognized only because they were nearby and received deep
optical follow-up, so the number hidden in the long-GRB population is unknown.

A prompt-emission signature would allow a search of archival catalogs without follow-up. Several
studies point that way. Dimple et al. (2023) embedded Swift/BAT light curves (Fourier features of
Jespersen et al. 2020) with t-SNE and found 060614, 211211A and 211227A in one cluster, a result
extended to Fermi/GBM by Dimple et al. (2024). Negro et al. (2025) trained a self-supervised
representation of GBM light curves. Zhang et al. (2026) separated 24 bursts with supernovae or
kilonovae using rest-frame spike hardness, energy and duration with a support vector machine
(leave-one-out, 23 of 24), which requires a redshift. Maccary et al. (2026) searched GBM pulse
timing for bursts like 230307A and list nine candidates. Dinatolo et al. (2026) compared
initial-pulse and extended-emission hardness in BAT short bursts with extended emission.

Two confounders run through this work. The known long merger bursts are bright (they are nearby)
and long, and both properties shape a light curve and its learned representation. A grouping can
therefore follow brightness and duration rather than progenitor. None of the studies above holds
merger bursts out and compares their separation with a null that matches brightness and duration.

Here we do that, with every test fixed in advance. We ask a single primary question, whether a
physically motivated spike-to-tail hardness contrast separates the five consensus long merger
bursts from 17 supernova bursts beyond brightness and duration, and report the secondary tests,
including the two representations used in earlier work, in full.

## 2. Data and references

**Sample.** We use the BAT mask-weighted light curves at 64 ms resolution in four energy bands
(15–25, 25–50, 50–100 and 100–350 keV), cut to the catalog T100 interval (Barthelmy et al. 2005;
Lien et al. 2016). Of 1,550 bursts from GRB 041220 to GRB 250605A, 53 carry a data-quality flag
[results/sample_overview_t90.json], leaving 1,497 for the representations and 1,384 with catalog
T90 > 2 s that form the ranking set.

**Reference bursts (anchors).** Five long bursts are classified as non-collapsar (Gold or Silver)
by Yang et al. (2026) and as L-Merger by Levan et al. (2026): GRB 050724, 060614, 191019A, 211211A
and 211227A. Six further bursts are classified differently by the two compilations (050219A,
061021, 060428B, 200716C, 051109B, 111005A) and are used only as secondary references. The
comparison set is 17 long bursts with spectroscopically confirmed supernovae in the BAT sample
(listed in the data release). GRB 230307A was not observed by BAT and is not used. Anchors are used
only for evaluation: never for training, feature design or parameter choices.

**Brightness.** As a brightness measure we use the total counts in T100 (15–350 keV). It tracks the
catalog 15–150 keV fluence closely (Spearman ρ = 0.993, 0.078 dex scatter, 1,380 of 1,384 bursts
matched) [results/brightness_proxy_d17.json]. The merger anchors lie at the 37th to 99.9th
percentile of the ranking set in fluence [results/brightness_proxy_d17_anchors.csv].

## 3. Method

All choices below were recorded with a date before the corresponding data were examined. Decision
identifiers (D8–D23) refer to comments in the released code, whose commit history timestamps them.

**Primary feature (D18).** Each burst's summed light curve is divided into a spike and a tail with
Bayesian blocks (Scargle et al. 2013). The spike ends at the first block after the brightest block
whose rate falls below 30 % of the brightest rate, the threshold used to select extended-emission
bursts by Kaneko et al. (2015). The tail is the rest of T100 and counts as detected if its summed
counts are at least three times their error. With hardness HR defined as the ratio of 50–350 keV to
15–50 keV counts, the primary feature is F1 = log10 HR(spike) − log10 HR(tail), set to zero when no
tail is detected. A hard spike followed by a soft tail, as in a short burst with extended emission,
gives F1 > 0. Two secondary features use the same split: the tail fraction F2 (tail counts over
T100 counts) and the spectral lag of the spike F3 (15–25 keV relative to 50–100 keV, from the
cross-correlation function; Ukwatta et al. 2010). A third secondary, F1_150 (D22), restricts the hardness to 50–100 over
15–50 keV, inside the 15–150 keV range in which BAT light curves are reliable (Garcia-Cifuentes et
al. 2023).

**Statistic and null (D18, D19).** The statistic is the Mann-Whitney AUC: the fraction of
(merger, supernova) anchor pairs in which the merger anchor has the larger feature value. The null
replaces each merger anchor by one of its 20 nearest ranking-set bursts in standardized log10
counts and log10 T90 and recomputes the AUC, 1,000 times. The p-value is the fraction of null AUCs at
least as large as the observed one; F1 is tested one-sided at α = 0.05. The secondary features are
corrected with the Holm method. Before any run, each null had to fail a synthetic signal built from
the confounder alone (six times the standardized brightness or T90 plus unit Gaussian noise) in at
least 17 of 20 draws (D19); the null used here does [src/test_d18.py].

**Sensitivity (D17, D18).** We injected a shared shift into the feature values of the five merger
anchors and 50 random bursts in 200 replicates per shift, using the real catalog brightness, T90
and anchors. The primary test reaches 80 % power at a mean AUC of 0.806
[results/sensitivity_d18.json]. In terms of the shift in units of the feature's noise, 80 % power
requires 1.25 when all five anchors carry it, 1.5 when one carries none and 3.0 when one carries
the opposite sign [results/sensitivity_d18_one_anchor.json].

**Representations (D8–D11, D16, D17; secondary).** We test two representations of the full light
curves. The first is the Fourier amplitude spectrum of the zero-padded four-band light curves of
Jespersen et al. (2020), with cosine similarity, with Euclidean distance and after projection to 50
principal components. The second is a contrastive encoder (SimCLR; Chen et al. 2020), a dilated
residual 1D convolutional network producing a 64-dimensional representation, trained without
labels for 150 epochs on all 1,497 bursts with noise, brightness and time-shift augmentations and
no time stretching (three seeds). Two baselines use only catalog quantities: log10 T90 and log10
hardness, and the same plus log10 counts. Each merger anchor is held out in turn and scored by its
mean cosine similarity to the remaining merger anchors; the statistic is the AUC of held-out merger
against supernova anchors, tested against the same brightness- and T90-matched null. The encoder is
called better than a baseline only if the bootstrap 95 % interval of the AUC difference (2,000
resamples of the anchors) excludes zero for all three seeds. The sensitivity of this test is lower:
80 % power at a mean AUC of 0.907 [results/sensitivity_d17.json].

## 4. Results

**Primary test.** F1 does not separate merger from supernova anchors: AUC = 0.494 (bootstrap
95 % interval 0.224–0.777), against a null mean of 0.580; one-sided p = 0.817 [results/report_d18.json].
The merger anchors have a median F1 of 0.291 dex and the supernova anchors 0.143 dex. A tail was
detected in all five merger anchors and in 15 of 17 supernova anchors. Figure 1 shows the values and
the null distribution. The 15–150 keV version gives the same answer (F1_150: AUC = 0.588,
Holm-corrected p = 0.541), as does adding the six disputed bursts as positives (AUC = 0.471,
p = 0.763) or matching the null also in hardness (p = 0.869) [results/evaluation_d18.csv].

**Tail fraction.** The secondary feature F2 is higher in the merger anchors: AUC = 0.929 (95 %
interval 0.788–1.000), two-sided p = 0.004, Holm-corrected p = 0.012 [results/report_d18.json]. The median
tail holds 87 % of the counts in the merger anchors and 39 % in the supernova anchors. A
confirmation on the six disputed bursts, fixed before their F2 values were examined (D23), does
not confirm it: AUC = 0.578 against a null mean of 0.504, one-sided p = 0.324. Their median tail
fraction is 36 %, close to the supernova anchors (39 %) [results/evaluation_d23.json]. The
disputed bursts may include collapsars, so this check is weaker than one on secure mergers.

**Representations.** No representation separates the groups beyond brightness and duration
(Table 1). The encoder seeds reach AUCs of 0.800–0.929 with p = 0.063–0.549, the Fourier variants
0.847–0.859 with p = 0.135–0.348, and the T90-and-hardness baseline 0.812 with p = 0.696
[results/ranking_eval_d16_verdict.csv]. Against the T90-and-hardness baseline, the AUC difference
of every encoder seed has a 95 % interval that includes zero; against the baseline that adds
counts, only seed 1 excludes zero (0.271, interval 0.047–0.565) [results/ranking_eval_d17_bootstrap.csv].
By the pre-registered rule, the encoder is not better than the baselines.

**Precursors and look-alikes (D14, secondary).** A precursor flag (D14) recovers 40 of 49 BAT
precursor bursts listed by Li & Mao (2022) [results/precursor_d15.csv] and flags 36 % of the
sample. The 50 bursts most similar to the merger anchors are not enriched in flagged bursts for
any representation (brightness-matched p = 0.23–0.99) [results/ranking_eval_d14.csv]. The top-50
lists also disagree with each other: the three encoder seeds share 12–20 bursts pairwise and only
3–6 with the Fourier list, and a single burst, GRB 210818A, is in all four [results/lookalikes.json].
We do not regard it as a merger candidate.

Table 1. Separation of held-out merger from supernova anchors (AUC) and p against the brightness-
and T90-matched null [results/ranking_eval_d16_verdict.csv].

| Representation | AUC | p |
|---|---|---|
| Encoder, seed 0 | 0.812 | 0.549 |
| Encoder, seed 1 | 0.929 | 0.063 |
| Encoder, seed 2 | 0.800 | 0.205 |
| Fourier (cosine) | 0.859 | 0.135 |
| Fourier (Euclidean) | 0.859 | 0.348 |
| Fourier, 50 principal components | 0.847 | 0.237 |
| T90 + hardness | 0.812 | 0.696 |
| T90 + hardness + counts | 0.659 | 0.974 |

## 5. Discussion

**What the non-detection means.** The groupings reported for BAT light curves have high AUCs
(Table 1), so merger anchors do sit near each other. But bursts of the same brightness and duration
sit equally near, and the separation is not detected once the null holds those two fixed. This
agrees with the T90-and-hardness baseline doing as well as any learned representation. The result
is a non-detection at stated sensitivity, not proof of absence: with five merger anchors, only
large effects (mean AUC ≥ 0.806 for F1, ≥ 0.907 for the representations) would have been detected
with 80 % probability.

**Why F1 fails.** Hard-to-soft evolution is common in collapsar pulses (Lu et al. 2012; Hakkila et
al. 2015; Busby & Lazzati 2024), so a softer tail is not specific to mergers. Within the merger
anchors the contrast is not uniform either: for 211227A the extended emission as a whole is harder
than the initial pulse (Dinatolo et al. 2026). An independent check of our spike/tail split against
the spike durations of Kaneko et al. (2015) for 14 non-anchor bursts with extended emission agrees
in 7, disagrees in 6 (all ending the spike 1.1–2.4 s early) and finds no tail in 1
[results/split_check_kaneko2015.csv]; early splits move spike counts into the tail and dilute F1.
Redshift is not matched. For assumed burst spectra, moving a burst to the redshifts of the
anchors changes F1 by −0.021 to +0.035 dex [results/f1_redshift.json].

**The tail fraction.** F2 measures how much of a burst's counts arrive after the spike, which is
what distinguishes a short spike plus extended emission. Four of the five merger anchors have that
morphology (Kaneko et al. 2015; Dinatolo et al. 2026), so the F2 result most likely reflects the
known extended-emission class rather than a new property of mergers. Merger-driven bursts may also
carry long soft components below the BAT band (Li et al. 2026). Because F2 was secondary, it is
reported as a lead. It was not confirmed on the disputed bursts (Section 4), and a test on secure
long mergers outside this sample, such as GRB 230307A in Fermi/GBM data, is still needed.

**Limitations.** Five merger anchors, all at z = 0.076–0.257, limit both power and the population
the test describes: a merger burst at z ~ 2 would be fainter, softer and longer in the observer
frame. The anchors were found through optical follow-up, which favors nearby, bright bursts.
F1 uses the 100–350 keV channel, outside the range recommended for BAT light curves; the 15–150 keV
version gives the same answer.

## 6. Conclusions

1. A pre-registered spike-to-tail hardness contrast does not separate five long merger bursts from
   17 supernova bursts in Swift/BAT once brightness and duration are matched (AUC = 0.494,
   p = 0.817); the test had 80 % power for a mean AUC of 0.806.
2. Neither the Fourier features used in earlier work nor a contrastive encoder separates them
   beyond brightness and duration, and the encoder does not beat T90 and hardness.
3. The tail fraction separates them (Holm-corrected p = 0.012), most likely through the extended
   emission of four of the five anchors, and is not confirmed on six disputed bursts; it is not
   a merger signature.
4. Searches for long merger bursts based on prompt light curves should report brightness- and
   duration-matched nulls and held-out tests alongside clustering results.

**Data and code.** Code, decision log comments, features, rankings and figure data are released
with the paper; the encoder representations will be deposited on Zenodo.

## Figures

- Figure 1: `results/d18_result.pdf`: F1 and F2 values of merger and supernova anchors with their
  null distributions and observed AUCs.
- Figure 2: `results/ranking_eval_d16.pdf`: separation of every representation against the
  brightness- and T90-matched null.
- Figure 3: `results/sensitivity_d18.pdf`: power of the primary test against the mean AUC.

## References (to be checked against Crossref in the final check)

Barthelmy et al. 2005, SSRv 120, 143; Busby & Lazzati 2024, ApJ 972, 83; Chen et al. 2020, ICML
(arXiv:2002.05709); Della Valle et al. 2006, Nature 444, 1050; Dimple et al. 2023, ApJL 949, L22;
Dimple et al. 2024, ApJ 974, 55; Dinatolo et al. 2026, arXiv:2607.03541; Fynbo et al. 2006, Nature
444, 1047; Garcia-Cifuentes et al. 2023, ApJ 951, 4; Gehrels et al. 2006, Nature 444, 1044; Hakkila
et al. 2015, ApJ 815, 134; Jespersen et al. 2020, ApJL 896, L20; Kaneko et al. 2015, MNRAS 452, 824;
Kouveliotou et al. 1993, ApJ 413, L101; Levan et al. 2024, Nature 626, 737; Levan et al. 2026,
arXiv:2607.26133; Li & Mao 2022, ApJ 928, 152; Li et al. 2026, arXiv:2601.14137; Lien et al. 2016,
ApJ 829, 7; Lu et al. 2012, ApJ 756, 112; Maccary et al. 2026, arXiv:2603.15531; Negro et al. 2025,
ApJ 981, 14; Rastinejad et al. 2022, Nature 612, 223; Scargle et al. 2013, ApJ 764, 167; Troja et
al. 2022, Nature 612, 228; Ukwatta et al. 2010, ApJ 711, 1073; Yang et al. 2022, Nature 612, 232;
Yang et al. 2026, arXiv:2609.20787; Zhang et al. 2026, ApJL 1001, L3.
