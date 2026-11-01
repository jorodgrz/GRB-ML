# Reading notes

One entry per paper in `papers/`. Each entry says what the paper claims that this project
uses, where in the paper it was checked, and whether that supports our use. Text was extracted
with `pdftotext` from the arXiv versions listed in `papers/README.md`; quotes are from those.

Reading method (2026-11-01): for each paper we read the abstract, the conclusions or summary,
and every passage about the burst or claim we rely on (found by searching the text), not every
page. Papers marked "full" were read in full. Verdicts:
- **supports**: the paper says what we use it for.
- **qualifies**: supports it with caveats that matter for us (stated).
- **conflicts**: disagrees with our use (stated, and acted on).

## Anchors: long GRBs from mergers

### Gehrels et al. 2006, Nature 444, 1044 (GRB 060614)
- Claim used: 060614 is a long burst without a supernova that does not fit the collapsar picture.
- Checked: abstract. "its ~10^2 s duration groups it with long GRBs, while its temporal lag and
  peak luminosity fall entirely within the short GRB subclass. Moreover, very deep optical
  observations exclude an accompanying supernova ... poses a challenge to both a collapsar and
  merging NS interpretation".
- Verdict: qualifies. In 2006 the authors did not claim a merger; they proposed a new class.
  The merger reading comes later (Yang et al. 2015, Jin et al. 2015, Yang et al. 2022).

### Gal-Yam et al. 2006, Nature 444, 1053 (GRB 060614)
- Claim used: no supernova for 060614.
- Checked: HST limits section. Upper limit on synthesized 56Ni of 8 x 10^-4 Msun, "more than two
  orders of magnitude less than the typical amount synthesized by long GRB/SNe"; any supernova
  "would be fainter than any SN ever observed".
- Verdict: supports (no supernova). The paper argues for a "novel explosive process", not
  specifically a merger.

### Troja et al. 2022, Nature 612, 228 (GRB 211211A)
- Claim used: 211211A comes from a compact-object merger.
- Checked: abstract and the supernova section. Not in a star-forming region; late imaging
  "rules out any bright supernova ... a luminous SN similar to SN 1998bw is excluded out to
  z~0.8" (negligible dust on the line of sight). Title: "A nearby long gamma-ray burst from a
  merger of compact objects".
- Verdict: supports.

### Rastinejad et al. 2022, Nature 612, 223 (GRB 211211A)
- Claim used: kilonova after 211211A; no supernova.
- Checked: abstract and supernova limits. "we report the discovery of a likely kilonova
  associated with the nearby (350 Mpc), minute-duration GRB 211211A. The kilonova implies that
  the progenitor is a compact object merger". NOT limit at 17.7 d rules out a supernova to
  "a factor of > 200 fainter than the proto-type GRB-SN 1998bw"; "rules out any known GRB
  supernova (SN) at z = 0.076".
- Verdict: supports. Note the word "likely" for the kilonova.

### Yang et al. 2022, Nature 612, 232 (GRB 211211A)
- Claim used: 211211A is a merger-type (Type I) burst.
- Checked: abstract. Argues that multiple criteria, not duration alone, classify GRBs, and
  places 060614 and 211211A in the Type I (merger) category.
- Verdict: supports.

## Anchors: short GRBs with a kilonova

### Tanvir et al. 2013, Nature 500, 547 (GRB 130603B)
- Claim used: kilonova after 130603B.
- Checked: abstract. "Here we report strong evidence for such an event accompanying SGRB
  130603B. If this simplest interpretation of the data is correct, it provides (i) support for
  the compact object merger hypothesis of SGRBs".
- Verdict: supports, stated conditionally by the authors ("if this simplest interpretation").

### Berger et al. 2013, ApJ 774, L23 (GRB 130603B)
- Claim used: kilonova after 130603B.
- Checked: abstract. HST near-IR excess, mF160W = 25.8 +/- 0.2 AB at 9.4 d versus an afterglow
  expectation fainter than 29.3; V - H > 1.9 mag; ejecta mass about 0.03-0.08 Msun. "The presence
  of a kilonova provides the strongest evidence to date that short GRBs are produced by compact
  object mergers".
- Verdict: supports.

### Della Valle et al. 2006, Nature 444, 1050 (GRB 060614)
- Claim used: 060614 had no bright supernova.
- Checked: abstract, light-curve and discussion passages. Deep R-band monitoring from 15 h; the
  authors propose "a new kind of massive stars death", distinct from both classes.
- Verdict: qualifies. Supports "no supernova"; their interpretation is a massive-star death,
  not a merger.

### Fynbo et al. 2006, Nature 444, 1047 (GRBs 060505 and 060614)
- Claim used: no supernova in 060505 and 060614.
- Checked: abstract and dust discussion. "no SN emission accompanied these long-duration
  bursts, down to limits hundreds of times fainter than the archetypal SN 1998bw ... and fainter
  than any Type Ic SN ever observed"; early UV detections rule out significant dust for 060614.
- Verdict: supports (no supernova, not hidden by dust).

### Yang et al. 2015, Nat. Commun. 6, 7323 (GRB 060614)
- Claim used: kilonova (macronova) candidate in 060614.
- Checked: abstract. Near-infrared bump "inconsistent with even the weakest known supernova"
  that "can arise from a Li-Paczynski macronova ... If this interpretation is correct GRB 060614
  arose from a compact binary merger".
- Verdict: supports, conditionally ("possible", "if this interpretation is correct").

### Jin et al. 2015, ApJ 811, L22 (GRB 060614)
- Claim used: macronova light curve for 060614.
- Checked: abstract and results. Extracts the macronova component; lists two macronovae known
  at the time (130603B, 060614); rate estimate about 16 Gpc^-3 yr^-1.
- Verdict: supports (same team as Yang et al. 2015; not independent of it).

### Berger et al. 2005, Nature 438, 988 (GRB 050724)
- Claim used: 050724 occurred in an old elliptical galaxy without current star formation.
- Checked: abstract and host section. Radio afterglow ties it to an elliptical (E2) galaxy at
  z = 0.257, stellar population older than about 1 Gyr, star formation < 0.03 Msun/yr at the burst
  position; consistent with delayed compact-binary mergers.
- Verdict: supports. Note: Berger et al. treat 050724 as a short burst; its long BAT T90
  (about 99 s) comes from soft extended emission after a short spike.

### Rossi et al. 2014, A&A 572, A47 (GRB 050219A)
- Claim used (by Yang+26 and Levan+26): quiescent host galaxy.
- Checked: abstract, host analysis, conclusions. Most probable host is a 3 Gyr-old early-type
  galaxy at z = 0.211 with very low specific star formation (about 6 x 10^-12 /yr). But the
  authors' own conclusion is that 050219A "might be the first known long burst to explode in a
  quiescent early-type galaxy", with "the only requirement being an episode of high-mass
  star-formation", i.e. a massive-star origin. They also state the host was chosen by a
  chance-probability criterion (association not certain). No supernova limit is reported.
- Verdict: qualifies. The data (quiescent host) support the 2026 merger classification, but the
  original authors interpret a massive star, and there is no supernova limit. 050219A's merger
  status rests on its host galaxy alone. Flagged to the user.

### Levan et al. 2024, Nature 626, 737 (GRB 230307A)
- Claim used: kilonova after 230307A (GBM-only anchor).
- Checked: abstract. JWST spectroscopy at 29 and 61 d shows a 2.15 micron line interpreted as
  tellurium and a very red mid-IR source from lanthanides; title "JWST detection of heavy
  neutron capture elements in a compact object merger".
- Verdict: supports.

### Yang et al. 2024, Nature 626, 742 (GRB 230307A)
- Claim used: kilonova after 230307A.
- Checked: abstract. "A lanthanide-rich kilonova in the aftermath of a long gamma-ray burst";
  confirms the kilonova resembles AT2017gfo and follows it to late times.
- Verdict: supports.

### Sun et al. 2023, arXiv:2307.05689 (GRB 230307A)
- Claim used: 230307A from a compact-star merger.
- Checked: title and abstract ("Magnetar emergence in a peculiar gamma-ray burst from a compact
  star merger").
- Verdict: supports. Journal version not checked.

### Levan et al. 2023, Nat. Astron. 7, 976 (GRB 191019A)
- Claim used: merger origin of 191019A.
- Checked: abstract. T90 = 64.4 +/- 4.5 s; within about 100 pc of the nucleus of a > 1 Gyr old
  galaxy at z = 0.248; "lack of evidence for star formation and deep limits on any supernova
  emission make a massive star origin difficult to reconcile"; suggest formation "via dynamical
  interactions in the dense nucleus".
- Verdict: supports.

### Stratta et al. 2025, ApJ 979, 159 (GRB 191019A)
- Claim used: kilonova evidence for 191019A.
- Checked: abstract. Kilonova plus afterglow fits better than afterglow alone; kilonova like
  AT2017gfo, ejecta about 0.06 Msun; finds a normal circumburst density (n0 about 1 cm^-3),
  "suggesting the long duration of GRB 191019A was intrinsic rather than due to jet interaction
  with a dense external medium".
- Verdict: supports. Relevant for us: the long duration is intrinsic, so 191019A's light curve
  is a fair merger example (not stretched by its environment).

### Lu et al. 2022, ApJL 931, L23 (GRB 211227A)
- Claim used: merger origin of 211227A.
- Checked: abstract and Sec. 4. Short hard spike plus soft extended emission, about 84 s;
  no supernova (a SN 1998bw-like event would have been detected for negligible extinction);
  large offset; "we propose that GRB 211227A originates from a compact star merger"; any
  kilonova would be "too faint to be detected".
- Verdict: supports. No kilonova was detected; the case rests on missing supernova, offset and
  prompt emission.

### Ferro et al. 2023, A&A 678, A142 (GRB 211227A)
- Claim used: independent view of 211227A.
- Checked: abstract, Sec. 6.5.2, conclusions. Confirm 211227A "as a short GRB with extended
  emission"; host consistent with short-GRB hosts; SN 1998bw-like supernovae at z = 0.228 would
  have been well above their limits for negligible absorption; absence of a counterpart "likely
  due to ... a peculiarly faint kilonova".
- Verdict: supports.

### Lamb et al. 2019, ApJ 883, 48 (GRB 160821B)
- Claim used: kilonova after 160821B.
- Checked: abstract. z = 0.162; late optical and near-IR excess "fainter than AT2017gfo ... well
  explained by a kilonova" with dynamical ejecta (1.0 +/- 0.6) x 10^-3 Msun.
- Verdict: supports.

### Troja et al. 2019, MNRAS (GRB 160821B)
- Claim used: kilonova after 160821B.
- Checked: abstract. Kilonova with rapid reddening "similar to AT2017gfo" and low near-IR
  luminosity; ejecta mass < 0.006 Msun; consistent with a binary neutron star merger.
- Verdict: supports (independent team from Lamb et al.).

## Anchors: short-GRB kilonova candidates (shown on maps only)

### Fong et al. 2021, ApJ 906, 127 (GRB 200522A)
- Claim used: 200522A is a kilonova candidate, undecided.
- Checked: abstract. Counterpart 8-17 times more luminous than the GW170817 kilonova; color and
  luminosity "cannot be explained by standard radioactive heating alone"; two scenarios: a
  luminous (possibly magnetar-boosted) kilonova, or forward and reverse shocks from a narrow jet.
- Verdict: supports our "candidate, undecided" label.

### Jin et al. 2020, Nat. Astron. 4, 77 (GRB 070809)
- Claim used: kilonova candidate after 070809.
- Checked: abstract and host passage. Red optical excess at about 0.47 d (source frame)
  interpreted as a kilonova. Two host candidates: an edge-on spiral at z = 0.2187 (chance
  probability about 10 %) and an early-type galaxy at z = 0.473 (about 2.5 %), "but the
  difference" is not decisive.
- Verdict: qualifies. The distance, and so the kilonova luminosity, depends on an uncertain host
  (also why Skobe et al. 2026 exclude it). Our "candidate" label is right.

## Anchors: short collapsar (GBM only, not in the BAT evaluation)

### Ahumada et al. 2021, Nat. Astron. 5, 917 (GRB 200826A)
- Claim used: 200826A is a collapsar despite a short duration.
- Checked: abstract. Rest-frame T90 = 0.65 s; excess at rest-frame 16.5 d "cannot be explained as
  an underlying kilonova ... but is consistent with being the supernova"; "confirms a collapsar
  origin".
- Verdict: supports.

### Zhang et al. 2021, Nat. Astron. 5, 911 (GRB 200826A)
- Claim used: same.
- Checked: abstract and discussion. Prompt properties inconsistent with a merger; Gemini i-band
  bump at 25.45 +/- 0.15 mag "could be consistent with a supernova".
- Verdict: supports (supernova evidence called "possible" here; Ahumada et al. and Rossi et al.
  are firmer).

### Rossi et al. 2022, ApJ 932, 1 (GRB 200826A)
- Claim used: 200826A has a supernova.
- Checked: abstract and conclusions. "We conclude that GRB 200826A is a typical collapsar event in
  the low tail of the duration distribution of LGRBs".
- Verdict: supports.

## Anchors: collapsars with a supernova

For each burst the claim used is the same: a supernova was detected, with spectra, so the burst
comes from a collapsar.

### Pian et al. 2006, Nature 442, 1011 and Campana et al. 2006, Nature 442, 1008 (GRB 060218)
- Checked: abstracts. Type Ic SN 2006aj with spectra (Pian); shock breakout seen in X-rays
  (Campana). An X-ray flash with very low energy.
- Verdict: supports. 060218 is excluded from evaluation anyway (D6).

### Starling et al. 2011, MNRAS 411, 2792 (GRB 100316D)
- Checked: abstract. SN 2010bh; "an important addition to the currently sparse sample of
  spectroscopically confirmed GRB-SNe".
- Verdict: supports.

### Xu et al. 2013, ApJ 776, 98 and Melandri et al. 2014, A&A 567, A29 (GRB 130427A)
- Checked: abstracts. Broad-lined Type Ic SN 2013cq; "Photometric and spectroscopic observations
  revealed the presence of the type Ic SN 2013cq" (Melandri). Very energetic burst
  (Eiso about 9.6 x 10^53 erg).
- Verdict: supports (two independent teams).

### Cano et al. 2017b, A&A 605, A107 (GRB 161219B)
- Checked: abstract and results. Optical spectroscopy of SN 2016jca; about 0.25 mag fainter than
  SN 1998bw.
- Verdict: supports.

### Izzo et al. 2019, Nature 565, 324 (GRB 171205A)
- Checked: abstract. Multi-epoch spectroscopy of SN 2017iuk with features at about 100,000 km/s
  in the first day (jet cocoon).
- Verdict: supports.

### Hu et al. 2021, A&A 646, A50 (GRB 190829A)
- Checked: abstract. SN 2019oyw "is of Type Ic-BL"; spectroscopic and photometric properties
  consistent with SN 1998bw. Also compares with 180728A.
- Verdict: supports.

### Melandri et al. 2012, A&A 547, A82 (GRB 120422A)
- Checked: abstract. Photometric and spectroscopic observations of the Type Ic SN 2012bz
  (z = 0.283), TNG and VLT, 4-36 d after the burst.
- Verdict: supports.

### GCN 18213 (GRB 150818A)
- Checked: full circular. GTC spectrum at 11.4 d shows broad features of a Type Ic-BL
  supernova near maximum, at the host redshift z = 0.282.
- Verdict: supports. Only a GCN circular, no refereed spectroscopic paper found; Cano et al.
  2017 grade B.

### Rossi et al. 2026, A&A 708, A60 (GRB 180728A)
- Checked: abstract. SN 2018fip; "dense photometric and spectroscopic follow-up of the afterglow
  and the SN up to 80 days".
- Verdict: supports.

### Klose et al. 2019, A&A 622, A138 (GRBs 120714B, 130831A)
- Checked: abstract. "In two cases (GRB 120714B/SN 2012eb at z = 0.398 and GRB 130831A/SN 2013fu
  at z = 0.479) additional VLT spectroscopy of the associated SNe revealed a photospheric
  expansion velocity at maximum light of about 40 000 and 20 000 km/s".
- Verdict: supports. (The other two bursts in the paper, 071112C and 111228A, are not anchors.)

### Berger et al. 2011, ApJ 743, 204 (GRB 091127)
- Checked: abstract. Host-subtracted spectrum at the supernova peak shows broad features: "This
  establishes unambiguously that GRB 091127 was accompanied by a broad-lined Type Ic SN".
- Verdict: supports.

### Belkin et al. 2024, MNRAS 527, 11507 (GRB 201015A)
- Checked: abstract. Spectra in the decay phase show broad lines, "identified this supernova as a
  type Ic-BL"; "the 27th SN/GRB confirmed by both photometric and spectroscopic observations".
- Verdict: supports.

### Della Valle et al. 2006b, ApJ 642, L103 (GRB 050525A)
- Checked: abstract. Light-curve bump (SN 2005nc) and "A spectrum obtained about 20 d
  (rest-frame) after the GRB resembles the spectrum of SN 1998bw obtained close to maximum".
- Verdict: supports.

### Jin et al. 2013, ApJ 774, 114 (GRB 081007)
- Checked: abstract. "GRB 081007 also shows a spectroscopically confirmed supernova, SN 2008hw,
  which resembles SN 1998bw in its absorption features".
- Verdict: supports.

### Sparre et al. 2011, ApJ 735, L24 (GRB 101219B)
- Checked: abstract. X-shooter spectra at 16.4 and 36.7 d "display clear bumps closely
  resembling those of the broad-lined type-Ic SN 1998bw if placed at z = 0.55".
- Verdict: supports.

### Cano et al. 2014, A&A 568, A19 (GRBs 130215A, 130831A)
- Checked: abstract and footnote. SN 2013ez: spectrum at 16.1 d with an "unusually low expansion
  velocity of about 4000-6350 km/s, the lowest ever measured for a GRB-SN". SN 2013fu: the paper
  presents photometry only and cites Klose et al. for its spectroscopy.
- Verdict: supports (a supernova was seen in spectra). Note: SN 2013ez is an unusual, slow
  GRB-SN; still a massive-star explosion.

### Schneider et al. 2026, arXiv:2609.35697 (GRB 240825A)
- Claim used: 240825A is a collapsar; its supernova was hidden by dust.
- Checked: abstract and the method-systematics passage. JWST/NIRSpec at 66.5 d; a point source with
  broad features like SN 1998bw, about 10-15 % of the NIRSpec flux; A_V = 1.37 +/- 0.08 mag along
  the line of sight; the luminosity "remains sensitive to the host subtraction and template
  assumptions", and "the systematic variation arising from alternative transient or galaxy
  templates is expected to dominate the formal sampling uncertainty".
- Verdict: supports, with the authors' own caveat on systematics. Preprint.

### Gupta et al. 2025, arXiv:2508.00142 (GRB 240825A)
- Claim used: 240825A favors a collapsar.
- Checked: abstract and introduction. Most prompt properties (energetics, Amati relation, lag) fit
  a collapsar; no bright supernova to r > 25.0 at 17.6 d; massive star-forming host with a large
  offset; "most likely originated from a massive star collapse, possibly with the associated SN
  heavily obscured or intrinsically faint". GBM T90 about 4 s (50-300 keV).
- Verdict: supports. (An earlier web-search summary said this paper links 240825A to a kilonova;
  that is wrong. The paper mentions kilonovae only for other bursts.)

## Not used as anchors, but cited for the decision

### Srinivasaragavan et al. 2023, ApJL 949, L39 (GRB 221009A)
- Checked: abstract. "Though not conclusive, we find moderate evidence (K_Bayes = 10^1.2) for the
  presence of an additional component arising from an associated supernova, SN 2022xiw", fainter
  than SN 1998bw (< 67 % at 99 % confidence).
- Verdict: our earlier description ("disputed, Srinivasaragavan vs Blanchard") was wrong; this
  paper leans toward a faint supernova. Decision D12 wording corrected.

### Blanchard et al. 2024 (arXiv:2308.14197) (GRB 221009A)
- Checked: abstract. JWST spectra reveal "an ordinary supernova", slightly fainter than SN 1998bw;
  nickel mass about 0.09 Msun; very low-metallicity host.
- Verdict: 221009A is a collapsar. It is not an anchor because its BAT window is flagged (D7).

### Michalowski et al. 2018, A&A 616, A169 (GRB 111005A, merger_long_disputed)
- Checked: abstract. No supernova despite near- and mid-IR observations 1-9 d after the burst,
  "reaching about 20 times fainter than other SNe associated with GRBs"; twice-solar metallicity;
  "suggest that GRB 111005A represents a different rare" class of explosion.
- Verdict: supports "no supernova"; the authors do not claim a merger. Consistent with our
  "disputed" label (Levan+26 L-Merger, Yang+26 uncertain).

### Wang et al. 2024, arXiv:2409.12613 (GRB 230812B)
- Checked: title, abstract, summary. A three-second burst with a supernova, seen by GRID; poses a
  challenge to collapsar jet timescales.
- Verdict: background only (no BAT data).

### Yang et al. 2026b, arXiv:2605.23818 (GRB 260310A)
- Checked: abstract. "a nearby long-duration GRB at z about 0.153 associated with a broad-lined
  Type Ic supernova"; off-axis jet.
- Verdict: supports our statement that 260310A is a collapsar. Not BAT, not an anchor.

## Samples that define anchors and rates

### Yang et al. 2026, arXiv:2609.20787 (preprint)
- Claims used: Groups A/B/C; Gold and Silver samples; rate.
- Checked: abstract, Sec. 2 (group definitions), Table 1 (all rows for our anchors), Sec. III
  (per-burst discussion), Sec. IV.1-IV.2 (Gold/Silver definitions, quoted in decision D12).
  Rate: "From our fiducial sample, we derive a volumetric rate, not corrected for beaming, of
  R = (0.5 +/- 0.2) Gpc^-3 yr^-1"; "consistent with several compact binary merger channels".
- Verdict: supports. Volume-limited Swift sample, z <~ 0.35, Feb 2005 - Jan 2025.

### Levan et al. 2026, arXiv:2607.26133 (preprint, submitted to MNRAS)
- Claims used: L-Merger, L-Weak and Collapsar classes; fractions; rates.
- Checked: abstract, Sec. 2 (classes; criterion f_1998bw < 0.26 from the 2-sigma lower limit of
  the Type Ic supernova luminosity distribution), Table 1, appendix tables (every row for our
  anchors), rates section. "similar (on-axis) rates for short GRBs and supernova-less long GRBs of
  about 0.5-2.5 Gpc^-3 yr^-1, although ... our sample may be about 50 % complete"; "about 30-70 % of
  all z < 0.3 Swift long GRBs may arise from mergers" (if supernova-less long GRBs are mergers).
- Verdict: supports. Internal inconsistency noted: 051109B and 210104A have different classes in
  two of its tables.

### Kang et al. 2025, A&A 698, A250
- Checked: abstract, Table 1. Merger-driven long GRB sample (060614, 211211A, 230307A, 060505,
  211227A); "a probable universal linear correlation across merger-driven LGRBs" in
  energy-hardness-duration.
- Verdict: supports as context. Possible later comparison: their correlation is a prompt-emission
  test we could check on our candidates.

### Skobe et al. 2026, ApJ 1009, 50
- Checked: abstract, sample table, exclusions. Nine GRBs with kilonovae; five of nine hosts show
  tidal features; excludes 070809 and 080503 for uncertain hosts.
- Verdict: supports our "candidate" label for 070809.

## Context: kilonovae and merger-driven long GRBs

### Ristic et al. 2026, ApJL (arXiv:2509.03003)
- Checked: abstract. The kilonova-like emission of 211211A and 230307A "are also consistent with
  nucleosynthesis originating from a collapsar scenario", reproduced with a single weak r-process
  component; challenges the merger interpretation of a red evolution.
- Verdict: counterpoint to two of our anchors (211211A in BAT; 230307A GBM only). Not adopted by
  either 2026 sample paper. Keep in mind when interpreting results: if collapsars can make
  kilonova-like emission, "merger-like light curve" and "merger" are not the same thing.

### Rossi et al. 2020, MNRAS 493, 3379
- Checked: abstract and Sec. 4. Compares short-GRB counterparts with AT2017gfo. On Gao et al.
  (2017)'s candidates 050724, 070714B and 061006: their luminosities at about 1 d are more than ten
  times the predicted kilonova values; for 061006 the late flattening "is due to the contribution
  from the host (D'Avanzo et al. 2009)".
- Verdict: supports our statement that the 061006 kilonova claim is disputed.

### Nicholl & Andreoni 2024, arXiv:2410.18274 (review)
- Checked: the kilonova-candidates section. Lists 050724, 070714B and 061006 (and 200522A) as
  "over-luminous" candidates that may need magnetar energy; "Most of these candidates consist of
  only one or a few data points".
- Verdict: supports our reason for not using 061006 and 070714B as anchors.

### Jespersen et al. 2020, ApJL 896, L20 (main reference)
- Checked earlier (2026-10-31) in full for the method: T100 windows, four bands, normalization,
  zero padding, Fourier amplitudes, t-SNE perplexity 30. Reproduced in src/baseline_jespersen.py.
- Verdict: supports D2-D5 and the baseline.

### Garcia-Cifuentes et al. 2023, ApJ 951, 4
- Checked: Sec. 2-2.1 and the extended-emission tables (earlier); energy caveat re-read now:
  "light curves pre-processed by the Swift pipeline should only be considered for energies in the
  interval between 15 and 150 keV" (mask transparent above 150 keV, calibration source lines at
  26.3 and 59.5 keV), yet they "decided to use the data from the four bands ... following
  Jespersen et al. (2020)".
- Verdict: supports D3 as documented (we also use all four bands and record the caveat).

### Zhu et al. 2025, MNRAS 541, 3236 (source of compare_only)
- Checked: method section and candidate list. Unsupervised t-SNE (perplexity 5) and UMAP on
  prompt parameters of 29 three-episode GBM bursts, then a Gaussian mixture model.
- Verdict: supports how we use it (comparison only). Their method differs from ours: hand-built
  prompt parameters, GBM, a pre-selected three-episode sample.

### Zhu et al. 2026, arXiv:2604.19182 (accepted, ApJ)
- Checked: abstract. t-SNE/UMAP on 366 GBM bursts with precursor emission; diagnostic EPI
  separates Type I (EPI > 6.2) from Type II.
- Verdict: context only; applies only to bursts with a precursor.

### Zhu et al. 2025b, A&A 702, A173
- Checked: abstract. t-SNE/UMAP on rest-frame prompt parameters: two clusters; all
  supernova-associated GRBs, including 200826A, fall in the collapsar cluster.
- Verdict: context only (needs redshifts, unlike our method).

### Tan et al. 2025, arXiv:2504.06616
- Checked: abstract. Light-curve criterion for type IL GRBs; 5 found in GBM data 2014-2024:
  230307A, 211211A, 200914A, 200311A, 170228A.
- Verdict: context. Note: three of these (200914A, 200311A, 170228A) are also Zhu et al. 2025
  candidates, i.e. two groups' independent GBM selections overlap. Useful for the GBM extension.

### Wang et al. 2025, arXiv:2407.02376
- Checked: abstract. Proposes "type IL" for long-duration merger bursts; prompt emission of three
  episodes (precursor, main emission, extended emission).
- Verdict: context; defines the term used by Tan and Zhu.

### Guidorzi et al. 2024, A&A 690, A261
- Checked: abstract. Variability from 64 ms BAT and GBM light curves; "high variability
  (V >~ 0.1), low luminosity Liso <~ 10^51 erg/s and short MVT (<~ 0.1 s) could be a good indicator
  for a compact binary merger origin".
- Verdict: context. A possible extra diagnostic for our candidates (needs redshifts).

### Majumder et al. 2026, arXiv:2606.31627 (Astra-CLR)
- Checked: abstract. Contrastive learning on 2.1 million ZTF light curves using partial light
  curves as asymmetric views ("contrasting shorter sequences against longer ones").
- Verdict: context. Their views use cropping, which we do not use; relevant if we revisit D9.

## Instruments

### Gehrels et al. 2004 (Swift mission), Barthelmy et al. 2005, SSRv 120, 143 (BAT)
- Checked: abstracts. BAT: coded-aperture mask, CdZnTe detectors, "operates over the 15-150 keV
  energy range", 1.4 sr half-coded field of view.
- Verdict: supports. Note: our fourth band (100-350 keV) extends beyond the 15-150 keV design
  range; see D3 and Garcia-Cifuentes et al. 2023.

### Meegan et al. 2009, ApJ 702, 791 (GBM)
- Checked: abstract and overview. 12 NaI and 2 BGO detectors.
- Verdict: reference for the planned GBM extension.

### Dalessi et al. 2025, arXiv:2507.12637 and GCN 33551 (GRB 230307A, GBM)
- Checked: GCN 33551 in full; Dalessi et al. data-quality section: rates above about 60k counts/s
  cause dead time and pulse pile-up.
- Verdict: supports the bad-time intervals recorded in anchors.csv.

## Methods used in the code

### Kouveliotou et al. 1993, ApJ 413, L101 (scanned; read as page images)
- Checked: pages 1-2. BATSE (> 25 keV), 222 bursts; dip in the T90 distribution fitted at
  T90 = 1.2 +/- 0.4 s, "rounded to the next integer bin edge, is 2.0 s".
- Verdict: supports the 2 s convention (D8). Note: derived for BATSE; the best dividing line for
  BAT's softer band is not given here.

### Chen et al. 2020, ICML (SimCLR)
- Checked: Sec. 4.2 and Table 5. "even when nonlinear projection is used, the layer before the
  projection head, h, is still much better (>10%) than the layer after"; Table 5 (l2-normalized):
  temperature 0.05: 59.7 %, 0.1: 64.4 %, 0.5: 60.7 %, 1: 58.0 % top-1.
- Verdict: supports D10 (rank on h; temperature 0.1). Note: tuned on ImageNet, not GRBs.

### van der Maaten & Hinton 2008, JMLR 9, 2579-2605 (t-SNE); McInnes et al. 2018 (UMAP)
- Checked: abstracts. Method references.
- Verdict: supports use for visualization only.

### Loshchilov & Hutter 2017 (AdamW); Ba et al. 2016 (layer norm); Hendrycks & Gimpel 2016
### (GELU); Yu & Koltun 2015 (dilated convolutions); He et al. 2015 (residual networks)
- Checked: abstracts. Each defines a component of src/encoder.py (optimizer, ChannelNorm,
  activation, dilated residual blocks).
- Verdict: method references; no claim beyond the definitions is used.

### Pedregosa et al. 2011, JMLR 12, 2825 (scikit-learn); Paszke et al. 2019 (PyTorch)
- Checked: abstracts. Software references.
- Verdict: method references.

### Rougier et al. 2014, PLoS Comput Biol 10, e1003833
- Checked earlier in full (figure rules in src/plotstyle.py).
- Verdict: supports.

### Cano et al. 2017, Adv. Astron. 2017, 8929054 (GRB-SN review)
- Checked: grade definitions (Sec. 1 footnote) and Table 3 (every row from 2005 on).
- Verdict: supports the D12 collapsar list.

### Lien et al. 2016, ApJ 829, 7 (Third BAT GRB catalog)
- Checked: data-products and duration sections (earlier, and the T100 passage now). Durations from
  batgrbproduct "include T100, T90, and T50, which correspond to the durations that contain 100%,
  90%, and 50% of the burst emission"; mask-weighted light curves; catalog flux table includes the
  100-350 keV band.
- Verdict: supports D1 and D5 (we use the catalog T100 as the window).

