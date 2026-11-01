# Papers

Local copies of the papers this project uses or has consulted. The PDFs are not in git
(copyright and size, about 310 MB). Re-download them from the links below.

Every arXiv ID was checked against the title and first author with the arXiv API
(export.arxiv.org) on 2026-10-31 (the 13 original entries) or 2026-11-01 (the rest). On
2026-11-01 the latest arXiv version of every preprint was also checked; the copies here are the
latest versions on that date. A dated arXiv API search of submissions from 2026-09-01 to
2026-11-01 (GRB with kilonova, merger, supernova/progenitor, or machine-learning terms) was
run on 2026-11-01; only the entries dated 2026-09 or later here came out of it as relevant. Journal
references were checked with the arXiv API or Crossref.

"How it was used" below records the reading level when each paper was added. On 2026-11-01
every paper was re-read for the claims we use (abstract, conclusions, and every passage on the
relevant burst or method), with quotes and verdicts in `papers/NOTES.md`. That file supersedes
the "abstract" and "reference only" labels below. Levels:
- **read**: the relevant sections, tables or code were read and checked by us.
- **abstract**: only the abstract (and title/authors) was checked.
- **reference only**: found in a literature search and downloaded; not yet read.

## Method and data

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| Jespersen2020_2005.13554.pdf | Jespersen et al. 2020, ApJL 896, L20, [arXiv:2005.13554](https://arxiv.org/abs/2005.13554) | t-SNE on Swift/BAT 64 ms, 4-band light curves; preprocessing we follow (D2-D4); main reference | read (Sec. 2; baseline reproduction) |
| GarciaCifuentes2023_2304.08666.pdf | Garcia-Cifuentes et al. 2023, ApJ 951, 4, [arXiv:2304.08666](https://arxiv.org/abs/2304.08666) | Same method extended to July 2022; extended-emission candidates; ClassiPyGRB code | read (Sec. 2; EE tables) |
| Chen2020_SimCLR_2002.05709.pdf | Chen et al. 2020, ICML, [arXiv:2002.05709](https://arxiv.org/abs/2002.05709) | SimCLR contrastive learning; our encoder (D9, D10): NT-Xent loss, temperature (Table 5), ranking on h before the projection head (Sec. 4.2) | read (cited sections) |
| Lien2016_1606.01956.pdf | Lien et al. 2016, ApJ 829, 7, [arXiv:1606.01956](https://arxiv.org/abs/1606.01956) | Third Swift/BAT GRB catalog; data products and T90/T100 definitions (D5) | read (data products, durations) |
| Kouveliotou1993_ApJ413L101.pdf | Kouveliotou et al. 1993, ApJ 413, L101, [ADS](https://articles.adsabs.harvard.edu/pdf/1993ApJ...413L.101K) | Short/long GRB division near T90 = 2 s (D8 ranking cut) | reference for the 2 s cut |
| Rougier2014_PLoSCompBiol.pdf | Rougier, Droettboom & Bourne 2014, PLoS Comput Biol 10, e1003833, [PLOS](https://doi.org/10.1371/journal.pcbi.1003833) | Figure design rules used in `src/plotstyle.py` | read |

## Merger-origin long GRBs: samples and machine learning

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| Yang2026_2609.20787.pdf | Yang, Troja et al. 2026, [arXiv:2609.20787](https://arxiv.org/abs/2609.20787) (preprint) | Systematic Swift search for supernova-less long GRBs (Feb 2005 - Jan 2025, z <~ 0.35). Gold and Silver samples; with Levan+26 they define the D12 consensus anchors. Volumetric rate (0.5 +/- 0.2) Gpc^-3 yr^-1 (not beaming corrected), relevant for the population-synthesis comparison | read (Table 1, Sec. III, Sec. IV.1-IV.2; Gold/Silver lists checked in the PDF) |
| Levan2026_2607.26133.pdf | Levan et al. 2026, [arXiv:2607.26133](https://arxiv.org/abs/2607.26133) (preprint, MNRAS submitted) | Progenitor classes of Swift GRBs at z < 0.5. L-Merger list (with Yang+26 defines the D12 consensus anchors); L-Merger fraction 0.43 +/- 0.11 of z < 0.3 Swift long GRBs; on-axis rates (lower limits) for the population-synthesis comparison | read (Sec. 2, Table 1, appendix tables, rates; L-Merger list checked in the PDF) |
| Zhu2025_2506.08675.pdf | Zhu et al. 2025, MNRAS 541, 3236, doi:10.1093/mnras/staf954, [arXiv:2506.08675](https://arxiv.org/abs/2506.08675) | Unsupervised: t-SNE (perplexity 5) and UMAP on prompt-emission parameters of 29 three-episode Fermi/GBM bursts, then Gaussian mixture clustering. Source of the six `compare_only` candidates | read (method section, candidate list) |
| Kang2025_2505.10165.pdf | Kang et al. 2025, A&A 698, A250, [arXiv:2505.10165](https://arxiv.org/abs/2505.10165) | Merger-driven long GRB sample (060614, 211211A, 230307A, 060505, 211227A) and an energy-hardness-duration relation | read (Table 1) |
| Tan2025_2504.06616.pdf | Tan et al. 2025, [arXiv:2504.06616](https://arxiv.org/abs/2504.06616) | Light-curve criterion for "type IL" (merger-origin long) GRBs in GBM data | downloaded 2026-10-31; reading depth not recorded |
| Wang2025_2407.02376.pdf | Wang et al. 2025, [arXiv:2407.02376](https://arxiv.org/abs/2407.02376) | Defines the type IL subclass from GRB 211211A and 230307A | downloaded 2026-10-31; reading depth not recorded |
| Ristic2026_2509.03003.pdf | Ristic et al. 2026, ApJL, [arXiv:2509.03003](https://arxiv.org/abs/2509.03003) | Argues the kilonova-like emission of 211211A and 230307A can come from collapsars (counterpoint to our anchors) | abstract |
| Zhu2026_2604.19182.pdf | Zhu et al. 2026, [arXiv:2604.19182](https://arxiv.org/abs/2604.19182) (accepted, ApJ) | t-SNE/UMAP on 366 GBM bursts with precursors; a prompt-emission diagnostic (EPI) separating merger and collapsar bursts; checked on Swift bursts | abstract |
| Zhu2025b_2509.08224.pdf | Zhu et al. 2025, A&A 702, A173, [arXiv:2509.08224](https://arxiv.org/abs/2509.08224) | t-SNE/UMAP on rest-frame prompt-emission parameters; two clusters; all supernova bursts (including 200826A) fall in the collapsar cluster | abstract |
| Guidorzi2024_2409.01644.pdf | Guidorzi et al. 2024, A&A 690, A261, [arXiv:2409.01644](https://arxiv.org/abs/2409.01644) | Variability vs luminosity from 64 ms BAT and GBM light curves; high variability with low luminosity as a possible merger indicator | abstract |
| Majumder2026_2606.31627.pdf | Majumder et al. 2026, [arXiv:2606.31627](https://arxiv.org/abs/2606.31627) | Astra-CLR: contrastive self-supervised learning on ZTF light curves (not GRBs); closest method to our encoder | abstract |
| Schneider2026_2609.35697.pdf | Schneider et al. 2026, [arXiv:2609.35697](https://arxiv.org/abs/2609.35697) (preprint) | GRB 240825A: no supernova in deep ground-based data, but JWST finds a dust-obscured one. Caution for supernova-less classifications; 240825A is a collapsar_sn anchor (D12) | abstract |
| Fynbo2006_astro-ph_0608313.pdf | Fynbo et al. 2006, Nature 444, 1047, [arXiv:astro-ph/0608313](https://arxiv.org/abs/astro-ph/0608313) | No supernova in GRB 060505 and 060614 | reference only |
| Michalowski2018_1610.06928.pdf | Michalowski et al. 2018, A&A 616, A169, [arXiv:1610.06928](https://arxiv.org/abs/1610.06928) | GRB 111005A, no supernova (merger_long_disputed) | reference only |

## Individual anchors

| File | Reference | Anchor | How it was used |
|---|---|---|---|
| Rastinejad2022_2204.10864.pdf | Rastinejad et al. 2022, Nature 612, 223, [arXiv:2204.10864](https://arxiv.org/abs/2204.10864) | 211211A kilonova (merger_long) | downloaded 2026-10-31; reading depth not recorded |
| Levan2023_2307.02098.pdf | Levan et al. 2024, Nature 626, 737 (online 2023), [arXiv:2307.02098](https://arxiv.org/abs/2307.02098) | 230307A JWST kilonova (merger_long, GBM only) | downloaded 2026-10-31; reading depth not recorded |
| Dalessi2025_2507.12637.pdf | Dalessi et al. 2025, [arXiv:2507.12637](https://arxiv.org/abs/2507.12637) | 230307A Fermi-GBM analysis, bad time intervals | downloaded 2026-10-31; reading depth not recorded |
| GCN33551_Dalessi2023.txt | Dalessi (Fermi GBM team) 2023, [GCN Circular 33551](https://gcn.nasa.gov/circulars/33551) | 230307A GBM bad time intervals (NaI na 2.5-7.5 s, BGO b1 2.5-11.0 s) | read |
| Levan2023_191019A_2303.12912.pdf | Levan et al. 2023, Nat. Astron. 7, 976, [arXiv:2303.12912](https://arxiv.org/abs/2303.12912) | 191019A, dynamical merger origin (merger_long, D12 Gold) | abstract (journal reference checked with Crossref) |
| Stratta2025_2412.04059.pdf | Stratta et al. 2025, ApJ 979, 159, [arXiv:2412.04059](https://arxiv.org/abs/2412.04059) | 191019A kilonova evidence | title and journal reference only |
| Lu2022_2201.06395.pdf | Lu et al. 2022, ApJL 931, L23, [arXiv:2201.06395](https://arxiv.org/abs/2201.06395) | 211227A, merger origin (merger_long tentative, D12 Silver) | abstract |
| Ferro2023_2309.03000.pdf | Ferro et al. 2023, A&A 678, A142, [arXiv:2309.03000](https://arxiv.org/abs/2309.03000) | 211227A, faint kilonova | reference only |
| Fong2021_2008.08593.pdf | Fong et al. 2021, ApJ 906, 127, [arXiv:2008.08593](https://arxiv.org/abs/2008.08593) | 200522A: luminous kilonova or reverse shock, undecided (merger_short_kn_candidate) | abstract (journal reference checked with Crossref) |
| Jin2020_1901.06269.pdf | Jin et al. 2020, Nat. Astron. 4, 77, [arXiv:1901.06269](https://arxiv.org/abs/1901.06269) | 070809 kilonova (merger_short_kn_candidate) | abstract (journal reference checked with Crossref) |
| Cano2017_1604.03549.pdf | Cano et al. 2017, Adv. Astron. 2017, 8929054, [arXiv:1604.03549](https://arxiv.org/abs/1604.03549) | Review and graded table (A-E) of all GRB-supernova associations to 2016; used to find spectroscopic (grade A/B) GRB-SNe with BAT data | read (Table 3 and grade definitions) |
| Berger2011_1106.3073.pdf | Berger et al. 2011, ApJ 743, 204, [arXiv:1106.3073](https://arxiv.org/abs/1106.3073) | 091127 / SN 2009nz spectroscopic classification (collapsar_sn) | abstract |
| Klose2019_1808.02710.pdf | Klose et al. 2019, A&A 622, A138, [arXiv:1808.02710](https://arxiv.org/abs/1808.02710) | 120714B / SN 2012eb and 130831A / SN 2013fu with VLT spectroscopy (collapsar_sn) | abstract |
| Belkin2024_2401.03579.pdf | Belkin et al. 2024, MNRAS 527, 11507, [arXiv:2401.03579](https://arxiv.org/abs/2401.03579) | 201015A: SN Ic-BL, photometric and spectroscopic (collapsar_sn) | abstract |
| Rossi2026_2601.04179.pdf | Rossi et al. 2026, A&A 708, A60, [arXiv:2601.04179](https://arxiv.org/abs/2601.04179) | 180728A / SN 2018fip, photometric and spectroscopic follow-up (collapsar_sn) | abstract |
| Gupta2025_2508.00142.pdf | Gupta et al. 2025, [arXiv:2508.00142](https://arxiv.org/abs/2508.00142) | 240825A: prompt emission and host favor a collapsar; no bright SN from the ground (collapsar_sn, with Schneider et al. 2026) | abstract |
| GCN18213.txt | GTC team 2015, [GCN Circular 18213](https://gcn.nasa.gov/circulars/18213) | 150818A: spectroscopic confirmation of the SN (Ic-BL) | read |
| Lamb2019_1905.02159.pdf | Lamb et al. 2019, ApJ 883, 48, [arXiv:1905.02159](https://arxiv.org/abs/1905.02159) | 160821B kilonova (merger_short_kn) | reference only |
| Troja2019_1905.01290.pdf | Troja et al. 2019, MNRAS, doi:10.1093/mnras/stz2255, [arXiv:1905.01290](https://arxiv.org/abs/1905.01290) | 160821B kilonova (merger_short_kn) | reference only |
| Rossi2022_2105.03829.pdf | Rossi et al. 2022, ApJ 932, 1, [arXiv:2105.03829](https://arxiv.org/abs/2105.03829) | 200826A short collapsar and its supernova | reference only |
| Wang2024_2409.12613.pdf | Wang et al. 2024, [arXiv:2409.12613](https://arxiv.org/abs/2409.12613) | 230812B, second short-duration burst with a supernova (GRID); possible future short_collapsar anchor (not BAT) | reference only |
| Yang2026b_260310A_2605.23818.pdf | Yang et al. 2026b, ApJL in press, [arXiv:2605.23818](https://arxiv.org/abs/2605.23818) | GRB 260310A has a broad-lined Type Ic supernova, so it is a collapsar (not a merger candidate); GBM only | abstract |

## Kilonova samples and reviews

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| Skobe2026_2604.06586.pdf | Skobe et al. 2026, ApJ 1009, 50, [arXiv:2604.06586](https://arxiv.org/abs/2604.06586) | Nine GRBs with kilonovae; excludes 070809 and 080503 (uncertain hosts) | read (sample table, exclusions) |
| Rossi2020_1901.05792.pdf | Rossi et al. 2020, MNRAS 493, 3379, [arXiv:1901.05792](https://arxiv.org/abs/1901.05792) | Short GRB afterglows vs AT2017gfo; disputes the 061006 kilonova | reference only |
| Nicholl2024_2410.18274.pdf | Nicholl & Andreoni 2024, [arXiv:2410.18274](https://arxiv.org/abs/2410.18274) | Review; lists archival kilonova candidates (050724, 061006, 070714B) | reference only |

## Papers that establish the anchors

Downloaded 2026-11-01 so that every anchor in `anchors/anchors.csv` has its discovery or
classification paper here. Journal references from the arXiv API or Crossref; "journal version
not checked" means neither had one.

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| Tanvir2013_1306.4971.pdf | Tanvir et al. 2013, Nature 500, 547-549 (2013), [arXiv:1306.4971](https://arxiv.org/abs/1306.4971) | 130603B kilonova (merger_short_kn) | reference only |
| Berger2013_1306.3960.pdf | Berger et al. 2013, ApJ 774, L23 (2013), [arXiv:1306.3960](https://arxiv.org/abs/1306.3960) | 130603B kilonova (merger_short_kn) | reference only |
| Troja2022_2209.03363.pdf | Troja et al. 2022, Nature 612, 228-231 (2022), [arXiv:2209.03363](https://arxiv.org/abs/2209.03363) | 211211A merger origin and kilonova (merger_long) | reference only |
| Yang2022_2204.12771.pdf | Yang et al. 2022, Nature 612, 232-235 (2022), [arXiv:2204.12771](https://arxiv.org/abs/2204.12771) | 211211A merger origin (merger_long) | reference only |
| Gehrels2006_astro-ph_0610635.pdf | Gehrels et al. 2006, Nature 444, 1044-1046 (2006), [arXiv:astro-ph/0610635](https://arxiv.org/abs/astro-ph/0610635) | 060614, a long burst that fits neither class (merger_long) | reference only |
| GalYam2006_astro-ph_0608257.pdf | Gal-Yam et al. 2006, Nature 444, 1053-1055 (2006), [arXiv:astro-ph/0608257](https://arxiv.org/abs/astro-ph/0608257) | 060614, no supernova (merger_long) | reference only |
| DellaValle2006_astro-ph_0608322.pdf | Della Valle et al. 2006, Nature 444, 1050-1052 (2006), [arXiv:astro-ph/0608322](https://arxiv.org/abs/astro-ph/0608322) | 060614, no bright supernova (merger_long) | reference only |
| Yang2015_1503.07761.pdf | Yang et al. 2015, Nature Communications 6, 7323 (2015), [arXiv:1503.07761](https://arxiv.org/abs/1503.07761) | 060614 kilonova (macronova) candidate (merger_long) | reference only |
| Jin2015_1507.07206.pdf | Jin et al. 2015, ApJ 811, L22 (2015), [arXiv:1507.07206](https://arxiv.org/abs/1507.07206) | 060614 kilonova light curve (merger_long) | reference only |
| Berger2005_astro-ph_0508115.pdf | Berger et al. 2005, Nature 438, 988-990 (2005), [arXiv:astro-ph/0508115](https://arxiv.org/abs/astro-ph/0508115) | 050724, elliptical host (merger_long) | reference only |
| Rossi2014_1409.0017.pdf | Rossi et al. 2014, A&A 572, A47 (2014), [arXiv:1409.0017](https://arxiv.org/abs/1409.0017) | 050219A, quiescent host (merger_long) | reference only |
| Yang2024_2308.00638.pdf | Yang et al. 2024, Nature 626, 742-745 (2024), [arXiv:2308.00638](https://arxiv.org/abs/2308.00638) | 230307A kilonova (merger_long, GBM only) | reference only |
| Sun2023_2307.05689.pdf | Sun et al. 2023, journal version not checked, [arXiv:2307.05689](https://arxiv.org/abs/2307.05689) | 230307A, merger with magnetar (merger_long, GBM only) | reference only |
| Ahumada2021_2105.05067.pdf | Ahumada et al. 2021, Nature Astronomy 5, 917-927 (2021), [arXiv:2105.05067](https://arxiv.org/abs/2105.05067) | 200826A short collapsar (short_collapsar) | reference only |
| Zhang2021_2105.05021.pdf | Zhang et al. 2021, Nature Astronomy 5, 911-916 (2021), [arXiv:2105.05021](https://arxiv.org/abs/2105.05021) | 200826A short collapsar (short_collapsar) | reference only |
| Pian2006_astro-ph_0603530.pdf | Pian et al. 2006, Nature 442, 1011-1013 (2006), [arXiv:astro-ph/0603530](https://arxiv.org/abs/astro-ph/0603530) | 060218 / SN 2006aj (collapsar_sn, D6) | reference only |
| Campana2006_astro-ph_0603279.pdf | Campana et al. 2006, Nature 442, 1008-1010 (2006), [arXiv:astro-ph/0603279](https://arxiv.org/abs/astro-ph/0603279) | 060218 shock breakout (collapsar_sn, D6) | reference only |
| Starling2011_1004.2919.pdf | Starling et al. 2011, MNRAS 411, 2792-2803 (2010), [arXiv:1004.2919](https://arxiv.org/abs/1004.2919) | 100316D / SN 2010bh (collapsar_sn) | reference only |
| Xu2013_1305.6832.pdf | Xu et al. 2013, ApJ 776, 98 (2013), [arXiv:1305.6832](https://arxiv.org/abs/1305.6832) | 130427A / SN 2013cq (collapsar_sn) | reference only |
| Melandri2014_1404.6654.pdf | Melandri et al. 2014, A&A 567, A29 (2014), [arXiv:1404.6654](https://arxiv.org/abs/1404.6654) | 130427A / SN 2013cq (collapsar_sn) | reference only |
| Cano2017b_1704.05401.pdf | Cano et al. 2017b, A&A 605, A107 (2017), [arXiv:1704.05401](https://arxiv.org/abs/1704.05401) | 161219B / SN 2016jca (collapsar_sn) | reference only |
| Izzo2019_1901.05500.pdf | Izzo et al. 2019, Nature 565, 324-327 (2019), [arXiv:1901.05500](https://arxiv.org/abs/1901.05500) | 171205A / SN 2017iuk (collapsar_sn) | reference only |
| Hu2021_2009.04021.pdf | Hu et al. 2021, A&A 646, A50 (2021), [arXiv:2009.04021](https://arxiv.org/abs/2009.04021) | 190829A / SN 2019oyw (collapsar_sn) | reference only |
| Melandri2012_1206.5532.pdf | Melandri et al. 2012, A&A 547, A82 (2012), [arXiv:1206.5532](https://arxiv.org/abs/1206.5532) | 120422A / SN 2012bz (collapsar_sn) | reference only |
| DellaValle2006b_astro-ph_0604109.pdf | Della Valle et al. 2006b, ApJ 642, L103-L106 (2006), [arXiv:astro-ph/0604109](https://arxiv.org/abs/astro-ph/0604109) | 050525A / SN 2005nc (collapsar_sn) | reference only |
| Jin2013_1306.4585.pdf | Jin et al. 2013, ApJ 774, 114 (2013), [arXiv:1306.4585](https://arxiv.org/abs/1306.4585) | 081007 / SN 2008hw (collapsar_sn) | reference only |
| Sparre2011_1105.0422.pdf | Sparre et al. 2011, ApJ 735, L24 (2011), [arXiv:1105.0422](https://arxiv.org/abs/1105.0422) | 101219B / SN 2010ma, spectroscopic (collapsar_sn) | reference only |
| Cano2014_1405.3114.pdf | Cano et al. 2014, A&A 568, A19 (2014), [arXiv:1405.3114](https://arxiv.org/abs/1405.3114) | 130215A / SN 2013ez and 130831A / SN 2013fu (collapsar_sn) | reference only |
| Srinivasaragavan2023_2303.12849.pdf | Srinivasaragavan et al. 2023, ApJL 949, L39 (2023), [arXiv:2303.12849](https://arxiv.org/abs/2303.12849) | 221009A: faint or no supernova (why 221009A is not an anchor, D12) | reference only |
| Blanchard2024_2308.14197.pdf | Blanchard et al. 2024, journal version not checked, [arXiv:2308.14197](https://arxiv.org/abs/2308.14197) | 221009A: JWST supernova (why 221009A is disputed, D12) | reference only |

## Instruments

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| Gehrels2004_astro-ph_0405233.pdf | Gehrels et al. 2004, AIP Conference Proceedings 727, 637-641 (2004), [arXiv:astro-ph/0405233](https://arxiv.org/abs/astro-ph/0405233) | Swift mission | reference only |
| Barthelmy2005_astro-ph_0507410.pdf | Barthelmy et al. 2005, Space Science Reviews 120, 143-164 (2005), [arXiv:astro-ph/0507410](https://arxiv.org/abs/astro-ph/0507410) | Swift/BAT instrument (our light curves) | reference only |
| Meegan2009_0908.0450.pdf | Meegan et al. 2009, ApJ 702, 791-804 (2009), [arXiv:0908.0450](https://arxiv.org/abs/0908.0450) | Fermi/GBM instrument (planned extension) | reference only |

## Machine-learning methods used in the code

| File | Reference | Why it matters here | How it was used |
|---|---|---|---|
| McInnes2018_UMAP_1802.03426.pdf | McInnes et al. 2018, journal version not checked, [arXiv:1802.03426](https://arxiv.org/abs/1802.03426) | UMAP (project rule: maps across seeds; used by Zhu et al.) | reference for a method we use |
| Loshchilov2017_AdamW_1711.05101.pdf | Loshchilov & Hutter 2017, journal version not checked, [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | AdamW optimizer (D10) | reference for a method we use |
| Ba2016_LayerNorm_1607.06450.pdf | Ba et al. 2016, journal version not checked, [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) | Layer normalization (ChannelNorm in src/encoder.py, N2) | reference for a method we use |
| Hendrycks2016_GELU_1606.08415.pdf | Hendrycks & Gimpel 2016, journal version not checked, [arXiv:1606.08415](https://arxiv.org/abs/1606.08415) | GELU activation (src/encoder.py) | reference for a method we use |
| Yu2015_Dilated_1511.07122.pdf | Yu & Koltun 2015, journal version not checked, [arXiv:1511.07122](https://arxiv.org/abs/1511.07122) | Dilated convolutions (D10) | reference for a method we use |
| He2015_ResNet_1512.03385.pdf | He et al. 2015, journal version not checked, [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | Residual blocks (D10) | reference for a method we use |
| Pedregosa2011_sklearn_1201.0490.pdf | Pedregosa et al. 2011, Journal of Machine Learning Research (2011), [arXiv:1201.0490](https://arxiv.org/abs/1201.0490) | scikit-learn (t-SNE, PCA, nearest neighbors) | reference for a method we use |
| Paszke2019_PyTorch_1912.01703.pdf | Paszke et al. 2019, journal version not checked, [arXiv:1912.01703](https://arxiv.org/abs/1912.01703) | PyTorch (encoder training) | reference for a method we use |
| vanderMaaten2008_tSNE_JMLR.pdf | van der Maaten & Hinton 2008, JMLR 9, 2579-2605, [JMLR](https://www.jmlr.org/papers/volume9/vandermaaten08a/vandermaaten08a.pdf) | t-SNE (baseline and latent maps) | reference for a method we use |

## Other sources (data and web pages, not PDFs)

- Swift GRB table, https://swift.gsfc.nasa.gov/archive/grb_table/ (snapshot
  `data/raw/catalogs/swift_grb_table_20261031.txt`).
- BAT GRB Catalog durations table (Lien et al. 2016; snapshot
  `data/raw/catalogs/batgrbcat_summary_burst_durations_20261031.txt`).
- Jespersen et al. 2020 Table 1 from VizieR J/ApJ/896/L20 (CfA mirror; snapshot
  `data/raw/catalogs/jespersen2020/table1_vizier_20261031.tsv`).
- HEASARC TAP table `fermigbrst` (GBM triggers), https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync.
- Swift archive pipeline products, https://heasarc.gsfc.nasa.gov/FTP/swift/data/obs/.
- ClassiPyGRB code (Garcia-Cifuentes et al. 2023), https://github.com/KenethGarcia/ClassiPyGRB
  (`_swift.py`, Fourier step).
- AAS Graphics Guide, https://journals.aas.org/graphics-guide.
- Okabe & Ito color-blind palette, https://jfly.uni-koeln.de/color/ (used in `src/plotstyle.py`).

Not downloaded: Wong 2011, Nature Methods 8, 441 (color-blind palette; paywalled).

## Removed (2026-11-01)

Removed after the reading pass because nothing in the project uses them (no anchor, decision,
method or planned step). Notes on them were dropped from `papers/NOTES.md`.

- Rastinejad2021_2101.03175.pdf: short-GRB kilonova limits catalog; no anchor or decision uses it.
- Rastinejad2025_2409.02158.pdf: kilonova ejecta modeling; not used.
- Singh2026_2512.23354.pdf: kilonova and progenitor modeling; not used.
- Strain2026_2604.26135.pdf: preliminary research note; not used.
- Yadav2026_2609.17507.pdf: radio limits on merger-driven GRBs; not used.
- Troja2023_2305.18531.pdf: review; its candidate lists are covered by Cano 2017, Yang+26, Levan+26.
- Page2006_astro-ph_0512358.pdf: GRB 050911, not an anchor (excluded by Yang+26).
- Ofek2007_astro-ph_0703192.pdf: GRB 060505, no BAT pipeline files; Fynbo 2006 covers it.
- GCN44208.txt: GRB 260310A monitoring; superseded by Yang et al. 2026b.
