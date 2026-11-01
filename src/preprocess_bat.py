"""Preprocess Swift/BAT pipeline light curves (decisions D1, D3, D4, D5, D6; see Decisions in README.md).

For every burst in data/raw/swift_bat/manifest.csv with both files present:
1. Read sw<obsid>bevms.lc.gz (D1: 64 ms, 4 bands, mask-weighted, background-subtracted,
   count/s). TIME is converted to bin start using TIMEPIXR.
2. Cut to the BAT GRB Catalog T100 window (D5). Catalog times are relative to the catalog
   trigger time, so the window is converted through absolute Swift MET to the light-curve
   TRIGTIME. Every 64 ms bin that overlaps [T100_start, T100_stop) is kept (the catalog time
   grid can be offset from ours by a fraction of a bin, e.g. 0.288 s = 4.5 bins for 130603B,
   so selecting by bin start alone can drop the edge bins).
   Bursts without a catalog T100 are not processed (listed in bat_t100_skipped.csv).
3. Convert rates to counts per bin (rate x TIMEDEL). All four bands are kept (D3).
4. Normalization factor (D4) = sum of counts over the window and all four bands. Stored, not
   applied, so the raw counts stay available.
5. No sample cuts. Quality flags are recorded for later decisions:
   - missing_bins: bins in the window with RATE == 0 and ERROR == 0 in all bands (no data)
   - gap_bins: 64 ms bins absent from the light curve inside the window (time gaps)
   - large_trig_shift: catalog and light-curve trigger times differ by more than 1 s
   - window_outside_lc: part of the T100 window lies outside the light-curve time range
   - nonpositive_norm: total counts <= 0 (possible for faint mask-weighted bursts)
   - short_window: fewer than 3 bins in the window (Garcia-Cifuentes et al. 2023 removed these)
   - excluded_from_evaluation: anchor excluded by a decision (D6: GRB 060218)

Outputs (data/processed/, not in git):
  bat_t100.npz          counts and errors (all bins stacked, shape [N_bins_total, 4], counts per
                        64 ms bin), t_start (s since light-curve TRIGTIME, bin start), offsets
                        (start index of each burst, length n_bursts + 1), band_lo/band_hi (keV)
  bat_t100_meta.csv     one row per processed burst: identifiers, windows, T90s, normalization, flags
  bat_t100_skipped.csv  bursts not processed, with the reason

Usage: .venv/bin/python src/preprocess_bat.py
"""
import csv
from pathlib import Path

import numpy as np
from astropy.io import fits

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BAT_DIR = RAW / "swift_bat"
CATALOGS = RAW / "catalogs"
OUT = ROOT / "data" / "processed"
EXPECTED_BANDS = [(15.0, 25.0), (25.0, 50.0), (50.0, 100.0), (100.0, 350.0)]
MIN_BINS = 3
EXCLUDED_FROM_EVALUATION = {"060218": "D6"}


def latest(pattern):
    files = sorted(CATALOGS.glob(pattern))
    if not files:
        raise FileNotFoundError(f"no {pattern} in {CATALOGS}; run src/fetch_bat_catalog.py first")
    return files[-1]


def read_batcat_durations(path):
    """Trigger ID -> catalog row. Times are relative to the catalog trigger MET.

    Format notes (checked 2026-10-31): '|'-separated; values may be 'N/A'; three rows have
    no trigger ID (GRB160623A, GRB070125, GRB060123); GRB200324A has an extra empty field.
    """
    def num(x):
        return float(x) if x not in ("N/A", "") else np.nan

    out = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or not line.strip():
                continue
            p = [x.strip() for x in line.split("|")]
            if len(p) < 2 or not p[1].isdigit():
                continue
            p = p[:3] + [x for x in p[3:] if x != ""]
            vals = (p + ["N/A"] * 11)[:11]
            out[int(p[1])] = {
                "grb_batcat": p[0].removeprefix("GRB"),
                "trig_met_batcat": num(vals[2]),
                "t100_start": num(vals[3]), "t100_stop": num(vals[4]),
                "t90_start": num(vals[5]), "t90_stop": num(vals[6]),
            }
    return out


def read_swift_table_t90(path):
    """GRB name -> BAT T90 text from the Swift GRB table (GCN-based; may contain '~')."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        return {r["GRB"].strip(): (r.get("BAT T90 [sec]") or "").strip()
                for r in csv.DictReader(fh, delimiter="\t")}


def process_burst(obsid, cat):
    lc_path = BAT_DIR / obsid / f"sw{obsid}bevms.lc.gz"
    with fits.open(lc_path) as h:
        hdr = h["RATE"].header
        d = h["RATE"].data
        trig = float(hdr["TRIGTIME"])
        dtbin = float(hdr["TIMEDEL"])
        timepixr = float(hdr.get("TIMEPIXR", 0.0))
        bands = [(float(a), float(b)) for a, b in zip(h["EBOUNDS"].data["E_MIN"],
                                                      h["EBOUNDS"].data["E_MAX"])]
        t_start = np.asarray(d["TIME"], float) - timepixr * dtbin - trig
        rate = np.atleast_2d(np.asarray(d["RATE"], float))
        err = np.atleast_2d(np.asarray(d["ERROR"], float))
        units = (hdr.get("TUNIT2"), hdr.get("FLUXMETH"), hdr.get("HDUCLAS2"))
    if bands != EXPECTED_BANDS:
        raise ValueError(f"unexpected bands {bands}")
    if abs(dtbin - 0.064) > 1e-9:
        raise ValueError(f"TIMEDEL = {dtbin}, expected 0.064")

    # Catalog window -> absolute MET -> seconds since light-curve TRIGTIME.
    shift = cat["trig_met_batcat"] - trig
    w0, w1 = cat["t100_start"] + shift, cat["t100_stop"] + shift
    t90_0, t90_1 = cat["t90_start"] + shift, cat["t90_stop"] + shift

    sel = (t_start + dtbin > w0 + 1e-6) & (t_start < w1 - 1e-6)  # bin overlaps window
    counts = rate[sel] * dtbin
    cerr = err[sel] * dtbin
    missing = (rate[sel] == 0).all(1) & (err[sel] == 0).all(1)
    outside = (w0 < t_start[0] - 1e-6) or (w1 > t_start[-1] + dtbin + 1e-6)
    lo = np.clip(w0, t_start[0], t_start[-1] + dtbin)
    hi = np.clip(w1, t_start[0], t_start[-1] + dtbin)
    expected = int(np.ceil((hi - lo) / dtbin - 1e-6)) + 1 if hi > lo else 0  # overlapping bins
    gap_bins = max(expected - int(sel.sum()) - 1, 0)  # -1: edge-alignment allowance
    norm = float(counts.sum())
    meta = {
        "obsid": obsid, "trigtime_met_s": f"{trig:.6f}",
        "trig_shift_batcat_s": f"{shift:.3f}",
        "t100_start_s": f"{w0:.3f}", "t100_stop_s": f"{w1:.3f}", "t100_s": f"{w1 - w0:.3f}",
        "t90_batcat_s": f"{t90_1 - t90_0:.3f}" if np.isfinite(t90_0) else "",
        "n_bins": int(sel.sum()), "missing_bins": int(missing.sum()), "gap_bins": gap_bins,
        "norm_counts": f"{norm:.6g}",
        "counts_15_25": f"{counts[:, 0].sum():.6g}", "counts_25_50": f"{counts[:, 1].sum():.6g}",
        "counts_50_100": f"{counts[:, 2].sum():.6g}", "counts_100_350": f"{counts[:, 3].sum():.6g}",
        "flag_missing_bins": int(missing.any()),
        "flag_gap_bins": int(gap_bins > 0),
        "flag_window_outside_lc": int(outside),
        "flag_large_trig_shift": int(abs(shift) > 1.0),
        "flag_nonpositive_norm": int(norm <= 0),
        "flag_short_window": int(sel.sum() < MIN_BINS),
        "rate_unit": units[0], "fluxmeth": units[1], "hduclas2": units[2],
    }
    return t_start[sel], counts, cerr, meta


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(BAT_DIR / "manifest.csv", newline="") as fh:
        manifest = list(csv.DictReader(fh))
    batcat_path = latest("batgrbcat_summary_burst_durations_*.txt")
    table_path = latest("swift_grb_table_*.txt")
    batcat = read_batcat_durations(batcat_path)
    t90_table = read_swift_table_t90(table_path)
    print(f"inputs: {manifest and 'data/raw/swift_bat/manifest.csv'}, "
          f"{batcat_path.relative_to(ROOT)}, {table_path.relative_to(ROOT)}")

    metas, skipped = [], []
    all_t, all_c, all_e, offsets = [], [], [], [0]
    for row in manifest:
        base = {"grb": row["grb"], "trigger": row["trigger"], "obsid": row["obsid"]}
        if not (row["lc"] in ("downloaded", "cached") and row["gti"] in ("downloaded", "cached")):
            skipped.append({**base, "reason": f"files not available (lc={row['lc']}, gti={row['gti']})"})
            continue
        cat = batcat.get(int(row["trigger"]))
        if cat is None:
            skipped.append({**base, "reason": "trigger not in BAT GRB Catalog (D5)"})
            continue
        if not (np.isfinite(cat["t100_start"]) and np.isfinite(cat["t100_stop"])
                and np.isfinite(cat["trig_met_batcat"])):
            skipped.append({**base, "reason": "BAT GRB Catalog T100 is N/A (D5)"})
            continue
        try:
            t, c, e, meta = process_burst(row["obsid"], cat)
        except Exception as err:
            skipped.append({**base, "reason": f"{type(err).__name__}: {err}"})
            continue
        meta = {"grb": row["grb"], "grb_batcat": cat["grb_batcat"], "trigger": row["trigger"],
                **meta, "t90_swift_table_s": t90_table.get(row["grb"], ""),
                "excluded_from_evaluation": EXCLUDED_FROM_EVALUATION.get(row["grb"], "")}
        metas.append(meta)
        all_t.append(t); all_c.append(c); all_e.append(e)
        offsets.append(offsets[-1] + len(t))

    np.savez_compressed(
        OUT / "bat_t100.npz",
        counts=np.concatenate(all_c).astype(np.float32),
        errors=np.concatenate(all_e).astype(np.float32),
        t_start=np.concatenate(all_t),
        offsets=np.asarray(offsets, np.int64),
        band_lo=np.array([b[0] for b in EXPECTED_BANDS]),
        band_hi=np.array([b[1] for b in EXPECTED_BANDS]),
    )
    with open(OUT / "bat_t100_meta.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(metas[0]))
        w.writeheader(); w.writerows(metas)
    with open(OUT / "bat_t100_skipped.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["grb", "trigger", "obsid", "reason"])
        w.writeheader(); w.writerows(skipped)

    print(f"processed: {len(metas)}  skipped: {len(skipped)}")
    reasons = {}
    for s in skipped:
        key = s["reason"].split(" (lc=")[0]
        reasons[key] = reasons.get(key, 0) + 1
    for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  skipped, {k}: {v}")
    for flag in ("flag_missing_bins", "flag_gap_bins", "flag_window_outside_lc",
                 "flag_large_trig_shift", "flag_nonpositive_norm", "flag_short_window"):
        print(f"  {flag}: {sum(m[flag] for m in metas)}")


if __name__ == "__main__":
    main()
