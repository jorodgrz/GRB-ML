"""Smoke test.

1. Fetch the Swift/BAT pipeline 64 ms, 4-band light curve (bevms.lc) and burst GTI file
   (bevbu.gti) for GRB 211211A, and plot all four bands with the pipeline T90 interval.
2. Check that gdt-fermi can locate the GBM trigger for GRB 230307A (no data download).

Downloads are cached in data/raw/ and never re-downloaded if present.
Failed downloads are appended to data/raw/failed_downloads.log.

Usage: python src/smoke_test.py [--skip-gbm]
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

from plotstyle import DOUBLE_COLUMN_IN, OKABE_ITO, apply_style, plt, save_figure

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FAIL_LOG = RAW / "failed_downloads.log"

# GRB 211211A = Swift/BAT trigger 1088940. Source: GCN BAT position notice
# (https://gcn.gsfc.nasa.gov/other/1088940.swift), trigger 2021-12-11 13:09:59.60 UT.
OBSID = "01088940000"
OBS_MONTH = "2021-12"
FILES = {"lc": f"sw{OBSID}bevms.lc.gz", "gti": f"sw{OBSID}bevbu.gti.gz"}
GBM_TRIGGER = "230307656"  # GRB 230307A, HEASARC fermigbrst


def log_failure(what, err):
    RAW.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    with open(FAIL_LOG, "a") as fh:
        fh.write(f"{now}\t{what}\t{type(err).__name__}: {err}\n")


def fetch_bat():
    outdir = RAW / "swift_bat" / OBSID
    outdir.mkdir(parents=True, exist_ok=True)
    missing = [f for f in FILES.values() if not (outdir / f).exists()]
    if missing:
        from gdt.missions.swift.bat.finders import BatDataProductsFtp

        try:
            finder = BatDataProductsFtp(OBSID[:-3], OBS_MONTH)  # finder appends '000'
            finder.get(str(outdir), missing)
        except Exception as err:
            log_failure(f"swift_bat {OBSID} {missing}", err)
            raise
    for f in FILES.values():
        if not (outdir / f).exists():
            err = FileNotFoundError(f)
            log_failure(f"swift_bat {OBSID} {f}", err)
            raise err
    return {k: outdir / v for k, v in FILES.items()}


def read_lightcurve(path):
    """Read bevms.lc. Returns bin edges (s since trigger), rates, errors, bands, header info."""
    with fits.open(path) as hdul:
        hdr = hdul["RATE"].header
        d = hdul["RATE"].data
        trig = hdr["TRIGTIME"]
        dtbin = hdr["TIMEDEL"]
        # TIMEPIXR: 0.0 means TIME is the bin start, 0.5 the bin center (batbinevt docs).
        start = d["TIME"] - hdr.get("TIMEPIXR", 0.0) * dtbin - trig
        eb = hdul["EBOUNDS"].data
        info = {
            "trigtime_met_s": float(trig),
            "timedel_s": float(dtbin),
            "timepixr": float(hdr.get("TIMEPIXR", 0.0)),
            "rate_unit": hdr.get("TUNIT2"),
            "fluxmeth": hdr.get("FLUXMETH"),
            "hduclas2": hdr.get("HDUCLAS2"),
            "backapp": hdr.get("BACKAPP"),
            "timesys": hdr.get("TIMESYS"),
            "creator": hdr.get("CREATOR"),
        }
        bands = [(float(lo), float(hi)) for lo, hi in zip(eb["E_MIN"], eb["E_MAX"])]
        return start, start + dtbin, np.array(d["RATE"]), np.array(d["ERROR"]), bands, info


def read_t90(path):
    """Return (start, stop) in MET seconds from the GTI_T90 extension of bevbu.gti."""
    with fits.open(path) as hdul:
        ext = hdul["GTI_T90"]
        return float(ext.data["START"][0]), float(ext.data["STOP"][0])


def plot(paths):
    t_lo, t_hi, rate, err, bands, info = read_lightcurve(paths["lc"])
    t90_start, t90_stop = (x - info["trigtime_met_s"] for x in read_t90(paths["gti"]))
    t90 = t90_stop - t90_start
    xlim = (-20.0, 100.0)  # display window, s since trigger
    sel = (t_hi > xlim[0]) & (t_lo < xlim[1])
    band_str = ", ".join(f"{lo:g}–{hi:g}" for lo, hi in bands)
    print(f"LC: {len(t_lo)} bins, TIMEDEL={info['timedel_s']*1e3:.0f} ms, "
          f"TIMEPIXR={info['timepixr']}, unit={info['rate_unit']}, bands: {band_str} keV")
    print(f"T90 = {t90:.2f} s, [{t90_start:.3f}, {t90_stop:.3f}] s since trigger")

    apply_style()
    fig, axes = plt.subplots(len(bands), 1, figsize=(DOUBLE_COLUMN_IN, 6.0), sharex=True)
    edges = np.append(t_lo[sel], t_hi[sel][-1])
    for i, ax in enumerate(axes):
        r, e = rate[sel, i], err[sel, i]
        ax.fill_between(edges, np.append(r - e, r[-1] - e[-1]), np.append(r + e, r[-1] + e[-1]),
                        step="post", color="0.75", lw=0, label=r"$\pm1\sigma$")
        ax.stairs(r, edges, color=OKABE_ITO["black"], lw=0.5, label="Rate")
        ax.axvspan(t90_start, t90_stop, color=OKABE_ITO["orange"], alpha=0.12, lw=0)
        for x in (t90_start, t90_stop):
            ax.axvline(x, color=OKABE_ITO["vermillion"], ls="--", lw=0.8)
        ax.axhline(0, color="0.4", lw=0.5, ls=":")
        ax.text(0.97, 0.88, f"{bands[i][0]:.0f}–{bands[i][1]:.0f} keV",
                transform=ax.transAxes, ha="right", va="top",
                bbox=dict(fc="white", ec="none", pad=1.0))
    axes[0].plot([], [], color=OKABE_ITO["vermillion"], ls="--", lw=0.8,
                 label=f"$T_{{90}}$ interval ({t90:.2f} s)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, borderaxespad=0)
    for ax in axes:
        ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
        ax.set_ylim(top=ax.get_ylim()[1] * 1.12)  # headroom for the band label
    axes[-1].set_xlim(*xlim)
    axes[-1].set_xlabel("Time since BAT trigger (s)")
    fig.supylabel("Mask-weighted rate (count s$^{-1}$)", fontsize=9)
    fig.get_layout_engine().set(h_pad=0.0, hspace=0.0)  # stacked panels, shared x axis

    caption = (
        f"Swift/BAT light curve of GRB 211211A (obsID {OBSID}) from the BAT pipeline product "
        f"sw{OBSID}bevms.lc, in four energy bands, with {info['timedel_s']*1e3:.0f} ms bins. "
        "Rates are mask-weighted and background-subtracted by the pipeline "
        f"(FLUXMETH={info['fluxmeth']}, HDUCLAS2={info['hduclas2']}). "
        "Grey shading is the 1-sigma uncertainty from the ERROR column. "
        f"Dashed lines and orange shading mark the pipeline T90 interval from the GTI_T90 "
        f"extension of sw{OBSID}bevbu.gti: {t90_start:.3f} to {t90_stop:.3f} s, "
        f"T90 = {t90:.2f} s. Time zero is the BAT trigger time "
        f"(TRIGTIME = {info['trigtime_met_s']:.3f} s Swift MET, {info['timesys']})."
    )
    data = {"t_start_s": t_lo[sel], "t_stop_s": t_hi[sel]}
    for i, (lo, hi) in enumerate(bands):
        data[f"rate_{lo:.0f}_{hi:.0f}keV"] = rate[sel, i]
        data[f"err_{lo:.0f}_{hi:.0f}keV"] = err[sel, i]
    out = save_figure(
        fig, "lightcurve_grb211211a", caption,
        inputs=[paths["lc"], paths["gti"]], script=__file__,
        parameters={"display_window_s": xlim, "energy_bands_keV": bands, **info, "t90_start_s": t90_start,
                    "t90_stop_s": t90_stop, "t90_s": t90},
        data=data,
        notes=[
            "Rate unit is taken from the FITS header (TUNIT2 = count/s). Whether the BAT "
            "pipeline additionally normalizes mask-weighted rates per fully illuminated "
            "detector is unverified (not stated in the batbinevt or batmaskwtevt help files).",
            "The pipeline T90 interval starts after the precursor near t = 0 s.",
        ],
    )
    print("wrote", *[str(p.relative_to(ROOT)) for p in out.values()])


def check_gbm():
    from gdt.missions.fermi.gbm.finders import TriggerFtp

    try:
        finder = TriggerFtp(GBM_TRIGGER)
        print(f"GBM trigger bn{GBM_TRIGGER} found: {finder.num_files} files")
        print("  TTE files (not downloaded):", finder.ls_tte()[:3], "...")
    except Exception as err:
        log_failure(f"fermi_gbm bn{GBM_TRIGGER} listing", err)
        raise


if __name__ == "__main__":
    plot(fetch_bat())
    if "--skip-gbm" not in sys.argv:
        check_gbm()
