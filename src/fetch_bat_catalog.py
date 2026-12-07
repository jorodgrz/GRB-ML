"""Download the Swift/BAT pipeline light curves and burst-interval files for every
BAT-triggered GRB in the Swift GRB table. No sample cuts are applied here.

Steps:
1. Save a dated snapshot of the Swift GRB table (https://swift.gsfc.nasa.gov/archive/grb_table/)
   to data/raw/catalogs/. An existing snapshot for the same date is reused.
2. Keep rows whose "Trigger Number" contains an integer BAT trigger. The field can hold several
   values separated by '|' (e.g. "664653|Ground Analysis"); the first integer is used. Rows with
   no integer (e.g. "Fermi", "BATSS", "Ground Analysis") are counted and skipped here.
   Then add every trigger ID from the BAT GRB Catalog duration table that is not already in the
   list (bursts found in BAT ground analysis). The catalog defines the observation ID as
   00<Trig_ID>000, or, for ground-analysis bursts, Trig_ID can be the full observation ID.
3. Save a dated snapshot of the BAT GRB Catalog burst-duration table (T100, T90 windows;
   Lien et al. 2016; https://swift.gsfc.nasa.gov/results/batgrbcat/). Decision D5 uses its T100.
4. For each BAT trigger, download sw<obsid>bevms.lc.gz (64 ms, 4-band light curve) and
   sw<obsid>bevbu.gti.gz (burst intervals) into data/raw/swift_bat/<obsid>/.

Files are fetched over HTTPS from the HEASARC /FTP/ web mirror, the same files the GDT
BatDataProductsFtp finder reads over FTP (checked by SHA-256 for GRB 211211A). Cached files
are never re-downloaded. Every failure is written to data/raw/failed_downloads.log, and the
status of every burst is written to data/raw/swift_bat/manifest.csv.

Usage: .venv/bin/python src/fetch_bat_catalog.py [--limit N] [--workers 4]
"""
import argparse
import csv
import datetime as dt
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CATALOGS = RAW / "catalogs"
BAT_DIR = RAW / "swift_bat"
FAIL_LOG = RAW / "failed_downloads.log"
MANIFEST = BAT_DIR / "manifest.csv"

TABLE_URL = "https://swift.gsfc.nasa.gov/archive/grb_table/table.php"
TABLE_FIELDS = ["grb_time", "grb_trigger", "bat_ra", "bat_dec", "bat_err_radius", "bat_t90",
                "bat_fluence", "bat_err_fluence", "bat_1s_peak_flux", "bat_err_1s_peak_flux",
                "bat_photon_index", "bat_err_photon_index", "redshift"]
BATCAT_DURATIONS_URL = ("https://swift.gsfc.nasa.gov/results/batgrbcat/summary_cflux/"
                        "summary_general_info/summary_burst_durations.txt")
BATCAT_FLUENCE_URL = ("https://swift.gsfc.nasa.gov/results/batgrbcat/summary_cflux/"
                      "summary_T100/summary_pow_energy_fluence.txt")  # D17(c)
HEASARC_OBS = "https://heasarc.gsfc.nasa.gov/FTP/swift/data/obs"
PRODUCTS = {"lc": "bevms.lc.gz", "gti": "bevbu.gti.gz"}
USER_AGENT = "grb-hidden-mergers/0.1 (research download script)"


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def log_failure(what, err):
    RAW.mkdir(parents=True, exist_ok=True)
    with open(FAIL_LOG, "a") as fh:
        fh.write(f"{now_utc()}\t{what}\t{type(err).__name__}: {err}\n")


def http_get(url, timeout=60, retries=3):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as err:
            if err.code == 404 or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        time.sleep(2 * attempt)


def fetch_table():
    """Return the path of today's Swift GRB table snapshot (tab-separated)."""
    CATALOGS.mkdir(parents=True, exist_ok=True)
    out = CATALOGS / f"swift_grb_table_{dt.date.today():%Y%m%d}.txt"
    if out.exists():
        return out
    params = {"obs": "All Observatories", "year": "All Years", "restrict": "none"}
    params.update({f: "1" for f in TABLE_FIELDS})
    html = http_get(f"{TABLE_URL}?{urllib.parse.urlencode(params)}").decode("utf-8", "replace")
    m = re.search(r'href="(/archive/grb_table/tmp/[^"]+\.txt)"', html)
    if not m:
        raise RuntimeError("Swift GRB table page has no text-table link")
    data = http_get("https://swift.gsfc.nasa.gov" + m.group(1))
    tmp = out.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(out)
    return out


def fetch_batcat_durations():
    """Return the path of today's BAT GRB Catalog duration-table snapshot."""
    CATALOGS.mkdir(parents=True, exist_ok=True)
    out = CATALOGS / f"batgrbcat_summary_burst_durations_{dt.date.today():%Y%m%d}.txt"
    if not out.exists():
        tmp = out.with_suffix(".part")
        tmp.write_bytes(http_get(BATCAT_DURATIONS_URL))
        tmp.rename(out)
    return out


def fetch_batcat_fluence():
    """Return the path of a BAT GRB Catalog T100 power-law fluence snapshot (D17(c)); an
    existing snapshot is kept (cache)."""
    CATALOGS.mkdir(parents=True, exist_ok=True)
    have = sorted(CATALOGS.glob("batgrbcat_summary_T100_pow_energy_fluence_*.txt"))
    if have:
        return have[-1]
    out = CATALOGS / f"batgrbcat_summary_T100_pow_energy_fluence_{dt.date.today():%Y%m%d}.txt"
    tmp = out.with_suffix(".part")
    tmp.write_bytes(http_get(BATCAT_FLUENCE_URL))
    tmp.rename(out)
    return out


def parse_table(path):
    """Return (bat_rows, n_other): rows whose Trigger Number field contains an integer."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    bat, other = [], 0
    for r in rows:
        tokens = [t.strip() for t in (r.get("Trigger Number") or "").split("|")]
        ints = [t for t in tokens if t.isdigit()]
        name = (r.get("GRB") or "").strip()
        if ints and re.match(r"^\d{6}", name):
            bat.append({"grb": name, "trigger": int(ints[0]), "source": "swift_grb_table"})
        else:
            other += 1
    return bat, other


def batcat_extra(path, known_triggers):
    """BAT GRB Catalog trigger IDs (with a GRB name) that are not in known_triggers."""
    extra = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#") or "|" not in line:
                continue
            p = [x.strip() for x in line.split("|")]
            name = p[0].removeprefix("GRB")
            if p[1].isdigit() and int(p[1]) not in known_triggers and re.match(r"^\d{6}", name):
                extra.append({"grb": name, "trigger": int(p[1]), "source": "batgrbcat"})
                known_triggers.add(int(p[1]))
    return extra


def obsid_from_trigger(trigger):
    """00<Trig_ID>000 for normal triggers; a full 11-digit observation ID if Trig_ID has more
    than 8 digits (BAT catalog convention for some ground-analysis bursts)."""
    return f"{trigger:011d}" if trigger >= 10**8 else f"{trigger:08d}000"


def obs_month(grb_name):
    """YYYY_MM directory from the GRB name (YYMMDD in UT). All BAT GRBs are 2004 or later."""
    yy, mm = int(grb_name[:2]), grb_name[2:4]
    return f"{2000 + yy}_{mm}"


def candidate_months(month):
    """GRB-name month first, then the previous and next month. The archive files an
    observation under the month it started, which can differ near a month boundary
    (e.g. GRB 090401A is under 2009_03)."""
    y, m = int(month[:4]), int(month[5:])
    prev = f"{y - (m == 1)}_{12 if m == 1 else m - 1:02d}"
    nxt = f"{y + (m == 12)}_{1 if m == 12 else m + 1:02d}"
    return [month, prev, nxt]


def fetch_one(entry):
    obsid = obsid_from_trigger(entry["trigger"])
    month = obs_month(entry["grb"])
    outdir = BAT_DIR / obsid
    status = {"grb": entry["grb"], "trigger": entry["trigger"], "obsid": obsid, "month": month,
              "source": entry["source"]}
    for key, suffix in PRODUCTS.items():
        fname = f"sw{obsid}{suffix}"
        dest = outdir / fname
        if dest.exists():
            status[key] = "cached"
            continue
        data, tried = None, []
        for m in candidate_months(month):  # archive month = observation start month
            url = f"{HEASARC_OBS}/{m}/{obsid}/bat/products/{fname}"
            tried.append(url)
            try:
                data = http_get(url)
                status["month"] = m
                break
            except urllib.error.HTTPError as err:
                if err.code != 404:
                    status[key] = f"missing_{err.code}"
                    log_failure(f"swift_bat {entry['grb']} {url}", err)
                    break
            except Exception as err:
                status[key] = "error"
                log_failure(f"swift_bat {entry['grb']} {url}", err)
                break
        if data is None:
            if key not in status:
                status[key] = "missing_404"
                log_failure(f"swift_bat {entry['grb']} {fname}",
                            FileNotFoundError("404 in " + ", ".join(tried)))
            continue
        outdir.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.rename(dest)  # atomic: no partial files in the cache
        status[key] = "downloaded"
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="only the first N bursts (testing)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    table = fetch_table()
    bat, n_other = parse_table(table)
    print(f"table: {table.relative_to(ROOT)}  with BAT trigger: {len(bat)}  no BAT trigger: {n_other}")
    batcat = fetch_batcat_durations()
    fetch_batcat_fluence()
    extra = batcat_extra(batcat, {e["trigger"] for e in bat})
    print(f"BAT catalog durations: {batcat.relative_to(ROOT)}  extra trigger IDs: {len(extra)}")
    bat = bat + extra
    todo = bat[: args.limit] if args.limit else bat

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(fetch_one, e) for e in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            results.append(fut.result())
            if i % 100 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)

    results.sort(key=lambda r: r["trigger"])
    BAT_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["grb", "trigger", "obsid", "month", "source", "lc", "gti"])
        w.writeheader()
        w.writerows(results)
    for key in PRODUCTS:
        counts = {}
        for r in results:
            counts[r[key]] = counts.get(r[key], 0) + 1
        print(f"{key}: {counts}")
    print(f"manifest: {MANIFEST.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
