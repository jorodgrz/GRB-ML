"""Extract the Li & Mao 2022 precursor list (ApJ 928, 152; arXiv:2201.12485) for decision D15.

Source: the arXiv HTML of the paper, papers/html/LiMao2022_2201.12485.html
(https://arxiv.org/html/2201.12485), read instead of the PDF because the HTML keeps table cells.
- Table 3 gives the 52 bursts (paper: "52 long GRBs with the precursor activity").
- Table 1 gives Norris et al. (2005) pulse fits per episode; "p", "p1".."p3" are precursor
  pulses, "m" the main pulse. t_s is "the start time of an episode" in seconds since the BAT
  trigger (negative values are before the trigger; the paper adds 300 s only for its figures),
  tau_p is the time from t_s to the pulse peak (t_p = tau_p + t_s).
Checks (assertions): 52 unique bursts in Table 3, the same 52 in Table 1, every burst has one
or more precursor pulses and one or more main pulses, and every precursor peaks before the
main burst starts.

Output: anchors/precursors_limao2022.csv, one row per burst, matched to our sample by name
(Swift GRB table name, or BAT GRB Catalog name).
Usage: .venv/bin/python src/extract_limao2022.py
"""
import html
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "papers" / "html" / "LiMao2022_2201.12485.html"
OUT = ROOT / "anchors" / "precursors_limao2022.csv"
META = ROOT / "data" / "processed" / "bat_t100_meta.csv"


def table_rows(fig):
    cells = r"<t[dh][^>]*>(.*?)</t[dh]>"
    return [[" ".join(html.unescape(re.sub(r"<[^>]+>", " ", c)).split())
             for c in re.findall(cells, r, re.S)]
            for r in re.findall(r"<tr[^>]*>(.*?)</tr>", fig, re.S)]


def lead_number(s):
    m = re.match(r"\s*([−\-]?\d+\.?\d*)", s)
    return float(m.group(1).replace("−", "-")) if m else np.nan


def main():
    page = SRC.read_text(encoding="utf-8", errors="replace")
    figs = re.findall(r'<figure[^>]*class="ltx_table"[^>]*>(.*?)</figure>', page, re.S)
    caps = [re.sub(r"<[^>]+>", " ", re.search(r"<figcaption[^>]*>(.*?)</figcaption>", f, re.S)
                   .group(1)) for f in figs]
    t1 = figs[[i for i, c in enumerate(caps) if "Table 1" in c][0]]
    t3 = figs[[i for i, c in enumerate(caps) if "Table 3" in c][0]]

    t3_rows = [r for r in table_rows(t3)[2:] if r and r[0]]
    names = [r[0] for r in t3_rows]
    assert len(names) == 52 and len(set(names)) == 52, len(names)

    pulses = {}
    grb = kind = None
    for r in table_rows(t1)[2:]:
        if len(r) < 10:
            continue
        grb = r[0] or grb
        kind = r[4][0] if r[4] else kind
        ts, taup = lead_number(r[6]), lead_number(r[9])
        if np.isfinite(ts):
            pulses.setdefault(grb, {"p": [], "m": []})[kind].append((ts, ts + taup))
    assert set(pulses) == set(names), set(pulses) ^ set(names)

    meta = pd.read_csv(META, dtype={"grb": str})
    by_name = {**dict(zip(meta.grb_batcat, meta.grb)), **dict(zip(meta.grb, meta.grb))}
    rows = []
    for r in t3_rows:
        g = r[0]
        p, m = pulses[g]["p"], pulses[g]["m"]
        assert p and m, g
        rows.append({
            "grb_limao": g, "grb": by_name.get(g, by_name.get(g + "A", "")),
            "type": r[1], "z": r[2], "t90_limao_s": lead_number(r[3]),
            "n_precursor_pulses": len(p),
            "precursor_first_start_s": min(s for s, _ in p),
            "precursor_first_peak_s": min(q for _, q in p),
            "precursor_last_peak_s": max(q for _, q in p),
            "main_first_start_s": min(s for s, _ in m),
        })
    df = pd.DataFrame(rows)
    assert (df.precursor_last_peak_s < df.main_first_start_s).all()
    df.to_csv(OUT, index=False, float_format="%.6g")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(df)} bursts, "
          f"{(df.grb != '').sum()} matched to our sample")


if __name__ == "__main__":
    main()
