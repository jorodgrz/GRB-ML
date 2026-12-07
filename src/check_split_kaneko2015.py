"""Check the D18 spike/tail split on real bursts that are not anchors.

Kaneko et al. 2015 (MNRAS 452, 824; arXiv:1506.05899, Table 1) list 16 Swift/BAT short GRBs
with extended emission, with the spike start (Bspike) and spike duration (Tspike) found by
Bayesian blocks and checked by hand. 050724 and 060614 are anchors and are skipped, so this
check uses the other 14 and never computes anything for an anchor.

For each burst in our unflagged sample (D7) the script finds the D18 split (`split_spike_tail`
in src/features.py, unchanged) and compares our spike end with theirs,
Bspike + Tspike (both in seconds since the BAT trigger). Only split times are computed; no F1,
F2 or F3 value is computed or printed.

Agreement rule, fixed before the first run (2026-12-07): our spike end agrees if
|ours - theirs| <= max(1 s, 0.5 x Tspike). "No tail" (D18) counts as disagreement.
Their table is read from the arXiv HTML (papers/html/), with a count check.

Added 2026-12-07, after the first run (descriptive only, the rule above is unchanged):
- ee_in_t100_pct: share of their extended emission (BEE to BEE + TEE) inside our catalog T100
  window. Where it is near 0, our light curve contains no extended emission at all.
- later_pulse_rel: the highest block rate after our split, relative to the peak block, inside
  their spike interval. Values >= 0.3 mean their spike continues through a later pulse that our
  split put in the tail; smaller values mean our split falls in the decay of the spike.
Note on the source: the 30 % rule in Kaneko et al. Sec. 2.1 selects long bursts that look like a
short spike ("The count rates remain below 30% ... of the peak count rate for at least 50% of the
rest of the duration after the peak time until T0+5 s"); their spike durations come from Bayesian
blocks plus inspection (Sec. 3.1), not from that rule.

Usage: .venv/bin/python src/check_split_kaneko2015.py
Output: results/tables/split_check_kaneko2015.csv (one row per burst) and a summary on screen.
"""
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd

from features import DT, split_spike_tail
from precursor import blocks

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
HTML = ROOT / "papers" / "html" / "Kaneko2015_1506.05899.html"
ANCHORS = ROOT / "anchors" / "anchors.csv"
N_BAT_ROWS = 16  # Kaneko et al. 2015, Table 1, BAT part ("16 BAT GRBs", Sec. 3)


class _Cells(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells, self.buf, self.inside = [], [], False

    def handle_starttag(self, tag, attrs):
        if tag in ("td", "th"):
            self.inside, self.buf = True, []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.inside:
            self.cells.append("".join(self.buf).strip())
            self.inside = False

    def handle_data(self, data):
        if self.inside:
            self.buf.append(data)


def kaneko_table1_bat():
    """BAT rows of Table 1: name, T90, Tspike, Bspike (s), read from the arXiv HTML."""
    p = _Cells()
    p.feed(HTML.read_text(encoding="utf-8", errors="replace"))
    cells = p.cells
    start = cells.index("BAT")
    stop = cells.index("GBM", start)
    rows = []
    for i in range(start, stop):
        m = re.fullmatch(r"(\d{6}[A-Z]?)[a-z]?", cells[i])
        if m and i + 6 < stop and re.fullmatch(r"\d{1,2}:\d{2}:\d{2}", cells[i + 1]):
            # math cells repeat the sign ("−-0.02": rendered minus plus annotation text)
            def num(c):
                m = re.search(r"([−-]*)(\d+(?:\.\d+)?)", c)
                return -float(m.group(2)) if m.group(1) else float(m.group(2))
            rows.append({"grb": m.group(1), "t90_k15": num(cells[i + 2]),
                         "tspike_k15": num(cells[i + 3]), "tee_k15": num(cells[i + 4]),
                         "bspike_k15": num(cells[i + 5]), "bee_k15": num(cells[i + 6])})
    assert len(rows) == N_BAT_ROWS, f"expected {N_BAT_ROWS} BAT rows, found {len(rows)}"
    return pd.DataFrame(rows)


def main():
    k = kaneko_table1_bat()
    anchors = set(pd.read_csv(ANCHORS, dtype=str).grb)
    k["anchor"] = k.grb.isin(anchors)
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str, "obsid": str})
    z = np.load(PROC / "bat_t100.npz")
    off, C, E = z["offsets"], z["counts"], z["errors"]
    flags = [c for c in meta.columns if c.startswith("flag_")]
    out = []
    for r in k.itertuples():
        row = {"grb": r.grb, "anchor": r.anchor, "tspike_k15": r.tspike_k15,
               "end_k15_s": r.bspike_k15 + r.tspike_k15}
        hit = meta.index[meta.grb == r.grb]
        if r.anchor:
            row["status"] = "anchor, skipped"
        elif not len(hit):
            row["status"] = "not in our sample"
        elif meta.loc[hit[0], flags].any():
            row["status"] = "flagged (D7), not used"
        else:
            i = hit[0]
            c, e = C[off[i]:off[i + 1]], E[off[i]:off[i + 1]]
            t0 = split_spike_tail(c, e)
            row["t100_start_s"] = meta.t100_start_s[i]
            t100_end = meta.t100_start_s[i] + len(c) * DT
            ee0, ee1 = r.bee_k15, r.bee_k15 + r.tee_k15
            row["ee_in_t100_pct"] = 100 * max(0.0, min(t100_end, ee1) - max(meta.t100_start_s[i], ee0)) / r.tee_k15
            if t0 is None:
                row["status"] = "no tail"
            else:
                row["end_ours_s"] = meta.t100_start_s[i] + t0 * DT
                row["diff_s"] = row["end_ours_s"] - row["end_k15_s"]
                tol = max(1.0, 0.5 * r.tspike_k15)
                row["status"] = "agrees" if abs(row["diff_s"]) <= tol else "disagrees"
                x = c.sum(1); st, _, rate, _ = blocks(x, np.sqrt((e ** 2).sum(1)))
                t_blk = meta.t100_start_s[i] + st * DT
                sel = (st >= t0) & (t_blk < row["end_k15_s"])
                row["later_pulse_rel"] = float(rate[sel].max() / rate.max()) if sel.any() else np.nan
        out.append(row)
    df = pd.DataFrame(out)
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "split_check_kaneko2015.csv", index=False, float_format="%.3f")
    with pd.option_context("display.width", 140):
        print(df.to_string(index=False))
    used = df[~df.status.isin(["anchor, skipped", "not in our sample", "flagged (D7), not used"])]
    print(f"\n{len(k)} BAT rows read; {int(k.anchor.sum())} anchors skipped; {len(used)} compared: "
          f"{int((used.status == 'agrees').sum())} agree, {int((used.status == 'disagrees').sum())} "
          f"disagree, {int((used.status == 'no tail').sum())} no tail")
    inside = used[used.ee_in_t100_pct >= 50]
    print(f"with >= 50 % of their extended emission inside our T100 window: {len(inside)}; "
          f"{int((inside.status == 'agrees').sum())} agree, {int((inside.status == 'disagrees').sum())} disagree, "
          f"{int((inside.status == 'no tail').sum())} no tail")
    dis = used[used.status == "disagrees"]
    print(f"disagreements: {int((dis.later_pulse_rel >= 0.3).sum())} with a later pulse >= 0.3 of the peak "
          f"inside their spike, {int((dis.later_pulse_rel < 0.3).sum())} in the spike decay")


if __name__ == "__main__":
    main()
