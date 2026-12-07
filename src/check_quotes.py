"""Check that every quoted passage in papers/NOTES.md occurs in the paper's full text.

Each entry in CHECKS maps the start of a "### " heading in papers/NOTES.md to the source text:
the paper's arXiv HTML in papers/html/ (converted to plain text), or its PDF (pdftotext, with
hyphenation at line ends joined) where no HTML exists (papers/README.md, "No full-text HTML").
Every passage in double quotes of at least 12 characters must occur in the source after
normalization (Unicode NFKC, curly quotes and dashes unified, invisible joiners and numbered
citations such as [94] removed, whitespace collapsed, case ignored, no spaces around
= < > ~ ± ×); "..." splits a quote into parts that must each occur. Our own labels in NOTES.md
are written without double quotes, so double quotes always mean text from a source.

A failure is reported, never fixed automatically: read the passage in the source and correct
the note by hand. Known false alarms: reference
superscripts merged into PDF text (Fynbo et al. 2006, Troja et al. 2022), and our own labels
written in quotes inside a verdict.

Usage: .venv/bin/python src/check_quotes.py           (exit status 1 if any quote is missing)
"""
import re
import subprocess
import sys
import unicodedata
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPERS = ROOT / "papers"

# heading start -> source file(s) in papers/ ("+" joins two papers covered by one entry)
CHECKS = {
    # long GRBs from mergers
    "Gehrels et al. 2006": "Gehrels2006_astro-ph_0610635.pdf",
    "Gal-Yam et al. 2006": "html/GalYam2006_astro-ph_0608257.html",
    "Troja et al. 2022": "Troja2022_2209.03363.pdf",
    "Rastinejad et al. 2022": "html/Rastinejad2022_2204.10864.html",
    "Della Valle et al. 2006, Nature": "html/DellaValle2006_astro-ph_0608322.html",
    "Fynbo et al. 2006": "Fynbo2006_astro-ph_0608313.pdf",
    "Yang et al. 2015": "html/Yang2015_1503.07761.html",
    "Berger et al. 2005": "html/Berger2005_astro-ph_0508115.html",
    "Rossi et al. 2014": "html/Rossi2014_1409.0017.html",
    "Levan et al. 2023, Nat. Astron": "html/Levan2023_191019A_2303.12912.html",
    "Stratta et al. 2025": "Stratta2025_2412.04059.pdf",
    "Lu et al. 2022": "html/Lu2022_2201.06395.html",
    "Ferro et al. 2023": "html/Ferro2023_2309.03000.html",
    # the verdict quotes table labels from Levan et al. 2026 and Yang et al. 2026
    "Michalowski et al. 2018": ("html/Michalowski2018_1610.06928.html+html/Levan2026_2607.26133.html"
                                "+html/Yang2026_2609.20787.html"),
    # short GRBs with a kilonova, and candidates
    "Tanvir et al. 2013": "Tanvir2013_1306.4971.pdf",
    "Berger et al. 2013": "html/Berger2013_1306.3960.html",
    "Lamb et al. 2019": "html/Lamb2019_1905.02159.html",
    "Troja et al. 2019": "html/Troja2019_1905.01290.html",
    "Fong et al. 2021": "html/Fong2021_2008.08593.html",
    "Jin et al. 2020": "html/Jin2020_1901.06269.html",
    # collapsars with a supernova
    "Pian et al. 2006": "html/Pian2006_astro-ph_0603530.html+html/Campana2006_astro-ph_0603279.html",
    "Starling et al. 2011": "html/Starling2011_1004.2919.html",
    "Xu et al. 2013": "html/Xu2013_1305.6832.html+html/Melandri2014_1404.6654.html",
    "Cano et al. 2017b": "html/Cano2017b_1704.05401.html",
    "Izzo et al. 2019": "html/Izzo2019_1901.05500.html",
    "Hu et al. 2021": "html/Hu2021_2009.04021.html",
    "Melandri et al. 2012": "html/Melandri2012_1206.5532.html",
    "GCN 18213": "GCN18213.txt",
    "Rossi et al. 2026": "html/Rossi2026_2601.04179.html",
    "Klose et al. 2019": "html/Klose2019_1808.02710.html",
    "Berger et al. 2011": "html/Berger2011_1106.3073.html",
    "Belkin et al. 2024": "html/Belkin2024_2401.03579.html",
    "Della Valle et al. 2006b": "html/DellaValle2006b_astro-ph_0604109.html",
    "Jin et al. 2013": "html/Jin2013_1306.4585.html",
    "Sparre et al. 2011": "html/Sparre2011_1105.0422.html",
    "Cano et al. 2014": "html/Cano2014_1405.3114.html",
    "Schneider et al. 2026": "html/Schneider2026_2609.35697.html",
    "Gupta et al. 2025": "html/Gupta2025_2508.00142.html",
    # samples that define the anchors, and context
    "Skobe et al. 2026": "html/Skobe2026_2604.06586.html",
    "Rastinejad et al. 2025": "html/Rastinejad2025_2409.02158.html",
    "Maccary et al. 2026": "html/Maccary2026_2603.15531.html",
    "Ukwatta et al. 2010": "html/Ukwatta2010_0908.2370.html",
    "Kaneko et al. 2015": "html/Kaneko2015_1506.05899.html",
    # spectral evolution within bursts (collapsar baseline for F1)
    "Dinatolo et al. 2026": "html/Dinatolo2026_2607.03541.html",
    "Li et al. 2026": "html/Li2026_2601.14137.html",
    "Lu et al. 2012": "html/Lu2012_1204.0714.html",
    "Busby & Lazzati 2024": "html/Busby2024_2407.12926.html",
    "Hakkila et al. 2015": "html/Hakkila2015_1511.03695.html",
}

# Quotes checked by eye against the PDF page and found exact; pdftotext merges reference
# superscripts into the words (no HTML exists for these papers). Key: (entry, start of the
# part the text search cannot find).
KNOWN = {
    ("Troja et al. 2022", "a luminous SN similar to SN 1998bw is exc"):
        'PDF reads "SN 1998bw15" (reference 15 as superscript); quote exact otherwise',
    ("Fynbo et al. 2006", "no SN emission accompanied these long-dur"):
        'PDF reads "bursts10, 11," (references 10, 11 as superscripts); quote exact otherwise',
}


class _Text(HTMLParser):
    BLOCK = ("p", "div", "tr", "h1", "h2", "h3", "h4", "li", "br", "figcaption", "table")

    def __init__(self):
        super().__init__()
        self.out, self.skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "annotation"):
            self.skip += 1
        if tag in self.BLOCK:
            self.out.append("\n")
        if tag in ("td", "th"):
            self.out.append(" | ")

    def handle_endtag(self, tag):
        if tag in ("script", "style", "annotation"):
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def source_text(rel):
    """Plain text of one source file in papers/."""
    path = PAPERS / rel
    if path.suffix == ".pdf":
        t = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True,
                           check=True).stdout
        return re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    if path.suffix == ".html":
        p = _Text()
        p.feed(path.read_text(encoding="utf-8", errors="replace"))
        return "".join(p.out)
    return path.read_text(encoding="utf-8", errors="replace")


def norm(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s*\[\d+(?:\s*[,\u2013-]\s*\d+)*\]", "", s)  # numbered citations, omitted in quotes
    for a, b in (("\u200b", ""), ("\u2060", ""), ("\u2019", "'"), ("\u2018", "'"), ("\u201c", '"'),
                 ("\u201d", '"')):
        s = s.replace(a, b)
    s = re.sub("[\u2010-\u2015\u2212]", "-", s)
    s = re.sub(r"\s+", " ", s).lower()
    return re.sub("\\s*([=<>~\u00b1\u00d7])\\s*", r"\1", s)


def main():
    notes = (PAPERS / "NOTES.md").read_text()
    entries = [e for e in re.split(r"\n(?=### )", notes) if e.startswith("### ")]
    n_ok = n_missing = n_known = 0
    for key, srcs in CHECKS.items():
        ent = [e for e in entries if e.split("\n")[0][4:].startswith(key)]
        if len(ent) != 1:
            print(f"!! {key}: {len(ent)} matching entries in NOTES.md")
            n_missing += 1
            continue
        text = norm("\n".join(source_text(s) for s in srcs.split("+")))
        quotes = [q for q in re.findall(r'"([^"]*)"', ent[0].replace("\n  ", " "))
                  if len(q) >= 12]  # pair every quotation mark, then skip short labels
        for q in quotes:
            # "..." and an editorial [insertion] both mark text left out of the source
            parts = [p.strip() for p in re.split("\\.\\.\\.|\u2026|\\[[^\\]]*\\]", q)
                     if len(p.strip()) >= 8]
            miss = [p for p in parts if norm(p) not in text]
            known = [why for (k, start), why in KNOWN.items()
                     if miss and k == key and miss[0].startswith(start)]
            if known:
                n_known += 1
                print(f"KNOWN    {key}: {known[0]}")
            elif miss:
                n_missing += 1
                print(f"MISSING  {key}: \"{q[:90]}\"  (part not found: {miss[0][:60]})")
            else:
                n_ok += 1
    print(f"{n_ok} quotes found, {n_known} known PDF artifacts, {n_missing} missing, "
          f"{len(CHECKS)} entries checked")
    sys.exit(1 if n_missing else 0)


if __name__ == "__main__":
    main()
