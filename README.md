# grb-hidden-mergers

Search the Swift/BAT (and later Fermi/GBM) GRB catalogs for merger-driven long GRBs
hidden among ordinary (collapsar) long bursts, using an unsupervised light-curve encoder.
Known merger/collapsar bursts in `anchors/anchors.csv` are used **only for evaluation**.

## Setup
```bash
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
gdt-data init
```

## Layout
- `data/raw/`: cached downloads (gitignored, never deleted); `failed_downloads.log` lives here
- `data/processed/`: derived arrays (gitignored)
- `anchors/anchors.csv`: evaluation anchors with instrument coverage
- `src/`: code
  - `plotstyle.py`: shared figure style and provenance writer (all figures go through it)
  - `smoke_test.py`: BAT light-curve fetch and plot for GRB 211211A, GBM trigger check.
    Run: `python src/smoke_test.py`
- `results/`: figures (PDF + PNG), each with a `.json` provenance file and a `_data.csv`
- `notebooks/`: exploration only; results that matter are produced by scripts in `src/`

See `CLAUDE.md` for project rules.
