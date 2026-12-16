# Alarm Threshold Transfer Across Networks (OCAD-TT)

Label-free threshold setting in one-class network anomaly detection. Graduation Project 1, Ankara Science University, Department of Computer Engineering; based on the team's TÜBİTAK 2209-A proposal.

**Team (Group 32, ABC Team):** Berra Bayındır, Ceren Torun, Aslıhan Kaçmaz  
**Advisor:** Assist. Prof. Dr. Didem Tufan

## Problem and planned v0

A detector trained on normal traffic uses an alarm threshold; transferring that threshold to a different network may cause excessive false alarms or missed attacks. The planned v0 trains Isolation Forest on normal NF-UNSW-NB15-v2 traffic, sets a source validation threshold, transfers it unchanged to NF-CSE-CIC-IDS2018-v2 and reports the target false positive rate (FPR) and violation ratio (FPR / α). The real-data scenario runs end to end (see [How to run v0](#how-to-run-v0)).

## Getting started

The two commands below were tested with Python 3.12.10, NumPy, SciPy and scikit-learn installed. `requirements.txt` lists the full planned stack; it is not version-pinned and the entire file was not installed in this test.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python src/theory_bound.py
python -m src.ocad_tt.run_v0 --demo
```

The demo uses generated data, not benchmark flows. Example output for `--demo` with the default seed (values can differ with dependency versions):

```text
alpha                  : 0.01
threshold (source)     : 0.5332
FPR on source val     : 0.0100  (= alpha by construction)
FPR on target (as-is)  : 0.2089  (violation ratio 20.89)
```

Example theoretical-bound output (`alpha n n*alpha upper95 upper/alpha`):

```text
0.001 1000 1 0.00299 2.99
```

The bound assumes calibration and test normals have the same distribution; it is not a guarantee for cross-network transfer. The demo uses α = 0.01, whereas the 0.001 line above is a different theoretical setting. Run `python -m src.ocad_tt.run_v0 --help` for options.

See [data/README.md](data/README.md) for planned dataset setup and [notebooks/01_demo_v0.ipynb](notebooks/01_demo_v0.ipynb) for an interactive walkthrough. To use the notebook, install Jupyter separately (`python -m pip install notebook`) and run `jupyter notebook` from the repository root.

## How to run v0

Put the two CSV files from the University of Queensland NetFlow datasets page in `data/` (they are not in the repository), then run from the repository root:

```bash
python -m src.ocad_tt.run_v0 --unsw data/NF-UNSW-NB15-v2.csv --target data/NF-CSE-CIC-IDS2018-v2.csv
```

What it does: trains Isolation Forest on normal NF-UNSW-NB15-v2 flows (60/15/25 split of the normals, duplicates removed after dropping IP/port), sets the direct-transfer threshold on the validation normals, draws a 200,000-flow NF-CSE-CIC-IDS2018-v2 sample (1% attacks) and splits it into a calibration and a test set with no shared flow. The alert budget and median + k(α) × MAD thresholds are computed on the unlabeled calibration scores; the clean reference uses the labels and is only for comparison. Options: `--alpha` (default 0.01), `--seed`, `--n-target`, `--attack-rate` (0 = normal flows only), `--cal-frac`.

Result of the first run (α = 0.01, seed 0, laptop CPU, Python 3.13.7, 16 Dec 2026; total run time about 82 s in two runs (81.5 s and 82.3 s), of which about 72 s is reading the 3.22 GB CIC file; 5 very large CIC values are clipped to 1e30 for float32, which does not change any score):

```text
source in-domain test FPR (direct threshold): 0.0104 (violation ratio 1.04)
theoretical 95% FPR bound for n = 29975 validation normals: 0.01097 (1.10 x alpha)
method             threshold      FPR FPR/alpha  recall precision     F1
(a) direct            0.6425   0.0011      0.11   0.024     0.185  0.042
(b) alert budget      0.5735   0.0096      0.96   0.063     0.062  0.063
(c) median+k*MAD      0.4657   0.1651     16.51   0.886     0.051  0.097
(d) clean ref.        0.5716   0.0103      1.03   0.064     0.059  0.061
```

The direct threshold gives about ten times fewer false alarms than planned on the target network (and misses most attacks), the alert budget stays close to α, and the MAD rule breaks (16.5 × α). These are single-run results (one seed, one direction, one α); the full study repeats them over seeds, directions, α values and calibration sizes.

## Repository structure

- `src/ocad_tt/`: demo model, threshold and evaluation modules
- `src/theory_bound.py`: finite-sample upper-bound calculations
- `notebooks/`: demo walkthrough
- `docs/`: [GP1 report](docs/GP1_Report_OCAD-TT.docx) and notes
- `data/`: local datasets, ignored by Git, plus instructions

## Tech stack

Python, pandas/NumPy, scikit-learn (Isolation Forest), PyTorch (planned autoencoder), SciPy (theory bounds), SHAP and Streamlit (planned explanations and panel), matplotlib, Git/GitHub.

## Team responsibilities

According to the project proposal: Berra — data pipeline, coordination, WP4 and panel; Aslıhan — models and threshold methods; Ceren — theory script, statistics and SHAP. Literature review and reporting (including Sections 1–2) are shared by all team members.

## Status

## Current status (week 4)

**Done this week**
- Deduplication (`load_netflow()`) and chunked loading support for `NF-CSE-CIC-IDS2018-v2` implemented in `src/ocad_tt/data.py` (`NF-UNSW-NB15-v2`: 2,390,275 raw flows reduced to 241,206 unique flows across 39 behavioral features).
- Label-free and reference threshold methods (`src/ocad_tt/thresholds.py` with `method="higher"`), evaluation metrics (`src/ocad_tt/evaluate.py`), and disjoint target scenario sampling (`src/ocad_tt/scenarios.py`) implemented with automated `pytest` coverage.
- GP1 report sections (Sections 1.4, 2, 7, 8, and 9 with Streamlit wireframes) updated in `docs/GP1_Report_OCAD-TT.docx`.

**Next week**
- Run end-to-end `v0` on real data (`NF-UNSW-NB15-v2` → `NF-CSE-CIC-IDS2018-v2`) and record CIC dataset statistics in `data/README.md`.
- Complete Section 5 (ConOps), Section 4 NFR runtime metrics, and remaining report updates ahead of GP1 submission.

**Open questions**
- Confirm the flow-level `train / validation / calibration / test` split rule for deduplicated `NF-UNSW-NB15-v2` (241,206 unique flows) with the advisor at the 18 December meeting.
- After removing IP/port, about 90% of UNSW flows share a feature vector with another flow; the train/test split design needs to be agreed with the advisor.
