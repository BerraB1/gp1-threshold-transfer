# Alarm Threshold Transfer Across Networks (OCAD-TT)

Label-free threshold setting in one-class network anomaly detection. Graduation Project 1, Ankara Science University, Department of Computer Engineering; based on the team's TÜBİTAK 2209-A proposal.

**Team (Group 32, ABC Team):** Berra Bayındır, Ceren Torun, Aslıhan Kaçmaz  
**Advisor:** Assist. Prof. Dr. Didem Tufan

## Problem and planned v0

A detector trained on normal traffic uses an alarm threshold; transferring that threshold to a different network may cause excessive false alarms or missed attacks. The planned v0 trains Isolation Forest on normal NF-UNSW-NB15-v2 traffic, sets a source validation threshold, transfers it unchanged to NF-CSE-CIC-IDS2018-v2 and reports the target false positive rate (FPR) and violation ratio (FPR / α). This real-data scenario is **not implemented yet**.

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

The bound assumes calibration and test normals have the same distribution; it is not a guarantee for cross-network transfer. The demo uses α = 0.01, whereas the 0.001 line above is a different theoretical setting. Run `python -m src.ocad_tt.run_v0 --help` for options. Running without `--demo` currently exits with a message that real data is not wired in.

See [data/README.md](data/README.md) for planned dataset setup and [notebooks/01_demo_v0.ipynb](notebooks/01_demo_v0.ipynb) for an interactive walkthrough. To use the notebook, install Jupyter separately (`python -m pip install notebook`) and run `jupyter notebook` from the repository root.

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
