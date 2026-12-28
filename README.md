# Alarm Threshold Transfer Across Networks (OCAD-TT)

Label-free threshold setting in one-class network anomaly detection. Graduation Project 1, Ankara Science University, Department of Computer Engineering; based on the team's TÜBİTAK 2209-A proposal.

**Team (Group 32, ABC Team):** Berra Bayındır, Ceren Torun, Aslıhan Kaçmaz  
**Advisor:** Assist. Prof. Dr. Didem Tufan

## Problem and planned v0

A detector trained on normal traffic uses an alarm threshold; transferring that threshold to a different network may cause excessive false alarms or missed attacks. v0 trains Isolation Forest (or a small autoencoder) on normal NF-UNSW-NB15-v3 traffic, sets a source validation threshold, transfers it unchanged to NF-CSE-CIC-IDS2018-v3 and compares it with three thresholds computed on the target network, reporting the target false positive rate (FPR) and violation ratio (FPR / α). Duplicate flows are kept and every split is by time. The real-data scenario runs end to end (see [How to run v0](#how-to-run-v0)).

## Getting started

This section installs the project on your own computer and checks that it works. Every command is run from the repository root (the folder that contains `README.md`).

**What you need**

| | |
|---|---|
| Python | 3.12 or newer (tested with 3.12 and 3.13) |
| Disk | about 3 GB for the packages (PyTorch is the largest) and about 10 GB for the real datasets |
| Memory | 8 GB is enough for `--demo`; 16 GB is recommended for the real NF-CSE-CIC-IDS2018-v3 file |
| System | Windows, macOS or Linux; no GPU needed |

### 1. Get the code

```bash
git clone https://github.com/BerraB1/gp1-threshold-transfer.git
cd gp1-threshold-transfer
```

### 2. Create a virtual environment and install the packages

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` is not version-pinned. PyTorch is needed only for the autoencoder. If its installation is slow or fails, you can still run Isolation Forest with the smaller set `python -m pip install numpy pandas scipy scikit-learn pytest`; the autoencoder tests are then skipped and the autoencoder gives a message that asks you to install PyTorch.

### 3. Check the installation

```bash
python -m pytest
python src/theory_bound.py
python -m src.ocad_tt.run_v0 --demo
```

All tests should pass. The demo uses generated data, not benchmark flows. Example output for `--demo` with the default seed (values can differ with dependency versions):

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

The bound assumes calibration and test normals have the same distribution; it is not a guarantee for cross-network transfer. The demo uses α = 0.01, whereas the 0.001 line above is a different theoretical setting. Run `python -m src.ocad_tt.run_v0 --help` for all options.

### 4. Put the datasets in `data/`

The datasets are not in the repository. Download NF-UNSW-NB15-v3 and NF-CSE-CIC-IDS2018-v3 from the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/), extract them if needed and place the CSV files directly in `data/`:

```text
data/
  NF-UNSW-NB15-v3.csv
  NF-CICIDS2018-v3.csv
```

Both downloads are zip packages; the CSV is inside the package's own `data/` folder. NF-CSE-CIC-IDS2018-v3 is delivered as `NF-CICIDS2018-v3.csv` (4.2 GB); keep that name.

Git ignores everything in `data/` except its README, so the files cannot be committed by mistake. [data/README.md](data/README.md) lists the columns that the loader uses and the dataset statistics. Check the provider page for usage terms before using or sharing the data.

### 5. Run v0 on the real data

See [How to run v0](#how-to-run-v0) below. To try your own data, use a CSV file with the same columns as the NF-v3 files and pass its path with `--unsw` (source network) and `--target` (target network).

### Common problems

| Message | What to do |
|---|---|
| `ModuleNotFoundError: No module named 'src'` | Run the command from the repository root, not from a sub-folder. |
| `No module named pytest` | Use `python -m pip install pytest` and run `python -m pytest`. |
| PowerShell refuses `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again. |
| `AutoencoderModel needs PyTorch` | Run `python -m pip install torch` (the CPU version is enough). |
| `MemoryError` while reading the CIC file | Close other programs, or use a computer with more memory (the department's laboratory computers). |

See [notebooks/01_demo_v0.ipynb](notebooks/01_demo_v0.ipynb) for an interactive walkthrough. To use the notebook, install Jupyter separately (`python -m pip install notebook`) and run `jupyter notebook` from the repository root.

## How to run v0

Put the two NF-v3 CSV files in `data/` (see step 4 above; they are not in the repository), then run from the repository root:

```bash
python -m src.ocad_tt.data data/NF-UNSW-NB15-v3.csv          # check the file and the time split
python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v3.csv      # train on UNSW, within-dataset ROC-AUC
python -m src.ocad_tt.run_v0 --unsw data/NF-UNSW-NB15-v3.csv --target data/NF-CICIDS2018-v3.csv
```

What `run_v0` does:

1. **Source (NF-UNSW-NB15-v3), split by time, duplicates kept.** Normal flows are sorted by `FLOW_START_MILLISECONDS`: the first 200,000 train the model, the next 50,000 are validation, and every later flow is the in-domain test set. IP/port and the two time columns are not model features (47 features remain).
2. **Direct threshold** = (1 − α) quantile of the validation scores.
3. **Target (NF-CICIDS2018-v3), time-ordered scenario.** A 200,000-flow sample: the calibration half comes from the EARLY period and the test half from the LATE period (every calibration flow starts before every test flow), each with 1% attacks.
4. The alert budget and median + k(α) × MAD thresholds are computed on the unlabeled calibration scores; the clean reference uses the labels and is only for comparison.

Options: `--model` (`iforest` default, or `autoencoder`), `--alpha` (default 0.01), `--seed`, `--n-train`, `--n-val`, `--n-target`, `--attack-rate` (0 = normal flows only), `--cal-frac`. Large files are read in two passes (time and label first, then only the needed rows), so the 20-million-flow CIC file never has to fit in memory.

### Results (week 5, NF-v3, split by time, duplicates kept)

Laptop CPU, Python 3.13.7, α = 0.01, seed 0, Isolation Forest, 29 Dec 2026.

`python -m src.ocad_tt.data data/NF-UNSW-NB15-v3.csv`: 2,365,424 flows (2,237,731 normal, 127,693 attack), 47 features, 22 Jan → 18 Feb 2015. Time split: 200,000 train | 50,000 validation | 2,097,958 test (1,987,727 normal + 110,231 attack, all nine attack types present).

`python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v3.csv` (31 s):

```text
mean test score  normal: 0.4200 | attack: 0.4843  (OK, attacks higher)
within-dataset ROC-AUC: 0.8812  (target >= 0.80)
AUC per attack type: Analysis 0.8587 | Backdoor 0.8923 | DoS 0.8564 | Exploits 0.8621 | Fuzzers 0.8993
                     Generic 0.9019 | Reconnaissance 0.8787 | Shellcode 0.8790 | Worms 0.8549
```

`python -m src.ocad_tt.run_v0 --unsw data/NF-UNSW-NB15-v3.csv --target data/NF-CICIDS2018-v3.csv` (74 s):

```text
source: train normals 22 Jan 2015 11:49 -> 14:03 | validation normals 50000 | later test normals 1987727
target: 20115529 flows | calibration 100000 (EARLY: 14 Feb 2018 12:28 -> 21 Feb 21:02, 1% attacks)
                        | test 100000 (LATE: 21 Feb 2018 21:02 -> 2 Mar 20:04, 99000 normal + 1000 attack)
source in-domain test FPR (direct threshold): 0.0111 (violation ratio 1.11)
theoretical 95% FPR bound for n = 50000 validation normals: 0.01074 (1.07 x alpha)
method             threshold      FPR FPR/alpha  recall precision     F1
(a) direct            0.6327   0.1706     17.06   0.042     0.002  0.005
(b) alert budget      0.7262   0.0088      0.88   0.001     0.001  0.001
(c) median+k*MAD      0.6310   0.1725     17.25   0.042     0.002  0.005
(d) clean ref.        0.7262   0.0088      0.88   0.001     0.001  0.001
```

Same run with the autoencoder, `--model autoencoder` (PyTorch CPU, 85 s):

```text
source in-domain test FPR (direct threshold): 0.0089 (violation ratio 0.89)
method             threshold      FPR FPR/alpha  recall precision     F1
(a) direct            0.2133   0.9986     99.86   1.000     0.010  0.020
(b) alert budget     14.3437   0.0095      0.95   0.005     0.005  0.005
(c) median+k*MAD     12.4647   0.1026     10.26   0.020     0.002  0.004
(d) clean ref.       14.3503   0.0095      0.95   0.005     0.005  0.005
```

Inside UNSW the direct threshold keeps the planned false alarm rate (1.11 × α, close to the 1.07 × bound). Moved unchanged to CIC it gives 17 times more false alarms than planned; median + k × MAD breaks in the same way. With the autoencoder the effect is even larger: the reconstruction errors of CIC flows are on a different scale, so the moved threshold raises an alarm for 99.9% of the normal CIC flows (99.86 × α). In both cases the label-free alert budget, computed on earlier CIC traffic, stays at α on later CIC traffic (0.88 × α and 0.95 × α) and matches the labelled clean reference. Recall on CIC is very low for every threshold that keeps false alarms near α (the autoencoder's direct threshold reaches recall 1.0 only because it flags almost every flow): the UNSW-trained model hardly separates CIC attacks from CIC normal traffic, which is a limitation of cross-network detection, not of the threshold methods. The 200,000 training normals cover about two hours of UNSW traffic. These are single-run results (one seed, one direction, one α); the full study repeats them over seeds, directions, α values and calibration sizes.

Earlier result (weeks 3–4, NF-v2, duplicates removed, random split): direct 0.11 × α, alert budget 0.96 × α, MAD 16.51 × α. It is replaced by the run above, because removing duplicates shrank NF-UNSW-NB15-v2 from 2,390,275 to 241,206 flows (advisor, 17 Dec: keep the data, split by time).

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

## Current status (week 5)

**Done this week**
 - Data loading pipeline (`src/ocad_tt/data.py`) updated for NetFlow v3 datasets (`NF-UNSW-NB15-v3` and `NF-CSE-CIC-IDS2018-v3`): duplicate flows are retained (no deduplication), and IP, port, and timestamp columns are excluded from model features (timestamps are used strictly for chronological ordering).
- Label-free and reference threshold methods (`src/ocad_tt/thresholds.py` with `method="higher"`), evaluation metrics (`src/ocad_tt/evaluate.py`), and disjoint target scenario sampling (`src/ocad_tt/scenarios.py`) implemented with automated `pytest` coverage.
- GP1 report sections (Sections 1.4, 2, 7, 8, and 9 with Streamlit wireframes) updated in `docs/GP1_Report_OCAD-TT.docx`.

- v0 re-run on NF-v3 with the time split and all duplicates kept: `train_if.py` (ROC-AUC 0.8812) and `run_v0.py` (UNSW → CIC, results in [How to run v0](#how-to-run-v0)); dataset statistics in `data/README.md`.

**Next week**
- Complete Section 5 (ConOps), Section 4 NFR runtime metrics, and remaining report updates ahead of GP1 submission.

**Open questions**
- **Resolved (17 December meeting):** Duplicate flows are kept and data is split chronologically using NetFlow v3 timestamps (UNSW: first 200,000 normal flows for training, next 50,000 for validation, remainder for test; CIC: early window for calibration, later window for test). Confirmation on dropping IP/port columns is pending advisor reply.
