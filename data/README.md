# Data for OCAD-TT

The planned experiments use **NF-UNSW-NB15-v2** and **NF-CSE-CIC-IDS2018-v2**. The datasets are not included in the repository. 
 
The `--demo` run of `src.ocad_tt.run_v0` uses synthetic data. The loader `src/ocad_tt/data.py` reads the real NF-UNSW-NB15-v2 CSV; the CIC loader is not implemented yet.
## Download and local layout

1. Visit the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/).
2. Find the **NetFlow V2 Datasets** section. Download NF-UNSW-NB15-v2 and NF-CSE-CIC-IDS2018-v2, checking available storage first; the latter is particularly large.
3. Extract the downloads, if necessary, and place them locally under the `data/` folder. Suggested layout:

```text
data/
  README.md
  NF-UNSW-NB15-v2.csv
  NF-CSE-CIC-IDS2018-v2.csv
```
Place each CSV directly in data/ with exactly these names; the commands below expect these paths.

These directory names are a suggested convention, **not** paths consumed by the current code. The eventual loader must explicitly document its required filenames and paths. Dataset versions, download instructions, usage terms and citations should be checked on the provider page before use or redistribution; no specific license is assumed here.

`data/*`, CSV and Parquet files are ignored by Git. The `.gitignore` exception permits this README and `.gitkeep` to be tracked; do not commit dataset files. Check `git status` before pushing.

## Loader (Week 3)

```bash
python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv
python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv --ignore-ids
```

`load_netflow(path)` returns `X` (39 features, IP/port dropped), `y` (0 normal, 1 attack) and `attack_type`.

Observed on NF-UNSW-NB15-v2:

| Duplicate handling | Flows | Normal | Attack |
|---|---|---|---|
| Exact duplicates (IP/port included), then drop IP/port | 2,390,275 | 2,295,222 | 95,053 |
| Drop IP/port first, then duplicates (`--ignore-ids`) | 241,206 | 199,838 | 41,368 |

Without IP/port, about 90% of the flows share a feature vector with another flow. Open design question: how to split train/validation/calibration/test without leakage between identical feature vectors.

Observed on NF-CSE-CIC-IDS2018-v2 (schema matches UNSW; chunked `--ignore-ids` runtime: 1.20 minutes / ~72 seconds):

| Duplicate handling | Flows | Normal | Attack | Attack rate |
|---|---|---|---|---|
| Raw CSV (before deduplication) | 18,893,708 | — | — | 12.0% |
| Drop IP/port first, then duplicates (`--ignore-ids`) | 8,983,929 | 8,436,211 | 547,718 | 6.1% |

Without IP/port, about 48% of the CIC flows remain after duplicate removal (compared to ~10% in UNSW), and the attack rate drops from 12.0% to 6.1% (indicating that most duplicates are attack flows). The 8,436,211 unique normal flows are sufficient for the 200,000-flow target sample.

## Planned preparation (splitting and scaling not implemented)

According to the project proposal, duplicate flows will be removed before splitting; IP address and port columns will be excluded. Source training/validation/test and target calibration/test sets must be disjoint. Scaling will be fitted only on source training data. Attack-rate scenarios and the TTL/window-size control are planned for subsequent work. The labels used for evaluation and scenario construction must not enter the unlabeled threshold methods. See the proposal and report for the full experimental design.
