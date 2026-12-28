# Data for OCAD-TT

The experiments use **NF-UNSW-NB15-v3** (source network) and **NF-CSE-CIC-IDS2018-v3** (target network). The datasets are not included in the repository.

The `--demo` run of `src.ocad_tt.run_v0` uses synthetic data and needs no files here.

## Download and local layout

1. Visit the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/), section **NetFlow v3 Datasets** (53 NetFlow features).
2. Download NF-UNSW-NB15-v3 (zip, 108 MB) and NF-CSE-CIC-IDS2018-v3 (zip, 761 MB). Check free disk space first: the CIC CSV is 4.2 GB after extraction.
3. Each zip is a data package; the CSV is inside its `data/` folder. Place the CSV files directly in this folder:

```text
data/
  README.md
  NF-UNSW-NB15-v3.csv      (577 MB)
  NF-CICIDS2018-v3.csv     (4.2 GB; this is the file name inside the NF-CSE-CIC-IDS2018-v3 package)
```

`NetFlow_v3_Features.csv` in the same package lists and explains the 53 features. Dataset versions, usage terms and citations should be checked on the provider page before use or redistribution; no specific license is assumed here.

`data/*`, CSV and Parquet files are ignored by Git. The `.gitignore` exception permits this README and `.gitkeep` to be tracked; do not commit dataset files. Check `git status` before pushing.

## How the files are used (week 5)

```bash
python -m src.ocad_tt.data data/NF-UNSW-NB15-v3.csv
```

prints the number of features, flows, the time range and the time split (functions in `src/ocad_tt/data.py`).

- **Duplicates are kept.** No flow is removed (advisor, 17 Dec).
- **Model features: 47** = 53 NetFlow v3 features − 4 IP/port columns (`IPV4_SRC_ADDR`, `L4_SRC_PORT`, `IPV4_DST_ADDR`, `L4_DST_PORT`) − 2 time columns (`FLOW_START_MILLISECONDS`, `FLOW_END_MILLISECONDS`). `Label` (0 normal, 1 attack) and `Attack` (attack type) are never features.
- **Time is used only for ordering**, never as a feature: `FLOW_START_MILLISECONDS`.
- **Source split (`time_split_normals`)**: normal flows sorted by start time; the first 200,000 = training, the next 50,000 = validation (as in the proposal); test = every flow, normal or attack, that starts after the last validation flow.
- **Target scenario (`scenarios.time_scenario`)**: calibration flows from the early period, test flows from the late period; attacks added at a fixed rate (default 1%).
- **Reading large files**: first only time and label (`read_time_labels`), then only the rows the split needs (`read_rows`, float32), so the CIC file never has to fit in memory. Missing/infinite values are set to 0 and values above 1e30 are clipped (float32 limit).

## Observed statistics (29 Dec 2026)

| Dataset | Flows (duplicates kept) | Normal | Attack | Time range (`FLOW_START_MILLISECONDS`) |
|---|---|---|---|---|
| NF-UNSW-NB15-v3 | 2,365,424 | 2,237,731 | 127,693 | 22 Jan 2015 11:49 → 18 Feb 2015 12:29 |
| NF-CSE-CIC-IDS2018-v3 | 20,115,529 | 17,514,626* | 2,600,903* | v0 sample: 14 Feb → 2 Mar 2018 |

\* normal/attack counts of the CIC file as given on the provider page; the total matches our run.

NF-UNSW-NB15-v3 time split: 200,000 train normals (22 Jan 2015, 11:49 → 14:03, about two hours) | 50,000 validation normals | 2,097,958 test flows (1,987,727 normal + 110,231 attack). Attack types in the test period:

| Analysis | Backdoor | DoS | Exploits | Fuzzers | Generic | Reconnaissance | Shellcode | Worms |
|---|---|---|---|---|---|---|---|---|
| 959 | 4,616 | 5,356 | 37,126 | 27,770 | 17,246 | 14,919 | 2,101 | 138 |

## Weeks 3–4 (NF-v2, replaced)

The first version used NF-UNSW-NB15-v2 and NF-CSE-CIC-IDS2018-v2 (43 features, no timestamps) with a random split and duplicate removal after dropping IP/port. That shrank NF-UNSW-NB15-v2 from 2,390,275 to 241,206 flows and NF-CSE-CIC-IDS2018-v2 from 18,893,708 to 8,983,929 flows. At the 17 Dec meeting the advisor asked us not to shrink the data this way; the v3 files allow a time-based split instead. The old loader `load_netflow()` is kept in `data.py` for reference only.
