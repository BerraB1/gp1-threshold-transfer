# Data for OCAD-TT

The planned experiments use **NF-UNSW-NB15-v2** and **NF-CSE-CIC-IDS2018-v2**. The datasets are not included in the repository. The Week 2 implementation runs on synthetic data only; it does not read these files yet.

## Download and local layout

1. Visit the [University of Queensland NIDS datasets page](https://staff.itee.uq.edu.au/marius/NIDS_datasets/).
2. Find the **NetFlow V2 Datasets** section. Download NF-UNSW-NB15-v2 and NF-CSE-CIC-IDS2018-v2, checking available storage first; the latter is particularly large.
3. Extract the downloads, if necessary, and place them locally under the `data/` folder. Suggested layout:

```text
data/
  README.md
  NF-UNSW-NB15-v2/        # extracted dataset files
  NF-CSE-CIC-IDS2018-v2/  # extracted dataset files
```

These directory names are a suggested convention, **not** paths consumed by the current code. The eventual loader must explicitly document its required filenames and paths. Dataset versions, download instructions, usage terms and citations should be checked on the provider page before use or redistribution; no specific license is assumed here.

`data/*`, CSV and Parquet files are ignored by Git. The `.gitignore` exception permits this README and `.gitkeep` to be tracked; do not commit dataset files. Check `git status` before pushing.

## Planned preparation (not implemented)

According to the project proposal, duplicate flows will be removed before splitting; IP address and port columns will be excluded. Source training/validation/test and target calibration/test sets must be disjoint. Scaling will be fitted only on source training data. Attack-rate scenarios and the TTL/window-size control are planned for subsequent work. The labels used for evaluation and scenario construction must not enter the unlabeled threshold methods. See the proposal and report for the full experimental design.
