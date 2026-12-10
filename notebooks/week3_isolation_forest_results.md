# Week 3: Isolation Forest on real NF-UNSW-NB15-v2 data

Owner: Aslıhan Kaçmaz. Run on 10 Dec 2026 (Python 3.13.7, Windows laptop).

## How to reproduce

```bash
python -m src.ocad_tt.data data/NF-UNSW-NB15-v2.csv --ignore-ids
python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v2.csv
```

`train_if` uses Berra's loader with `dedup_ignoring_ids=True`: IP/port columns are dropped first, then duplicate rows are removed. This way no identical feature vector can appear in both the training and the test set (see data/README.md). Scores are saved to `data/scores/` (not in Git) for next week's threshold methods.

## Data and split

| | Flows |
|---|---|
| Raw flows | 2,390,275 |
| After IP/port removal and duplicate removal | 241,206 (199,838 normal, 41,368 attack) |
| Training (normal only) | 119,902 |
| Validation (normal only) | 29,975 |
| Test | 91,329 (49,961 normal + 41,368 attack) |

Normal flows are split at random (60% / 15% / 25%, seed 0). All attack flows go to the test set. The scaler and the model are fitted on the training normals only; `contamination` is not used.

## Results

- Mean test score: normal 0.4072, attack 0.5198. Attacks get higher scores, so the score direction is correct (higher = more anomalous).
- **Within-dataset ROC-AUC: 0.8625** (success criterion in the proposal: ≥ 0.80).

ROC-AUC per attack type (each attack type vs. all test normals):

| Attack type | Test flows | ROC-AUC |
|---|---|---|
| Analysis | 762 | 0.8532 |
| Backdoor | 679 | 0.8788 |
| DoS | 3,803 | 0.8620 |
| Exploits | 22,965 | 0.8521 |
| Fuzzers | 7,399 | 0.8778 |
| Generic | 4,255 | 0.8908 |
| Reconnaissance | 1,142 | 0.8714 |
| Shellcode | 300 | 0.8279 |
| Worms | 63 | 0.9202 |

Worms has only 63 test flows, so its AUC is less reliable.

## Notes and open points

- The proposal planned 200,000 training and 50,000 validation normals. After removing duplicates without IP/port, only 199,838 normal flows remain, so the split was scaled down (60/15/25). To be discussed with the team and the advisor.
- Results are for one seed (0). Five seeds are planned for the final experiments.
- The whole script, including reading the CSV, took about 7 seconds on a laptop.
