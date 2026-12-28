# Week 3: Isolation Forest on real NF-UNSW-NB15-v2 data

> **Update (week 5, 29 Dec 2026):** these week-3 results used NF-UNSW-NB15-v2 with duplicates removed and a random split (241,206 flows). They are replaced by the NF-UNSW-NB15-v3 run with all duplicates kept and a time split (first 200,000 normals train, next 50,000 validation, later flows test): `python -m src.ocad_tt.train_if data/NF-UNSW-NB15-v3.csv` gives **ROC-AUC 0.8812** on 2,097,958 later test flows (1,987,727 normal + 110,231 attack); per attack type 0.8549 (Worms) to 0.9019 (Generic). See the README section "How to run v0".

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

# Week 3: NF-CSE-CIC-IDS2018-v2 check

Run on 10 Dec 2026 on the same laptop:

```bash
python -m src.ocad_tt.check_cic data/NF-CSE-CIC-IDS2018-v2.csv
```

The script reads the CSV in chunks of 1,000,000 rows, so the whole file is never loaded at once.

| | Value |
|---|---|
| Download | ZIP from the University of Queensland RDM page (Open Access); the CSV is inside the `data/` folder of the ZIP |
| CSV size on disk | 3.22 GB (UNSW: about 0.43 GB) |
| Columns | 45, the same as UNSW; 39 features after dropping IP/port, Label and Attack |
| Flows | 18,893,708 (normal 16,635,567, attack 2,258,141 = 12.0%) |
| Estimated memory for a full pandas load | 9.7 GB |
| Chunked read time | 33 s |

The flow counts match the numbers on the dataset page (18,893,708 flows, 2,258,141 attacks). Duplicates were not removed in this check.

Attack types (14):

| Attack type | Flows |
|---|---|
| DDOS attack-HOIC | 1,080,858 |
| DoS attacks-Hulk | 432,648 |
| DDoS attacks-LOIC-HTTP | 307,300 |
| Bot | 143,097 |
| Infilteration | 116,361 |
| SSH-Bruteforce | 94,979 |
| DoS attacks-GoldenEye | 27,723 |
| FTP-BruteForce | 25,933 |
| DoS attacks-SlowHTTPTest | 14,116 |
| DoS attacks-Slowloris | 9,512 |
| Brute Force -Web | 2,143 |
| DDOS attack-LOIC-UDP | 2,112 |
| Brute Force -XSS | 927 |
| SQL Injection | 432 |

## Conclusions

- Both datasets have the same 39 features after dropping IP/port, as planned in the proposal.
- A full pandas load (about 9.7 GB) is too large for a typical laptop. Plan: read in chunks, drop IP/port and the text columns early, store features as float32, and draw a stratified subsample (as planned in the proposal). Subsampling is next week's work.
- CIC has about 8 times more flows than UNSW, more attack types (14 vs. 9) and a higher attack share (12.0% vs. about 4%).
- How many duplicates CIC has after dropping IP/port is not known yet; it should be checked with the same rule as UNSW.
