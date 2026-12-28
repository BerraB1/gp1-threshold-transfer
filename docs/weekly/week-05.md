# Week 05 Progress Summary

## Goal
Migrate from deduplicated NetFlow v2 to **NetFlow v3** with **chronological splitting (keeping duplicate flows)**, integrate a basic **Autoencoder** into `v0`, re-run `v0`, and complete **Section 6 (System Architecture and Design Decisions)**.

## Key Changes Since Week 4
- **Datasets:** `NF-UNSW-NB15-v3` and `NF-CSE-CIC-IDS2018-v3` (with timestamp columns).
- **Duplicates:** Retained (no deduplication before splitting).
- **Splitting:** Chronological ordering using timestamps (excluded from model features along with IP and port columns):
  - Source (`NF-UNSW-NB15-v3`): first 200,000 normal flows for train, next 50,000 for validation, remainder for test.
  - Target (`NF-CSE-CIC-IDS2018-v3`): calibration from an earlier window, test from a later window with controlled attack rates.

## Team Deliverables
- **Data, Split & `v0` (`Aslıhan`):** v3 check, `data.py` / `test_data.py` / `train_if.py` / `run_v0.py` (`--model`), Isolation Forest retraining, 4-method `v0` results table, stats in `README.md` and `data/README.md`, slides, Report Sections 3, 8.1, Appendix C row 7, and `[X]` values.
- **Scenario, Autoencoder, Setup & Section 6 (`Ceren`):** Time-ordered CIC scenario (`scenarios.py`), Autoencoder (`models.py`, `fit / score`), unit tests, `README.md` setup steps, Report Sections 1.2–1.3, 2, 4, 5, 6, 9, Appendix C rows 1–2, slides, advisor email, and Week 5 issues.
- **Docs & Coordination (`Berra`):** `docs/meetings/2026-12-17.md`, `docs/weekly/week-05.md`, `README.md` (`Current status`) update, and Teams upload of the updated `docs/GP1_Report_OCAD-TT.docx`.
