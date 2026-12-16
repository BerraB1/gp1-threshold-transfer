# Week 04 Progress Summary (Ending 17 December 2026)

## Milestone Goal
Complete `Section 5` (Requirement Analysis & ConOps), `Section 9` (External Interface Requirements & Streamlit wireframes), and end-to-end `v0` execution on real NetFlow v2 data (`NF-UNSW-NB15-v2` $\rightarrow$ `NF-CSE-CIC-IDS2018-v2`).

## Completed Work
- **Data Pipeline & Deduplication (`Berra`):** Verified `src/ocad_tt/data.py` on `NF-UNSW-NB15-v2` (2,390,275 raw $\rightarrow$ 241,206 unique flows; 199,838 normal, 41,368 attack; 39 features without IP/port) and prepared chunked loading support for `NF-CSE-CIC-IDS2018-v2`.
- **Threshold Methods (`Aslıhan`):** Implemented the remaining label-free and reference threshold rules in `src/ocad_tt/thresholds.py` with `method="higher"` quantile consistency.
- **Target Scenarios & Unit Tests (`Ceren`):** Implemented disjoint calibration/test scenario sampling (`src/ocad_tt/scenarios.py`) and expanded unit tests in `tests/`.
- **GP1 Report Updates (`All Members`):**
  - Added critical comparison for dataset/transfer literature (`[8]`, `[10]–[13]`) in Section 2 (`Berra`).
  - Added Section 9 Streamlit wireframes (Figures 3–5) and usability/accessibility notes (`Berra`).
  - Updated SDG 9/16 & MÜDEK mapping notes (Section 1.4), team coordination reflection (Section 8.1), and communication tools (Section 8.2).
- **Repository Organization:** Organized weekly logs under `docs/weekly/`, added advisor collaborator access (`Didodata`), and tracked Week 4 deliverables via GitHub Issues and Pull Requests.

## Open Items for Advisor Meeting (18 December 2026)
- Confirm the flow-level `train / validation / calibration / test` split proportions for `NF-UNSW-NB15-v2` (241,206 unique flows after deduplication vs. the 200k/50k split in the proposal).
- Finalize real-data `v0` runtime measurements and CIC dataset summary statistics in `data/README.md`.
