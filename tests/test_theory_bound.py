"""Theoretical 95% upper bound of the realized FPR (Table 3, Appendix B).

Expected values were computed independently with SciPy:
    bound = Beta(k, n - k + 1).ppf(0.95), k = max(1, round(n * alpha))
"""
import runpy
from pathlib import Path

import pytest

from src.theory_bound import fpr_upper_bound, main

# (alpha, n): 95% upper bound -- the nine cells of Table 3
TABLE3 = {
    (0.001, 1_000): 0.00299, (0.001, 10_000): 0.00157, (0.001, 100_000): 0.00117,
    (0.01, 1_000): 0.01565, (0.01, 10_000): 0.01169, (0.01, 100_000): 0.01052,
    (0.05, 1_000): 0.06176, (0.05, 10_000): 0.05363, (0.05, 100_000): 0.05114,
}
# the three values for 50,000 flows (as printed by src/theory_bound.py and the task sheet)
EXTRA_50K = {(0.001, 50_000): 0.00124, (0.01, 50_000): 0.01074, (0.05, 50_000): 0.05161}


@pytest.mark.parametrize("key, expected", list(TABLE3.items()) + list(EXTRA_50K.items()))
def test_upper_bound_matches_table3(key, expected):
    alpha, n = key
    assert fpr_upper_bound(alpha, n) == pytest.approx(expected, abs=1e-5)


def test_bound_is_always_above_alpha():
    for alpha, n in list(TABLE3) + list(EXTRA_50K):
        assert fpr_upper_bound(alpha, n) > alpha


def test_bound_gets_tighter_with_more_calibration_data():
    for alpha in (0.001, 0.01, 0.05):
        b = [fpr_upper_bound(alpha, n) for n in (1_000, 10_000, 100_000)]
        assert b[0] > b[1] > b[2]


def test_appendix_b_claim_2_99_times_alpha():
    assert fpr_upper_bound(0.001, 1_000) / 0.001 == pytest.approx(2.99, abs=0.01)


# ---------- command-line table (python -m src.theory_bound) ----------
def test_main_prints_table3_and_the_50k_rows(capsys):
    main()
    out = capsys.readouterr().out.splitlines()
    assert out[0].split() == ["alpha", "n", "n*alpha", "upper95", "upper/alpha"]
    assert len(out) == 1 + 9 + 3                      # header + nine Table 3 cells + three n = 50,000 rows
    first = out[1].split()                            # alpha = 0.001, n = 1000
    assert first[:3] == ["0.001", "1000", "1"]
    assert float(first[3]) == pytest.approx(0.00299, abs=1e-5)
    assert float(first[4]) == pytest.approx(2.99, abs=0.01)
    assert out[-3].startswith("n=50000 0.001")


def test_running_the_file_as_a_script_prints_the_same_table(capsys):
    script = Path(__file__).resolve().parents[1] / "src" / "theory_bound.py"
    runpy.run_path(str(script), run_name="__main__")
    out = capsys.readouterr().out
    assert out.startswith("alpha  n  n*alpha  upper95  upper/alpha")
