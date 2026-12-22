"""Regression tests: a badly diverged 100-step run used to PASS.

The losses are from real 100-step DPO runs (pythia-70m, logged every 10 steps).
"""

import pytest

from canary.collect.metrics import detect_loss_divergence
from canary.compare.stats import CheckStatus, compare_to_baseline
from tests.test_compare import make_metrics

BASELINE = [0.689, 0.691, 0.718, 0.699, 0.715, 0.716, 0.690, 0.695, 0.666, 0.704, 0.698]
REPEAT = [0.691, 0.684, 0.716, 0.700, 0.676, 0.717, 0.701, 0.711, 0.675, 0.693, 0.696]
HIGH_LR = [3.261, 13.197, 15.67, 39.899, 283.684, 266.946, 218.79, 232.744, 170.356, 120.472, 136.502]


@pytest.mark.parametrize(
    "losses,expected",
    [(BASELINE, False), (REPEAT, False), (HIGH_LR, True), (HIGH_LR[:5], False), ([], False)],
)
def test_short_run_divergence(losses, expected):
    assert detect_loss_divergence(losses) is expected


@pytest.mark.parametrize(
    "final_loss,status",
    [(0.70, CheckStatus.PASS), (1.20, CheckStatus.WARN), (136.5, CheckStatus.FAIL)],
)
def test_final_loss_severity(final_loss, status):
    report = compare_to_baseline(
        make_metrics(run_id="current", final_loss=final_loss),
        make_metrics(run_id="baseline", final_loss=0.698),
    )
    check = next(c for c in report.checks if c.name == "final_loss")
    assert check.status == status
