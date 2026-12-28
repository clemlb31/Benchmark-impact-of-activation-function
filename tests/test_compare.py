import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import compare


@pytest.mark.parametrize("name", [n for n, _ in compare.TASKS.values()])
def test_every_gelu_run_has_a_relu_twin(name):
    runs = compare.load_runs(name)
    assert len(runs) == 24
    assert {k[1:] for k in runs if k[0] == "relu"} == {k[1:] for k in runs if k[0] == "gelu"}


def test_identical_activations_give_a_ratio_of_one_on_average():
    rng = np.random.default_rng(0)
    relu, gelu = np.exp(rng.normal(size=(2, 2000)) * 0.1)
    s = compare.log_ratio_summary(relu, gelu)
    assert s["low"] < 1 < s["high"]


def test_known_ratio_is_recovered():
    relu = np.exp(np.random.default_rng(0).normal(size=50))
    s = compare.log_ratio_summary(relu, 1.2 * relu)
    assert s["ratio"] == pytest.approx(1.2)
    assert s["gelu_wins"] == 0


def test_large_batch_without_batch_norm_breaks_gelu_on_beverage():
    runs = compare.load_runs("brevage")
    for seed in compare.SEEDS:
        relu, gelu = (runs[a, 2048, seed, False]["final_test_loss"]["mse_mean"] for a in ("relu", "gelu"))
        assert gelu > 10 * relu
