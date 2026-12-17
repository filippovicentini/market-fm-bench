"""Losses and tests behave as their definitions say."""

import numpy as np
import pandas as pd

from fmbench.evaluate import qlike
from fmbench.risk import christoffersen, kupiec, pinball
from fmbench.significance import diebold_mariano


def test_qlike_is_zero_at_the_truth_and_penalizes_under_forecasts_more():
    y = pd.Series([1.0, 2.0])
    np.testing.assert_allclose(qlike(y, y), 0.0, atol=1e-12)
    assert (qlike(y, y / 2) > qlike(y, y * 2)).all()


def test_pinball_is_minimized_by_the_true_quantile():
    r = pd.Series(np.random.default_rng(0).standard_normal(200_000))
    true_q = np.quantile(r, 0.05)
    losses = {q: pinball(r, pd.Series(q, index=r.index), 0.05).mean() for q in (-2.5, true_q, -1.0)}
    assert min(losses, key=losses.get) == true_q


def test_var_tests_have_the_right_size_and_power():
    rng = np.random.default_rng(1)
    reps, n, a = 1000, 2000, 0.05
    null = [rng.random(n) < a for _ in range(reps)]
    assert 0.03 < np.mean([kupiec(h, a) < 0.05 for h in null]) < 0.07
    assert 0.03 < np.mean([christoffersen(h, a)[1] < 0.05 for h in null]) < 0.07

    assert kupiec(rng.random(n) < 2 * a, a) < 1e-6  # twice as many breaches
    clustered = np.repeat(rng.random(n // 5) < a, 5)  # breaches in runs of five
    assert christoffersen(clustered, a)[0] < 1e-6


def test_diebold_mariano_sign_and_power():
    rng = np.random.default_rng(2)
    a = pd.Series(rng.exponential(1.0, 3000))
    b = a + 0.1 + rng.normal(0, 0.3, 3000)  # b loses more
    stat, p = diebold_mariano(a, b, horizon=1)
    assert stat < 0 and p < 0.01
