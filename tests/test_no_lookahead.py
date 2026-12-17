"""Every forecast may use only data known at its origin. These tests change the future and
check that nothing computed at the origin moves."""

import numpy as np
import pandas as pd

from fmbench.fm_postprocess import CAL_MIN, calibrate
from fmbench.risk import CONF_MIN, var_forecasts
from fmbench.targets import forward_sum


def test_forward_sum_covers_the_next_h_days():
    x = pd.Series([1.0, 2.0, 4.0, 8.0, 16.0])
    np.testing.assert_array_equal(forward_sum(x, 1).to_numpy(), [2, 4, 8, 16, np.nan])
    np.testing.assert_array_equal(forward_sum(x, 2).to_numpy(), [6, 12, 24, np.nan, np.nan])


def _forecasts(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"origin": dates, "var": rng.uniform(0.5, 2.0, n)})


def test_calibration_uses_only_targets_known_at_the_origin():
    n, h, t = 800, 5, 600
    g = _forecasts(n)
    rng = np.random.default_rng(1)
    var = pd.Series(rng.uniform(0.5, 2.0, n + h), index=pd.bdate_range("2020-01-01", periods=n + h))
    k = calibrate(g, forward_sum(var, h), h)
    assert k.iloc[: CAL_MIN + h - 1].isna().all() and k.notna().iloc[CAL_MIN + h :].all()

    # the target of origin s ends on day s + h; at origin t, days after t are unknown
    future = var.copy()
    future.iloc[t + 1 :] *= 10
    k_future = calibrate(g, forward_sum(future, h), h)
    np.testing.assert_allclose(k.iloc[: t + 1], k_future.iloc[: t + 1])
    assert not np.allclose(k.iloc[t + 1 :], k_future.iloc[t + 1 :])


def _risk_input(n: int, r1: np.ndarray) -> pd.DataFrame:
    g = _forecasts(n)
    return g.assign(asset="X", proxy="cc", horizon=1, model="m", r1=r1, q01=np.nan, q05=np.nan)


def test_conformal_var_uses_only_returns_known_at_the_origin():
    n, t = 600, 450
    r1 = np.random.default_rng(2).standard_t(4, n) * 0.01
    base = var_forecasts(_risk_input(n, r1)).query("method == 'conformal'")
    assert len(base) == 2 * (n - CONF_MIN)  # two levels, after the burn-in

    # r1 at origin s is the return of day s + 1: at origin t it is known up to origin t - 1
    shocked = r1.copy()
    shocked[t:] *= 10
    after = var_forecasts(_risk_input(n, shocked)).query("method == 'conformal'")
    known = base.origin <= base.origin.iloc[0] + (t - CONF_MIN) * pd.offsets.BDay()
    np.testing.assert_allclose(base[known].var_q, after[known.to_numpy()].var_q)
