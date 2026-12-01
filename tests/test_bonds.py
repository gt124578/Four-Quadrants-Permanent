import numpy as np
import pandas as pd
import pytest

from fq.bonds import constant_maturity_total_return, par_bond_price


def _yields(*vals):
    return pd.Series(vals, index=pd.period_range("2000-01", periods=len(vals), freq="M"))


def test_par_bond_prices_at_par():
    for y in (0.01, 0.05, 0.12):
        assert par_bond_price(y, y, 9.9)[()] == pytest.approx(1.0, abs=1e-12)


def test_first_return_is_nan():
    assert np.isnan(constant_maturity_total_return(_yields(5, 5)).iloc[0])


def test_unchanged_yield_earns_the_coupon():
    r = constant_maturity_total_return(_yields(5.0, 5.0, 5.0))
    assert r.iloc[1] == pytest.approx(0.05 / 12, abs=1e-12)


def test_rate_rise_loses_about_duration_times_move():
    # modified duration of a 10y 5% par bond is about 7.8
    r = constant_maturity_total_return(_yields(5.0, 6.0)).iloc[1]
    assert -0.085 < r < -0.065


def test_convexity_gain_beats_loss():
    up = constant_maturity_total_return(_yields(5.0, 6.0)).iloc[1]
    down = constant_maturity_total_return(_yields(5.0, 4.0)).iloc[1]
    coupon = 0.05 / 12
    assert (down - coupon) > -(up - coupon) > 0


def test_zero_yield_is_finite():
    r = constant_maturity_total_return(_yields(0.0, 0.0, 0.5))
    assert r.iloc[1] == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(r.iloc[2]) and r.iloc[2] < 0
