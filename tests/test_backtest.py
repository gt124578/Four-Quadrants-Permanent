import numpy as np
import pandas as pd
import pytest

from fq import backtest as bt
from fq.indicators import currency_signal
from fq.synthetic import make_dataset

IDX = pd.period_range("2000-01", periods=6, freq="M")


def _rets(**cols):
    base = {a: np.zeros(len(IDX)) for a in bt.ASSETS}
    base.update(cols)
    return pd.DataFrame(base, index=IDX)


def test_asset_returns_formulas():
    df = pd.DataFrame({"sp500": 100.0, "dividend": 12.0, "wti": 50.0, "gold": [100, 110, 99, 99, 99, 99],
                       "gs10": 5.0, "tbill": [6.0, 3.0, 3.0, 3.0, 3.0, 3.0], "cpi": 100.0}, index=IDX)
    r = bt.asset_returns(df)
    assert r["equities"].iloc[1] == pytest.approx(0.01)        # 12/12/100
    assert r["gold"].iloc[1:3].tolist() == pytest.approx([0.10, -0.10])
    assert r["cash"].iloc[1] == pytest.approx(0.06 / 12)        # rate known at start of month
    assert r["bonds"].iloc[1] == pytest.approx(0.05 / 12)
    assert r["inflation"].iloc[1] == pytest.approx(0.0)


def test_portfolio_of_identical_assets_returns_that_asset():
    r = _rets(**{a: np.full(len(IDX), 0.02) for a in bt.ASSETS})
    p = bt.portfolio_returns(bt.weights_permanent(IDX), r)
    assert p.tolist() == pytest.approx([0.02] * len(IDX))


def test_weights_sum_to_one():
    sig = pd.Series([np.nan, 1, -1, 1, -1, -1], index=IDX)
    w = bt.weights_gavekal_three_assets(sig).dropna()
    assert np.allclose(w.sum(axis=1), 1.0)
    assert np.allclose(bt.weights_permanent(IDX).sum(axis=1), 1.0)


def test_gavekal_weights_use_last_month_signal():
    sig = pd.Series([1, -1, 1, 1, -1, 1], index=IDX, dtype=float)
    w = bt.weights_gavekal_three_assets(sig)
    assert w.iloc[0].isna().all()                      # no signal known yet
    assert w["bonds"].iloc[1] == pytest.approx(1 / 3)  # signal of month 0 was +1
    assert w["gold"].iloc[2] == pytest.approx(1 / 3)   # signal of month 1 was -1
    assert w["gold"].iloc[1] == 0 and w["bonds"].iloc[2] == 0


def test_no_look_ahead_in_full_pipeline():
    """Changing prices after month k must not change any portfolio return up to k."""
    df = make_dataset(seed=3)
    k = 400
    shocked = df.copy()
    shocked.iloc[k + 1:, shocked.columns.get_indexer(["gold", "wti", "sp500"])] *= 3.0
    shocked.iloc[k + 1:, shocked.columns.get_indexer(["gs10"])] += 4.0

    def run(d):
        r = bt.asset_returns(d)
        sig = currency_signal(bt.wealth_index(r["bonds"]), d["gold"])["signal"]
        return bt.portfolio_returns(bt.weights_gavekal_three_assets(sig), r)

    a, b = run(df), run(shocked)
    pd.testing.assert_series_equal(a.iloc[: k + 1], b.iloc[: k + 1])
    assert not np.allclose(a.iloc[k + 1:].dropna(), b.iloc[k + 1:].dropna())


def test_missing_return_gives_nan_portfolio():
    r = _rets(gold=[0.0, np.nan, 0.0, 0.0, 0.0, 0.0])
    p = bt.portfolio_returns(bt.weights_permanent(IDX), r)
    assert np.isnan(p.iloc[1]) and p.drop(IDX[1]).notna().all()


def test_max_drawdown_and_cagr():
    r = pd.Series([0.1, -0.5, 0.2])
    assert bt.max_drawdown(r) == pytest.approx(-0.5)
    assert bt.cagr(pd.Series([0.01] * 12)) == pytest.approx(1.01 ** 12 - 1)
    assert bt.cagr(pd.Series([0.01] * 24)) == pytest.approx(1.01 ** 12 - 1)


def test_real_return_is_zero_when_matching_inflation():
    r = pd.Series([0.003] * 24, index=pd.period_range("2000-01", periods=24, freq="M"))
    noise = r + np.tile([0.01, -0.01], 12)
    m = bt.metrics(noise, inflation=noise, cash=r * 0)
    assert m["cagr_real"] == pytest.approx(0.0, abs=1e-12)
    assert m["months"] == 24


def test_returns_by_quadrant_uses_following_month():
    q = pd.Series(["Deflationary boom", "Inflationary bust"] * 3, index=IDX)
    # equities earn +1% in months that FOLLOW a deflationary boom reading
    r = _rets(equities=[0.0, 0.01, -0.02, 0.01, -0.02, 0.01])
    t = bt.returns_by_quadrant(r, q)
    assert t.loc["Deflationary boom", "equities"] == pytest.approx(1.01 ** 12 - 1)
    assert t.loc["Inflationary bust", "equities"] == pytest.approx(0.98 ** 12 - 1)
    assert t["months"].sum() == len(IDX) - 1


def test_tilt_zero_is_browne_and_weights_sum_to_one():
    e = pd.Series([1, -1, 1, 1, -1, 1], index=IDX, dtype=float)
    c = pd.Series([-1, -1, 1, 1, 1, -1], index=IDX, dtype=float)
    w0 = bt.weights_tilted(e, c, 0.0).dropna()
    assert np.allclose(w0, 0.25)
    for tilt in (0.25, 0.5, 1.0):
        w = bt.weights_tilted(e, c, tilt)
        assert w.iloc[0].isna().all()                  # no signal known yet
        assert np.allclose(w.dropna().sum(axis=1), 1.0)
        assert (w.dropna() >= 0).all().all()


def test_tilt_each_axis_moves_its_own_pair_with_last_month_signal():
    e = pd.Series([1, -1, 1, 1, -1, 1], index=IDX, dtype=float)
    c = pd.Series([-1, 1, 1, 1, 1, -1], index=IDX, dtype=float)
    w = bt.weights_tilted(e, c, 0.5)
    # month 1 uses month 0 signals: energy +1 -> equities, currency -1 -> gold
    assert w.iloc[1].to_dict() == pytest.approx(
        {"equities": 0.375, "cash": 0.125, "gold": 0.375, "bonds": 0.125})
    # month 2 uses month 1 signals: energy -1 -> cash, currency +1 -> bonds
    assert w.iloc[2].to_dict() == pytest.approx(
        {"equities": 0.125, "cash": 0.375, "gold": 0.125, "bonds": 0.375})
    only_e = bt.weights_tilted(e, c, 0.5, use_currency=False)
    assert (only_e[["bonds", "gold"]].dropna() == 0.25).all().all()
    only_c = bt.weights_tilted(e, c, 0.5, use_energy=False)
    assert (only_c[["equities", "cash"]].dropna() == 0.25).all().all()
    full = bt.weights_tilted(e, c, 1.0)
    assert full.iloc[1].to_dict() == pytest.approx(
        {"equities": 0.5, "cash": 0.0, "gold": 0.5, "bonds": 0.0})


def test_tilt_out_of_range_raises():
    e = pd.Series(1.0, index=IDX)
    with pytest.raises(ValueError):
        bt.weights_tilted(e, e, 1.5)


def test_tilted_portfolio_has_no_look_ahead():
    from fq.indicators import energy_signal
    df = make_dataset(seed=5)
    k = 420
    shocked = df.copy()
    shocked.iloc[k + 1:, shocked.columns.get_indexer(["gold", "wti", "sp500"])] *= 2.5

    def run(d):
        r = bt.asset_returns(d)
        cs = currency_signal(bt.wealth_index(r["bonds"]), d["gold"])["signal"]
        es = energy_signal(d["sp500"], d["wti"])["signal"]
        return bt.portfolio_returns(bt.weights_tilted(es, cs, 0.5), r)

    pd.testing.assert_series_equal(run(df).iloc[: k + 1], run(shocked).iloc[: k + 1])
