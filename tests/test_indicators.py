import numpy as np
import pandas as pd
import pytest

from fq import backtest as bt
from fq.indicators import QUADRANTS, currency_signal, quadrant, ratio_signal
from fq.synthetic import make_dataset


def _s(vals):
    return pd.Series(np.asarray(vals, float), index=pd.period_range("1990-01", periods=len(vals), freq="M"))


def test_warmup_is_nan_then_signal_defined():
    out = ratio_signal(_s(np.arange(1, 101)), _s(np.ones(100)), long_window=84)
    assert out["signal"].iloc[:83].isna().all()
    assert out["signal"].iloc[83:].notna().all()


def test_rising_ratio_gives_plus_one_falling_gives_minus_one():
    up = ratio_signal(_s(np.linspace(1, 2, 120)), _s(np.ones(120)))["signal"].dropna()
    down = ratio_signal(_s(np.linspace(2, 1, 120)), _s(np.ones(120)))["signal"].dropna()
    assert (up == 1).all() and (down == -1).all()


def test_ratio_uses_denominator():
    # numerator flat, denominator falling -> ratio rising
    sig = ratio_signal(_s(np.ones(120)), _s(np.linspace(2, 1, 120)))["signal"].dropna()
    assert (sig == 1).all()


def test_smoothing_ignores_one_month_spike():
    vals = np.linspace(1, 2, 120)
    vals[100] = 0.5  # one-month crash
    raw = ratio_signal(_s(vals), _s(np.ones(120)), short_window=1)["signal"]
    smooth = ratio_signal(_s(vals), _s(np.ones(120)), short_window=12)["signal"]
    assert raw.iloc[100] == -1
    assert smooth.iloc[100] == 1


@pytest.mark.parametrize("short,long", [(0, 84), (84, 84), (90, 84)])
def test_bad_windows_raise(short, long):
    with pytest.raises(ValueError):
        ratio_signal(_s(np.ones(100)), _s(np.ones(100)), long_window=long, short_window=short)


def test_quadrant_mapping_matches_the_book():
    e = _s([1, 1, -1, -1, np.nan])
    c = _s([1, -1, -1, 1, 1])
    q = quadrant(e, c).tolist()
    assert q == ["Deflationary boom", "Inflationary boom", "Inflationary bust",
                 "Deflationary bust", None]
    assert len(set(QUADRANTS.values())) == 4


@pytest.mark.parametrize("seed", range(1, 8))
def test_currency_signal_flags_inflationary_regimes(seed):
    """On synthetic data where gold rallies and yields rise in inflationary regimes,
    the bonds/gold signal must read -1 more often there than in deflationary ones."""
    df = make_dataset(seed=seed)
    r = bt.asset_returns(df)
    s = currency_signal(bt.wealth_index(r["bonds"]), df["gold"])["signal"]
    infl = df["true_regime"].str.startswith("infl")
    m = s.notna()
    assert (s[m & infl] < 0).mean() > (s[m & ~infl] < 0).mean() + 0.1
