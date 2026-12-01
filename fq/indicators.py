"""Charles Gave's two Four Quadrants indicators (The General Theory of Portfolio
Construction, Gavekal, 2024).

* Energy axis: S&P 500 / WTI oil. Above its 7-year moving average -> +1
  (energy-efficient economy), otherwise -1.
* Currency axis: 10-year constant-duration Treasury total return / gold.
  Above its 7-year moving average -> +1 (bonds beat gold: sound currency),
  otherwise -1.

Data are monthly, so 7 years = 84 months. `short_window` > 1 compares a
smoothed ratio (e.g. its 12-month average) with the long average instead of
the raw ratio, a variant that cuts false switches.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

QUADRANTS = {
    (1, 1): "Deflationary boom",
    (1, -1): "Inflationary boom",
    (-1, -1): "Inflationary bust",
    (-1, 1): "Deflationary bust",
}

# What the book says to own in each quadrant (summary).
PLAYBOOK = {
    "Deflationary boom": "growth equities, government and corporate bonds",
    "Inflationary boom": "gold, real assets, commodities, cyclicals; avoid long bonds",
    "Inflationary bust": "cash in the safest currency, energy; avoid financial assets",
    "Deflationary bust": "long-dated government bonds; avoid the rest",
}


def ratio_signal(numerator: pd.Series, denominator: pd.Series, long_window: int = 84,
                 short_window: int = 1) -> pd.DataFrame:
    """Ratio, its short and long moving averages, and a +1/-1 signal
    (NaN until the long average exists)."""
    if short_window < 1 or long_window <= short_window:
        raise ValueError("need 1 <= short_window < long_window")
    ratio = (numerator / denominator).astype(float)
    short = ratio.rolling(short_window, min_periods=short_window).mean()
    long = ratio.rolling(long_window, min_periods=long_window).mean()
    signal = pd.Series(np.where(short > long, 1.0, -1.0), index=ratio.index)
    signal[long.isna() | short.isna()] = np.nan
    return pd.DataFrame({"ratio": ratio, "short_ma": short, "long_ma": long, "signal": signal})


def energy_signal(sp500: pd.Series, wti: pd.Series, **kw) -> pd.DataFrame:
    return ratio_signal(sp500, wti, **kw)


def currency_signal(bond_index: pd.Series, gold: pd.Series, **kw) -> pd.DataFrame:
    return ratio_signal(bond_index, gold, **kw)


def quadrant(energy: pd.Series, currency: pd.Series) -> pd.Series:
    """Name of the quadrant each month (None while a signal is missing)."""
    out = []
    for e, c in zip(energy, currency):
        out.append(None if (pd.isna(e) or pd.isna(c)) else QUADRANTS[(int(e), int(c))])
    return pd.Series(out, index=energy.index, name="quadrant", dtype=object)
