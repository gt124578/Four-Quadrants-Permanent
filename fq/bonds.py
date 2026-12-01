"""Total return of a constant-maturity (10-year) US Treasury bond, built from yields.

Charles Gave's currency axis uses the total return of a 10-year constant-duration
Treasury against gold. No free series gives that total return back to the 1950s,
so we rebuild it from the monthly 10-year yield (FRED GS10) with the standard
par-bond method:

* at the start of month t we buy a 10-year par bond, so its coupon equals the
  yield y[t-1];
* one month later it has 10 - 1/12 years left and is repriced at yield y[t];
* we sell it and buy a new par bond, which keeps the maturity constant.

Monthly return = coupon accrued (y[t-1] / 12) + price change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def par_bond_price(coupon: np.ndarray, yld: np.ndarray, years: float, freq: int = 2) -> np.ndarray:
    """Price (per 1 of face value) of a bond paying `coupon` (annual rate, decimal),
    discounted at `yld` (annual, decimal, compounded `freq` times a year),
    with `years` left to maturity. Fractional periods use the closed-form annuity."""
    coupon = np.asarray(coupon, dtype=float)
    yld = np.asarray(yld, dtype=float)
    n = years * freq
    per_y = yld / freq
    per_c = coupon / freq
    small = np.abs(per_y) < 1e-12
    safe_y = np.where(small, 1.0, per_y)
    disc = (1.0 + safe_y) ** (-n)
    annuity = np.where(small, n, (1.0 - disc) / safe_y)
    disc = np.where(small, 1.0, disc)
    return per_c * annuity + disc


def constant_maturity_total_return(yield_pct: pd.Series, maturity: float = 10.0,
                                   periods_per_year: int = 12) -> pd.Series:
    """Monthly total returns of a constant-maturity bond from yields in percent.

    The first value is NaN (no previous yield to buy the bond at)."""
    y = yield_pct.astype(float) / 100.0
    y_prev = y.shift(1)
    dt = 1.0 / periods_per_year
    price = par_bond_price(y_prev.to_numpy(), y.to_numpy(), maturity - dt)
    ret = pd.Series(price - 1.0 + y_prev.to_numpy() * dt, index=yield_pct.index)
    ret.iloc[0] = np.nan
    return ret.rename("bonds")
