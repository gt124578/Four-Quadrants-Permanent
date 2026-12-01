"""Monthly backtests of the portfolios discussed in the book.

Every signal is lagged by one month: the weights held during month t only use
data known at the end of month t-1 (no look-ahead).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .bonds import constant_maturity_total_return

ASSETS = ["equities", "bonds", "gold", "cash"]


def asset_returns(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly returns from the monthly dataset (see fq.data.build_dataset).

    equities: S&P 500 price + dividends (Shiller dividends are annual, so /12)
    bonds:    10-year constant-maturity Treasury total return (from GS10)
    gold:     change in the USD gold price
    cash:     3-month T-bill rate known at the start of the month
    inflation: change in CPI
    """
    out = pd.DataFrame(index=df.index)
    out["equities"] = (df["sp500"] + df["dividend"] / 12.0) / df["sp500"].shift(1) - 1.0
    out["bonds"] = constant_maturity_total_return(df["gs10"])
    out["gold"] = df["gold"].pct_change(fill_method=None)
    out["cash"] = df["tbill"].shift(1) / 100.0 / 12.0
    out["inflation"] = df["cpi"].pct_change(fill_method=None)
    return out


def wealth_index(returns: pd.Series) -> pd.Series:
    return (1.0 + returns.fillna(0.0)).cumprod()


# ---------------------------------------------------------------- weights

def weights_constant(index: pd.Index, mix: dict[str, float]) -> pd.DataFrame:
    w = pd.DataFrame(0.0, index=index, columns=ASSETS)
    for k, v in mix.items():
        w[k] = v
    return w


def weights_permanent(index: pd.Index) -> pd.DataFrame:
    """Harry Browne's permanent portfolio: 25% each, rebalanced monthly."""
    return weights_constant(index, {a: 0.25 for a in ASSETS})


def weights_gavekal_three_assets(currency_sig: pd.Series) -> pd.DataFrame:
    """1/3 cash, 1/3 equities, 1/3 in bonds if bonds beat gold last month, else gold.
    NaN rows while the signal is not yet available."""
    lagged = currency_sig.shift(1)
    w = pd.DataFrame(0.0, index=currency_sig.index, columns=ASSETS)
    w["cash"] = 1 / 3
    w["equities"] = 1 / 3
    w["bonds"] = np.where(lagged > 0, 1 / 3, 0.0)
    w["gold"] = np.where(lagged < 0, 1 / 3, 0.0)
    w.loc[lagged.isna(), :] = np.nan
    return w


def weights_tilted(energy_sig: pd.Series, currency_sig: pd.Series, tilt: float = 0.5,
                   use_energy: bool = True, use_currency: bool = True) -> pd.DataFrame:
    """Browne's 25% x 4, tilted towards the assets of the current quadrant.

    Each axis governs one pair of assets:
      energy axis   (S&P 500 / WTI): +1 -> equities, -1 -> cash
      currency axis (bonds / gold):  +1 -> bonds,    -1 -> gold
    The favoured asset of a pair gets 25% * (1 + tilt), the other 25% * (1 - tilt).
    tilt = 0 is Browne's fixed portfolio; tilt = 1 holds only the two favoured assets.
    Signals are lagged one month. NaN rows while a used signal is missing."""
    if not 0.0 <= tilt <= 1.0:
        raise ValueError("tilt must be between 0 and 1")
    e = energy_sig.shift(1) if use_energy else pd.Series(0.0, index=energy_sig.index)
    c = currency_sig.shift(1) if use_currency else pd.Series(0.0, index=currency_sig.index)
    w = pd.DataFrame(index=energy_sig.index, columns=ASSETS, dtype=float)
    w["equities"] = 0.25 * (1 + tilt * e)
    w["cash"] = 0.25 * (1 - tilt * e)
    w["bonds"] = 0.25 * (1 + tilt * c)
    w["gold"] = 0.25 * (1 - tilt * c)
    return w


def portfolio_returns(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.Series:
    """Monthly-rebalanced portfolio return. NaN where weights or returns are missing."""
    r = returns[ASSETS].reindex(weights.index)
    port = (weights * r).sum(axis=1, min_count=len(ASSETS))
    missing = weights.isna().any(axis=1) | r.isna().any(axis=1)
    port[missing] = np.nan
    return port


# ---------------------------------------------------------------- metrics

def max_drawdown(returns: pd.Series) -> float:
    w = wealth_index(returns.dropna())
    return float((w / w.cummax() - 1.0).min())


def cagr(returns: pd.Series, periods_per_year: int = 12) -> float:
    r = returns.dropna()
    if r.empty:
        return float("nan")
    return float((1.0 + r).prod() ** (periods_per_year / len(r)) - 1.0)


def metrics(returns: pd.Series, inflation: pd.Series, cash: pd.Series) -> dict[str, float]:
    r = returns.dropna()
    infl = inflation.reindex(r.index)
    real = (1.0 + r) / (1.0 + infl) - 1.0
    excess = r - cash.reindex(r.index)
    vol = float(r.std(ddof=1) * np.sqrt(12))
    return {
        "cagr_nominal": cagr(r),
        "cagr_real": cagr(real),
        "volatility": vol,
        "max_drawdown": max_drawdown(r),
        "sharpe": float(excess.mean() * 12 / vol) if vol > 0 else float("nan"),
        "months": int(len(r)),
    }


def returns_by_label(returns: pd.DataFrame, labels: pd.Series, order: list | None = None,
                     assets: list[str] = ASSETS) -> pd.DataFrame:
    """Annualised (geometric) return of each asset in the month FOLLOWING each
    label, plus the number of months. Tests whether a signal, known in advance,
    separates asset returns."""
    lab = labels.shift(1).reindex(returns.index).dropna()
    rows = {}
    for name, idx in lab.groupby(lab).groups.items():
        sub = returns.loc[idx, assets].dropna()
        row = {a: cagr(sub[a]) for a in assets}
        row["months"] = len(sub)
        rows[name] = row
    out = pd.DataFrame(rows).T
    if order is not None:
        out = out.reindex([o for o in order if o in rows])
    return out


QUADRANT_ORDER = ["Deflationary boom", "Inflationary boom", "Inflationary bust", "Deflationary bust"]


def returns_by_quadrant(returns: pd.DataFrame, quadrants: pd.Series,
                        assets: list[str] = ASSETS) -> pd.DataFrame:
    return returns_by_label(returns, quadrants, QUADRANT_ORDER, assets)
