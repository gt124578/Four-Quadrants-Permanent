"""Synthetic monthly data with the same columns as fq.data.build_dataset.

Only for tests and the --demo run: a hidden regime switches between four macro
states that move oil, gold, yields and equities differently. Results on this
data say nothing about markets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# monthly drifts per regime: equities, oil, gold, yield change (pp), cpi
REGIMES = {
    "deflationary_boom": (0.010, -0.004, -0.003, -0.02, 0.0015),
    "inflationary_boom": (0.006, 0.012, 0.010, 0.03, 0.0040),
    "inflationary_bust": (-0.008, 0.015, 0.012, 0.04, 0.0060),
    "deflationary_bust": (-0.010, -0.010, 0.002, -0.05, 0.0005),
}


def make_dataset(start: str = "1955-01", end: str = "2026-10", seed: int = 7,
                 stay: float = 0.97) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.period_range(start, end, freq="M")
    names = list(REGIMES)
    state = 0
    sp, oil, gold, y, cpi = 50.0, 3.0, 35.0, 4.0, 30.0
    rows = []
    for _ in idx:
        if rng.random() > stay:
            state = int(rng.integers(len(names)))
        mu_e, mu_o, mu_g, dy, pi = REGIMES[names[state]]
        sp *= np.exp(mu_e + 0.04 * rng.standard_normal())
        oil *= np.exp(mu_o + 0.07 * rng.standard_normal())
        gold *= np.exp(mu_g + 0.045 * rng.standard_normal())
        y = float(np.clip(y + dy + 0.15 * rng.standard_normal(), 0.2, 15.0))
        cpi *= 1.0 + max(pi + 0.002 * rng.standard_normal(), -0.005)
        rows.append((sp, sp * 0.03, oil, gold, y, max(y - 1.2, 0.05), cpi, names[state]))
    cols = ["sp500", "dividend", "wti", "gold", "gs10", "tbill", "cpi", "true_regime"]
    return pd.DataFrame(rows, index=idx, columns=cols)
