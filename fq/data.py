"""Download and assemble the monthly dataset (free public sources).

| column   | meaning                                   | source                                   |
|----------|-------------------------------------------|------------------------------------------|
| sp500    | S&P 500 composite, monthly average        | Shiller data (datahub `s-and-p-500`)     |
| dividend | S&P 500 dividends, annualised             | Shiller data                             |
| wti      | WTI spot oil price, monthly               | FRED WTISPLC                             |
| gold     | gold price in USD, monthly                | datahub `gold-prices` (monthly.csv)      |
| gs10     | 10-year Treasury constant-maturity yield, %| FRED GS10                               |
| tbill    | 3-month T-bill rate, %                    | FRED TB3MS                               |
| cpi      | US CPI, all urban consumers               | FRED CPIAUCSL                            |

If a download fails, save the CSV by hand under the same file name in the raw
folder: any CSV whose first column is a date works.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
DATAHUB = "https://raw.githubusercontent.com/datasets/{}/main/data/{}"

SOURCES = {
    "shiller.csv": DATAHUB.format("s-and-p-500", "data.csv"),
    "gold.csv": DATAHUB.format("gold-prices", "monthly.csv"),
    "wti.csv": FRED.format("WTISPLC"),
    "gs10.csv": FRED.format("GS10"),
    "tbill.csv": FRED.format("TB3MS"),
    "cpi.csv": FRED.format("CPIAUCSL"),
}

# file -> {output column: candidate source column names (case-insensitive)}
COLUMNS = {
    "shiller.csv": {"sp500": ["SP500", "S&P500", "Price", "P"], "dividend": ["Dividend", "D"]},
    "gold.csv": {"gold": ["Price", "Gold", "Value"]},
    "wti.csv": {"wti": ["WTISPLC", "Price", "Value"]},
    "gs10.csv": {"gs10": ["GS10", "Value"]},
    "tbill.csv": {"tbill": ["TB3MS", "Value"]},
    "cpi.csv": {"cpi": ["CPIAUCSL", "Value"]},
}


def download(raw_dir: str | Path) -> list[str]:
    """Fetch every source into raw_dir. Returns the list of files that failed."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    failed = []
    for name, url in SOURCES.items():
        try:
            pd.read_csv(url).to_csv(raw_dir / name, index=False)
            print(f"ok      {name:12s} <- {url}")
        except Exception as exc:  # network, 404, format change...
            failed.append(name)
            print(f"FAILED  {name:12s} <- {url}  ({exc})")
    return failed


def read_monthly_csv(path_or_buffer, columns: dict[str, list[str]]) -> pd.DataFrame:
    """Read a CSV whose first column is a date; return the requested columns,
    numeric, on a monthly PeriodIndex (last value kept if several per month)."""
    raw = pd.read_csv(path_or_buffer)
    dates = pd.to_datetime(raw.iloc[:, 0].astype(str), errors="coerce")
    lower = {c.lower().strip(): c for c in raw.columns}
    out = pd.DataFrame(index=dates.dt.to_period("M"))
    for target, candidates in columns.items():
        src = next((lower[c.lower()] for c in candidates if c.lower() in lower), None)
        if src is None:
            raise KeyError(f"none of {candidates} in columns {list(raw.columns)}")
        out[target] = pd.to_numeric(raw[src], errors="coerce").to_numpy()
    out = out[out.index.notna()]
    return out.groupby(level=0).last().sort_index()


def build_dataset(raw_dir: str | Path) -> pd.DataFrame:
    """Merge the raw files into one monthly DataFrame (inner join on months
    where every series exists)."""
    raw_dir = Path(raw_dir)
    parts = [read_monthly_csv(raw_dir / name, cols) for name, cols in COLUMNS.items()]
    # The datahub copy of Shiller's file reports 0 for dividends not yet published:
    # carry the last published dividend forward instead of dropping it to zero.
    shiller = parts[0]
    shiller["dividend"] = shiller["dividend"].where(shiller["dividend"] > 0).ffill()
    df = pd.concat(parts, axis=1, join="inner").dropna()
    if df.empty:
        raise ValueError("no month where all series overlap")
    return df
