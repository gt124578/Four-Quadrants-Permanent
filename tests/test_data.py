import io

import numpy as np
import pandas as pd
import pytest

from fq.data import COLUMNS, build_dataset, read_monthly_csv
from fq.synthetic import make_dataset


def test_reads_fred_format_with_missing_dot():
    csv = "observation_date,WTISPLC\n1946-01-01,1.17\n1946-02-01,.\n1946-03-01,1.17\n"
    out = read_monthly_csv(io.StringIO(csv), {"wti": ["WTISPLC"]})
    assert str(out.index[0]) == "1946-01"
    assert np.isnan(out["wti"].iloc[1])


def test_reads_old_fred_header_and_datahub_gold():
    fred = "DATE,GS10\n1953-04-01,2.83\n"
    gold = "Date,Price\n1833-01,18.93\n1833-02,18.93\n"
    assert read_monthly_csv(io.StringIO(fred), {"gs10": ["GS10"]})["gs10"].iloc[0] == 2.83
    g = read_monthly_csv(io.StringIO(gold), {"gold": ["Price"]})
    assert list(map(str, g.index)) == ["1833-01", "1833-02"]


def test_column_lookup_is_case_insensitive_and_keeps_last_in_month():
    csv = "date,sp500,DIVIDEND\n1871-01-01,4.44,0.26\n1871-01-15,4.50,0.26\n"
    out = read_monthly_csv(io.StringIO(csv), COLUMNS["shiller.csv"])
    assert len(out) == 1 and out["sp500"].iloc[0] == 4.50


def test_missing_column_raises():
    with pytest.raises(KeyError):
        read_monthly_csv(io.StringIO("Date,Foo\n2000-01-01,1\n"), {"gold": ["Price"]})


def test_build_dataset_round_trip(tmp_path):
    syn = make_dataset(start="1990-01", end="1999-12")
    stamp = syn.index.to_timestamp()
    files = {"shiller.csv": {"Date": stamp, "SP500": syn.sp500, "Dividend": syn.dividend},
             "gold.csv": {"Date": stamp.strftime("%Y-%m"), "Price": syn.gold},
             "wti.csv": {"observation_date": stamp, "WTISPLC": syn.wti},
             "gs10.csv": {"observation_date": stamp, "GS10": syn.gs10},
             "tbill.csv": {"observation_date": stamp, "TB3MS": syn.tbill},
             "cpi.csv": {"observation_date": stamp[12:], "CPIAUCSL": syn.cpi.iloc[12:]}}
    for name, cols in files.items():
        pd.DataFrame({k: (v.to_numpy() if hasattr(v, "to_numpy") else v) for k, v in cols.items()}) \
            .to_csv(tmp_path / name, index=False)
    df = build_dataset(tmp_path)
    assert str(df.index[0]) == "1991-01"          # inner join on the shortest series
    assert len(df) == 108
    assert df["gold"].to_numpy() == pytest.approx(syn["gold"].iloc[12:].to_numpy())


def test_unpublished_dividends_are_carried_forward(tmp_path):
    syn = make_dataset(start="1990-01", end="1994-12")
    stamp = syn.index.to_timestamp()
    div = syn.dividend.to_numpy().copy()
    div[-6:] = 0.0
    files = {"shiller.csv": {"Date": stamp, "SP500": syn.sp500.to_numpy(), "Dividend": div},
             "gold.csv": {"Date": stamp, "Price": syn.gold.to_numpy()},
             "wti.csv": {"observation_date": stamp, "WTISPLC": syn.wti.to_numpy()},
             "gs10.csv": {"observation_date": stamp, "GS10": syn.gs10.to_numpy()},
             "tbill.csv": {"observation_date": stamp, "TB3MS": syn.tbill.to_numpy()},
             "cpi.csv": {"observation_date": stamp, "CPIAUCSL": syn.cpi.to_numpy()}}
    for name, cols in files.items():
        pd.DataFrame(cols).to_csv(tmp_path / name, index=False)
    df = build_dataset(tmp_path)
    assert len(df) == 60
    assert np.allclose(df["dividend"].iloc[-6:], div[-7])
