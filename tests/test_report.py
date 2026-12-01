import re

import pandas as pd
import pytest

from fq.report import (BROWNE, STRATEGIES, TILTED, TILTS, analyse, conclusion_paragraphs, main,
                       mail_paragraph, summary_text, verdict, write_outputs)
from fq.synthetic import make_dataset


@pytest.fixture(scope="module")
def res():
    return analyse(make_dataset(seed=11), start="1970-01", demo=True)


def test_analysis_shapes(res):
    assert list(res.metrics.index) == STRATEGIES
    assert pd.Period(res.start, "M") >= pd.Period("1970-01", "M")
    assert res.portfolios.notna().all().all()
    assert res.by_quadrant["months"].sum() == len(res.portfolios)
    assert len(res.by_axis) == 4
    assert list(res.tilt_family.index) == TILTS
    assert len(res.sensitivity) == 5 and len(res.subperiods) >= 4


def test_tilt_family_and_axes_are_consistent_with_main_table(res):
    # intensity 0 is Browne, intensity 0.5 is the main tilted portfolio
    for col in ("cagr_real", "volatility", "max_drawdown"):
        assert res.tilt_family.loc[0.0, col] == pytest.approx(res.metrics.loc[BROWNE, col])
        assert res.tilt_family.loc[0.5, col] == pytest.approx(res.metrics.loc[TILTED, col])
        assert res.axes.loc["Les deux axes", col] == pytest.approx(res.metrics.loc[TILTED, col])
        assert res.axes.loc["Aucun axe (Browne)", col] == pytest.approx(res.metrics.loc[BROWNE, col])


def test_tilted_weights_stay_in_band(res):
    w = res.weights
    assert ((w >= 0.125 - 1e-12) & (w <= 0.375 + 1e-12)).all().all()
    assert w.sum(axis=1).round(12).eq(1.0).all()


def test_verdict_matches_the_numbers(res):
    v = verdict(res)
    d = res.metrics.loc[TILTED, "cagr_real"] - res.metrics.loc[BROWNE, "cagr_real"]
    assert v["d_cagr"] == pytest.approx(d)
    assert v["level"] in ("favorable", "mitige", "defavorable")
    assert (v["level"] == "defavorable") == (d <= 0)


def test_texts_are_filled(res):
    for txt in [mail_paragraph(res), summary_text(res), *conclusion_paragraphs(res)]:
        assert "nan" not in txt.lower()
        assert "perte maximale de -" not in txt
    mail = mail_paragraph(res)
    assert res.start[:4] in mail and res.end[:4] in mail
    assert len(re.findall(r"\d+,\d %", mail)) >= 2 and "Browne" in mail


def test_outputs_written(res, tmp_path):
    write_outputs(res, tmp_path)
    pdf = (tmp_path / "etude_quatre_cadrans.pdf").read_bytes()
    assert pdf.startswith(b"%PDF")
    assert len(re.findall(rb"/Type\s*/Page[^s]", pdf)) >= 4
    assert (tmp_path / "mail_paragraph.txt").read_text(encoding="utf-8").startswith("[DONNÉES SYNTHÉTIQUES")


def test_cli_demo(tmp_path, capsys):
    main(["--demo", "--out", str(tmp_path)])
    assert "Browne" in capsys.readouterr().out
    assert (tmp_path / "results.json").exists()


def test_latex_study_is_written_and_consistent(res, tmp_path):
    from fq.latex import render, tex, write_latex
    assert tex("6,0 % et -13 % (S&P 500)") == r"6,0\,\% et $-$13\,\% (S\&P 500)"
    path = write_latex(res, tmp_path)
    src = path.read_text(encoding="utf-8")
    assert src.count(r"\begin{table}") == 9 and src.count(r"\includegraphics") == 4
    assert "<<" not in src and r"\\%" not in src
    for name in ("fig_energie.pdf", "fig_monnaie.pdf", "fig_richesse.pdf", "fig_poids.pdf"):
        assert (tmp_path / name).stat().st_size > 1000
    # same headline number as the PDF study
    from fq.report import TILTED, _pct
    assert tex(_pct(res.metrics.loc[TILTED, "cagr_real"])) in render(res)
