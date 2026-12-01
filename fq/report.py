"""Run the study and write it as a PDF (in French), with CSV tables and the e-mail paragraph.

    python -m fq.report --download          # real data (needs internet)
    python -m fq.report                     # real data already in data/raw
    python -m fq.report --demo              # synthetic data, to check the pipeline

Outputs in out/: etude_quatre_cadrans.pdf, results.json, CSV tables, mail_paragraph.txt
"""
from __future__ import annotations

import argparse
import json
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from . import backtest as bt  # noqa: E402
from .data import build_dataset, download  # noqa: E402
from .indicators import currency_signal, energy_signal, quadrant  # noqa: E402
from .synthetic import make_dataset  # noqa: E402

BROWNE = "Browne (25 % × 4)"
TILTED = "Browne incliné (0,5)"
GAVE3 = "Gave, 3 actifs"
STRATEGIES = ["S&P 500", "60/40", BROWNE, GAVE3, TILTED]
TILTS = [0.0, 0.25, 0.5, 0.75, 1.0]
MAIN_TILT = 0.5
# Shown in the PDF footer. If the repository is public, put its address here instead.
CODE_NOTE = "code Python et tests disponibles sur demande"

ASSET_FR = {"equities": "Actions", "bonds": "Obligations", "gold": "Or", "cash": "Cash"}
QUAD_FR = {"Deflationary boom": "Boom désinflationniste", "Inflationary boom": "Boom inflationniste",
           "Inflationary bust": "Récession inflationniste",
           "Deflationary bust": "Récession déflationniste"}
QUAD_COLORS = {"Deflationary boom": "#cfe8d5", "Inflationary boom": "#fde9c4",
               "Inflationary bust": "#f6cccc", "Deflationary bust": "#d3dff2"}
ASSET_COLORS = {"equities": "#2563eb", "bonds": "#059669", "gold": "#d97706", "cash": "#9ca3af"}


@dataclass
class Result:
    start: str
    end: str
    long_window: int
    short_window: int
    energy: pd.DataFrame
    currency: pd.DataFrame
    quadrants: pd.Series          # English keys, full history
    returns: pd.DataFrame
    portfolios: pd.DataFrame      # monthly returns of STRATEGIES on the common sample
    weights: pd.DataFrame         # weights of the main tilted portfolio on the sample
    metrics: pd.DataFrame
    by_quadrant: pd.DataFrame
    by_axis: pd.DataFrame
    tilt_family: pd.DataFrame     # metrics by tilt intensity
    axes: pd.DataFrame            # metrics: none / energy only / currency only / both
    sensitivity: pd.DataFrame     # by moving-average window
    subperiods: pd.DataFrame      # real CAGR by decade, Browne vs tilted
    switches: int
    demo: bool = False


# ----------------------------------------------------------------- analysis

def _subperiods(ports: pd.DataFrame, infl: pd.Series, min_months: int = 36) -> pd.DataFrame:
    rows = {}
    years = ports.index.year
    for y0 in range(years.min() // 10 * 10, years.max() + 1, 10):
        sub = ports[(years >= y0) & (years < y0 + 10)]
        if len(sub) < min_months:
            continue
        real = lambda r: (1 + r) / (1 + infl.reindex(r.index)) - 1  # noqa: E731
        rows[f"{sub.index.year.min()}-{sub.index.year.max()}"] = {
            "browne": bt.cagr(real(sub[BROWNE])), "tilted": bt.cagr(real(sub[TILTED])),
            "months": len(sub)}
    return pd.DataFrame(rows).T


def analyse(df: pd.DataFrame, start: str = "1970-01", long_window: int = 84,
            short_window: int = 1, sensitivity_windows=((60, 1), (84, 1), (120, 1), (84, 12)),
            demo: bool = False) -> Result:
    rets = bt.asset_returns(df)
    bond_index = bt.wealth_index(rets["bonds"])
    kw = dict(long_window=long_window, short_window=short_window)
    en = energy_signal(df["sp500"], df["wti"], **kw)
    cu = currency_signal(bond_index, df["gold"], **kw)
    es, cs = en["signal"], cu["signal"]
    quads = quadrant(es, cs)
    idx = rets.index
    infl, cash = rets["inflation"], rets["cash"]

    w_main = bt.weights_tilted(es, cs, MAIN_TILT)
    weights = {
        "S&P 500": bt.weights_constant(idx, {"equities": 1.0}),
        "60/40": bt.weights_constant(idx, {"equities": 0.6, "bonds": 0.4}),
        BROWNE: bt.weights_permanent(idx),
        GAVE3: bt.weights_gavekal_three_assets(cs),
        TILTED: w_main,
    }
    ports = pd.DataFrame({k: bt.portfolio_returns(v, rets) for k, v in weights.items()})
    begin = max(pd.Period(start, "M"), ports[TILTED].first_valid_index())
    ports = ports.loc[begin:].dropna()
    sample = ports.index

    def run(w: pd.DataFrame) -> dict:
        return bt.metrics(bt.portfolio_returns(w, rets).reindex(sample), infl, cash)

    metrics = pd.DataFrame({k: bt.metrics(ports[k], infl, cash) for k in ports}).T
    byq = bt.returns_by_quadrant(rets.loc[sample], quads)

    lab_e = es.map({1.0: "S&P 500/WTI au-dessus de sa moyenne", -1.0: "S&P 500/WTI en dessous"})
    lab_c = cs.map({1.0: "Obligations/or au-dessus de sa moyenne", -1.0: "Obligations/or en dessous"})
    by_axis = pd.concat([
        bt.returns_by_label(rets.loc[sample], lab_e, sorted(lab_e.dropna().unique())),
        bt.returns_by_label(rets.loc[sample], lab_c, sorted(lab_c.dropna().unique()))])

    family = pd.DataFrame({t: run(bt.weights_tilted(es, cs, t)) for t in TILTS}).T
    axes = pd.DataFrame({
        "Aucun axe (Browne)": run(bt.weights_tilted(es, cs, 0.0)),
        "Axe énergie seul (S&P 500/WTI)": run(bt.weights_tilted(es, cs, MAIN_TILT, use_currency=False)),
        "Axe monnaie seul (obligations/or)": run(bt.weights_tilted(es, cs, MAIN_TILT, use_energy=False)),
        "Les deux axes": run(w_main)}).T

    sens = {}
    for lw, sw in sensitivity_windows:
        e2 = energy_signal(df["sp500"], df["wti"], long_window=lw, short_window=sw)["signal"]
        c2 = currency_signal(bond_index, df["gold"], long_window=lw, short_window=sw)["signal"]
        m = run(bt.weights_tilted(e2, c2, MAIN_TILT))
        g = run(bt.weights_gavekal_three_assets(c2))
        m["gave_cagr_real"], m["gave_max_drawdown"] = g["cagr_real"], g["max_drawdown"]
        sens[f"Moyenne {lw // 12} ans" + (f", ratio lissé {sw} mois" if sw > 1 else "")] = m
    # Monthly averages smooth prices and can flatter trend signals: lag one more month.
    m = run(bt.weights_tilted(es.shift(1), cs.shift(1), MAIN_TILT))
    g = run(bt.weights_gavekal_three_assets(cs.shift(1)))
    m["gave_cagr_real"], m["gave_max_drawdown"] = g["cagr_real"], g["max_drawdown"]
    sens[f"Moyenne {long_window // 12} ans, signal décalé de 2 mois"] = m
    sens = pd.DataFrame(sens).T

    q_s = quads.reindex(sample)
    switches = int((q_s != q_s.shift(1)).sum() - 1)
    return Result(str(sample.min()), str(sample.max()), long_window, short_window, en, cu, quads,
                  rets, ports, w_main.reindex(sample), metrics, byq, by_axis, family, axes, sens,
                  _subperiods(ports, infl), switches, demo)


# ----------------------------------------------------------------- text

def _pct(x: float, nd: int = 1, sign: bool = False) -> str:
    s = f"{x * 100:+.{nd}f}" if sign else f"{x * 100:.{nd}f}"
    if float(s) == 0 and not sign:
        s = s.lstrip("-")
    return s.replace(".", ",") + " %"


def _pts(x: float) -> str:
    return f"{x * 100:+.1f}".replace(".", ",") + " point" + ("s" if abs(x * 100) >= 1.95 else "")


def _num(x: float) -> str:
    return f"{x:.2f}".replace(".", ",")


def verdict(res: Result) -> dict:
    """Facts the conclusion and the e-mail are built on (nothing is assumed in advance)."""
    b, t = res.metrics.loc[BROWNE], res.metrics.loc[TILTED]
    sub = res.subperiods
    wins = int((sub["tilted"] > sub["browne"]).sum())
    robust = bool((res.sensitivity["cagr_real"] > b.cagr_real).all())
    d = t.cagr_real - b.cagr_real
    if d > 0.002 and robust and wins >= math.ceil(2 * len(sub) / 3):
        level = "favorable"
    elif d > 0:
        level = "mitige"
    else:
        level = "defavorable"
    ax = res.axes["cagr_real"]
    return {"level": level, "d_cagr": float(d), "d_dd": float(t.max_drawdown - b.max_drawdown),
            "d_sharpe": float(t.sharpe - b.sharpe), "wins": wins, "n_sub": int(len(sub)),
            "robust": robust,
            "energy_alone": float(ax["Axe énergie seul (S&P 500/WTI)"] - ax["Aucun axe (Browne)"]),
            "currency_alone": float(ax["Axe monnaie seul (obligations/or)"] - ax["Aucun axe (Browne)"]),
            "best_tilt": float(res.tilt_family["sharpe"].idxmax())}


def _axis_sentence(v: dict) -> str:
    e, c = v["energy_alone"], v["currency_alone"]
    if e > 0.002 and c > 0.002:
        return (f"Les deux axes contribuent : {_pts(e)} par an pour l'axe énergie (S&P 500/WTI) "
                f"seul, {_pts(c)} pour l'axe monnaie (obligations/or) seul.")
    if e > 0.002:
        return (f"L'essentiel vient de l'axe énergie (S&P 500/WTI) : {_pts(e)} par an à lui seul, "
                f"contre {_pts(c)} pour l'axe monnaie.")
    if c > 0.002:
        return (f"L'essentiel vient de l'axe monnaie (obligations/or) : {_pts(c)} par an à lui "
                f"seul, contre {_pts(e)} pour l'axe énergie (S&P 500/WTI).")
    return (f"Pris séparément, aucun des deux axes n'apporte de gain net : {_pts(e)} par an pour "
            f"l'axe énergie (S&P 500/WTI), {_pts(c)} pour l'axe monnaie.")


def summary_text(res: Result) -> str:
    v = verdict(res)
    b, t = res.metrics.loc[BROWNE], res.metrics.loc[TILTED]
    head = {"favorable": "Sur ces données, incliner le portefeuille de Browne vers le cadran en "
                         "cours fait mieux que les poids fixes, et le résultat tient aux tests de "
                         "robustesse.",
            "mitige": "Sur ces données, incliner le portefeuille de Browne vers le cadran en cours "
                      "fait un peu mieux que les poids fixes, mais le résultat n'est pas robuste "
                      "partout.",
            "defavorable": "Sur ces données, incliner le portefeuille de Browne vers le cadran en "
                           "cours ne fait pas mieux que les poids fixes."}[v["level"]]
    return (f"{head} De {res.start[:4]} à {res.end[:4]}, le Browne incliné à mi-chemin obtient "
            f"{_pct(t.cagr_real)} réel par an (volatilité {_pct(t.volatility)}, perte maximale "
            f"{_pct(-t.max_drawdown, 0)}), contre {_pct(b.cagr_real)} ({_pct(b.volatility)}, "
            f"{_pct(-b.max_drawdown, 0)}) pour le Browne à 25 % fixes. {_axis_sentence(v)}")


def conclusion_paragraphs(res: Result) -> list[str]:
    v = verdict(res)
    b, t = res.metrics.loc[BROWNE], res.metrics.loc[TILTED]
    w = res.weights
    lo, hi = 0.25 * (1 - MAIN_TILT), 0.25 * (1 + MAIN_TILT)
    avg = ", ".join(f"{ASSET_FR[a].lower()} {_pct(w[a].mean(), 0)}" for a in bt.ASSETS)
    out = []
    if v["level"] == "favorable":
        out.append(
            "Browne répartit 25 % sur chaque actif parce qu'il suppose qu'on ne peut pas savoir "
            "dans quel état se trouve l'économie. Les deux ratios de Charles Gave donnent une "
            "information exploitable sur cet état : le portefeuille incliné gagne "
            f"{_pts(v['d_cagr'])} de rendement réel par an, fait mieux sur {v['wins']} "
            f"sous-périodes sur {v['n_sub']}, et garde son avance avec des moyennes mobiles de "
            "cinq à dix ans, et même en attendant un mois de plus avant d'agir (section 6).")
    elif v["level"] == "mitige":
        out.append(
            "Les deux ratios de Charles Gave améliorent le portefeuille de Browne sur l'ensemble "
            f"de la période ({_pts(v['d_cagr'])} de rendement réel par an), mais pas de façon "
            f"régulière : le portefeuille incliné fait mieux sur {v['wins']} sous-périodes sur "
            f"{v['n_sub']}" + ("." if v["robust"] else
                               ", et le gain dépend de la longueur de la moyenne mobile."))
    else:
        out.append(
            "Sur cette période, les deux ratios de Charles Gave n'améliorent pas le portefeuille "
            f"de Browne : le portefeuille incliné rend {_pts(v['d_cagr'])} par an par rapport aux "
            f"poids fixes et fait mieux sur {v['wins']} sous-périodes sur {v['n_sub']}. Le signal "
            "sépare peut-être les actifs (section 3), mais avec un décalage d'un mois et un "
            "rééquilibrage mensuel, cela ne suffit pas à battre la simplicité des 25 % fixes.")
    out.append(
        f"Perte maximale : {_pct(-t.max_drawdown, 0)} pour le portefeuille incliné, "
        f"{_pct(-b.max_drawdown, 0)} pour le Browne fixe ; ratio de Sharpe : {_num(t.sharpe)} "
        f"contre {_num(b.sharpe)}. {_axis_sentence(v)}")
    if v["level"] == "defavorable":
        out.append(
            "La conclusion pratique reste donc celle de Browne : sans signal fiable, une "
            "répartition stable et diversifiée. Les cadrans gardent un intérêt de lecture (savoir "
            "quel actif porte le portefeuille à un moment donné), pas de pilotage.")
    else:
        out.append(
            "La conclusion n'est donc pas un jeu de pourcentages à figer, mais une tendance : "
            "garder les quatre actifs de Browne en permanence, et pencher vers les deux que le "
            f"cadran favorise. À l'intensité testée ({_num(MAIN_TILT)}), chaque actif oscille "
            f"entre {_pct(lo, 1)} et {_pct(hi, 1)} au lieu de rester à 25 % ; en moyenne sur la "
            f"période : {avg}. L'intensité qui donne le meilleur ratio de Sharpe ici est "
            f"{_num(v['best_tilt'])}, mais ce chiffre est ajusté sur le passé : il indique un "
            "ordre de grandeur, pas un réglage. Plus l'inclinaison est forte, plus le portefeuille "
            "dépend de la justesse du signal et moins il garde la protection de Browne.")
    return out


def mail_paragraph(res: Result) -> str:
    """French paragraph for the e-mail, filled with the actual results."""
    v = verdict(res)
    b, t = res.metrics.loc[BROWNE], res.metrics.loc[TILTED]
    txt = (
        "Pour mettre cette approche à l'épreuve, j'ai mené une courte étude en Python. J'y "
        "rapproche les quatre états de l'économie du portefeuille permanent de Harry Browne des "
        "Four Quadrants de The General Theory of Portfolio Construction, puis je teste si vos "
        "deux indicateurs (S&P 500/WTI, et obligation américaine à 10 ans à maturité constante "
        "contre l'or, chacun comparé à sa moyenne mobile sur sept ans) permettent d'incliner les "
        "25 % fixes de Browne vers les actifs du cadran en cours : l'axe énergie arbitre entre "
        f"actions et cash, l'axe monnaie entre obligations et or. De {res.start[:4]} à "
        f"{res.end[:4]}, avec un signal décalé d'un mois pour éviter tout biais d'anticipation, "
        f"le portefeuille incliné à mi-chemin obtient {_pct(t.cagr_real)} réel par an pour une "
        f"perte maximale de {_pct(-t.max_drawdown, 0)}, contre {_pct(b.cagr_real)} et "
        f"{_pct(-b.max_drawdown, 0)} à poids fixes. {_axis_sentence(v)} "
    )
    txt += {
        "favorable": "Le résultat tient avec des moyennes mobiles de cinq à dix ans et sur la "
                     "plupart des sous-périodes. J'en retiens une tendance de répartition plutôt "
                     "qu'un pourcentage fixe.",
        "mitige": "Le gain n'est toutefois pas régulier d'une décennie à l'autre : j'en retiens "
                  "une tendance de répartition plutôt qu'une règle, et je détaille ces limites "
                  "dans l'étude.",
        "defavorable": "Les poids fixes de Browne restent donc difficiles à battre avec cette "
                       "règle simple ; j'explique pourquoi dans l'étude, et ce que les cadrans "
                       "apportent malgré tout à la lecture du portefeuille.",
    }[v["level"]]
    txt += " L'étude est jointe, et le code (avec ses tests) est disponible sur demande."
    return txt


def current_reading(res: Result) -> str:
    q = res.quadrants.dropna()
    w = bt.weights_tilted(res.energy["signal"], res.currency["signal"], MAIN_TILT)
    e, c = res.energy["signal"].dropna().iloc[-1], res.currency["signal"].dropna().iloc[-1]
    nxt = {"equities": 1 + MAIN_TILT * e, "cash": 1 - MAIN_TILT * e,
           "bonds": 1 + MAIN_TILT * c, "gold": 1 - MAIN_TILT * c}
    del w
    mix = ", ".join(f"{ASSET_FR[a].lower()} {_pct(0.25 * nxt[a], 1)}" for a in bt.ASSETS)
    return (f"Dernière lecture ({q.index[-1]}) : {QUAD_FR[q.iloc[-1]].lower()}. La règle testée "
            f"donnerait pour le mois suivant : {mix}.")


def _last_values(res: Result) -> str:
    def one(sig: pd.DataFrame) -> str:
        r = sig.dropna(subset=["long_ma"]).iloc[-1]
        pos = "au-dessus" if r["ratio"] > r["long_ma"] else "en dessous"
        return f"{r['ratio']:.3g}".replace(".", ",") + f" contre {r['long_ma']:.3g}".replace(".", ",") + f" ({pos})"
    when = res.energy.dropna(subset=["long_ma"]).index[-1]
    return (f"Exemple, {when} : le ratio S&P 500/WTI vaut {one(res.energy)} pour sa moyenne "
            "mobile.")


def _axis_reading(res: Result) -> str:
    a = res.by_axis
    up, dn = "S&P 500/WTI au-dessus de sa moyenne", "S&P 500/WTI en dessous"
    cu, cd = "Obligations/or au-dessus de sa moyenne", "Obligations/or en dessous"
    return ("Lecture : après un mois où le ratio S&P 500/WTI était au-dessus de sa moyenne, les "
            f"actions ont rapporté {_pct(a.loc[up, 'equities'])} par an contre "
            f"{_pct(a.loc[up, 'cash'])} pour le cash ; après un mois en dessous, "
            f"{_pct(a.loc[dn, 'equities'])} contre {_pct(a.loc[dn, 'cash'])}. Après un mois où le "
            "ratio obligations/or était au-dessus de sa moyenne, les obligations ont rapporté "
            f"{_pct(a.loc[cu, 'bonds'])} contre {_pct(a.loc[cu, 'gold'])} pour l'or ; en dessous, "
            f"{_pct(a.loc[cd, 'bonds'])} contre {_pct(a.loc[cd, 'gold'])}. Un axe est utile si "
            "l'actif qu'il favorise fait mieux que l'autre de la paire dans chaque position.")


# ----------------------------------------------------------------- PDF layout

class Doc:
    """Minimal top-to-bottom layout on A4 pages."""
    L, W, BOTTOM = 0.08, 0.84, 0.055

    def __init__(self, pdf: PdfPages, demo: bool, footer: str):
        self.pdf, self.demo, self.footer, self.fig, self.n = pdf, demo, footer, None, 0
        self.new_page()

    def new_page(self):
        self.close()
        self.fig = plt.figure(figsize=(8.27, 11.69))
        self.n += 1
        if self.demo:
            self.fig.text(0.5, 0.5, "DONNÉES SYNTHÉTIQUES - DÉMO", fontsize=38, color="red",
                          alpha=0.16, ha="center", va="center", rotation=30)
        self.fig.text(self.L, 0.03, self.footer, fontsize=7, color="#6b7280")
        self.fig.text(self.L + self.W, 0.03, str(self.n), fontsize=7, color="#6b7280", ha="right")
        self.y = 0.95

    def close(self):
        if self.fig is not None:
            self.pdf.savefig(self.fig)
            plt.close(self.fig)
            self.fig = None

    def need(self, h: float):
        if self.y - h < self.BOTTOM:
            self.new_page()

    def text(self, txt: str, size: float = 8.8, bold: bool = False, color: str = "#111827",
             gap: float = 0.014, indent: float = 0.0, keep: float = 0.0):
        width = int(113 * 8.8 / size * (self.W - indent) / self.W)
        wrapped = textwrap.fill(txt, width)
        h = (wrapped.count("\n") + 1) * size * 1.68 / 841.9
        self.need(h + keep)
        self.fig.text(self.L + indent, self.y, wrapped, fontsize=size, va="top", linespacing=1.5,
                      weight="bold" if bold else "normal", color=color)
        self.y -= h + gap

    def h(self, txt: str):
        self.y -= 0.008
        self.text(txt, size=11.5, bold=True, gap=0.008, keep=0.08)

    def bullets(self, items: list[str]):
        for it in items:
            width = int(113 * (self.W - 0.025) / self.W)
            self.need((textwrap.fill(it, width).count("\n") + 1) * 8.8 * 1.68 / 841.9)
            self.fig.text(self.L + 0.008, self.y, "•", fontsize=8.8, va="top")
            self.text(it, indent=0.025, gap=0.005)
        self.y -= 0.005

    def table(self, df: pd.DataFrame, title: str, first: float = 0.34, note: str | None = None):
        row_h = 0.0195
        height = row_h * (len(df) + 1)
        self.need(height + 0.05)
        self.text(title, size=8.8, bold=True, gap=0.004)
        ax = self.fig.add_axes([self.L, self.y - height, self.W, height])
        ax.axis("off")
        cells = [[i] + list(r) for i, r in zip(df.index, df.values)]
        n = len(df.columns)
        tb = ax.table(cellText=cells, colLabels=[df.index.name or ""] + list(df.columns),
                      colWidths=[first] + [(1 - first) / n] * n, cellLoc="center",
                      bbox=[0, 0, 1, 1])
        tb.auto_set_font_size(False)
        tb.set_fontsize(7.6)
        for (r, c), cell in tb.get_celld().items():
            cell.set_edgecolor("#d1d5db")
            if r == 0:
                cell.set_facecolor("#f3f4f6")
            if c == 0:
                cell.set_text_props(ha="left")
                cell.PAD = 0.03
        self.y -= height + 0.008
        if note:
            self.text(note, size=7.6, color="#4b5563", gap=0.012)
        else:
            self.y -= 0.008

    def axes(self, height: float, title: str):
        self.need(height + 0.03)
        self.text(title, size=8.8, bold=True, gap=0.004)
        ax = self.fig.add_axes([self.L + 0.04, self.y - height + 0.025, self.W - 0.04, height - 0.03])
        self.y -= height + 0.012
        return ax


# ----------------------------------------------------------------- charts

def _plain_log_axis(ax):
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
    ax.yaxis.set_minor_formatter(NullFormatter())


def _shade(ax, quads: pd.Series):
    q = quads.dropna()
    if q.empty:
        return
    t = q.index.to_timestamp()
    start, cur = t[0], q.iloc[0]
    for ts, val in zip(t[1:], q.iloc[1:]):
        if val != cur:
            ax.axvspan(start, ts, color=QUAD_COLORS[cur], lw=0)
            start, cur = ts, val
    ax.axvspan(start, t[-1], color=QUAD_COLORS[cur], lw=0)


def chart_ratio(sig: pd.DataFrame, quads: pd.Series, ax):
    s = sig.dropna(subset=["long_ma"])
    t = s.index.to_timestamp()
    _shade(ax, quads.reindex(s.index))
    ax.semilogy(t, s["ratio"], color="#1f2937", lw=1.0, label="ratio")
    ax.semilogy(t, s["long_ma"], color="#b91c1c", lw=1.2, label="moyenne mobile")
    if (s["short_ma"] != s["ratio"]).any():
        ax.semilogy(t, s["short_ma"], color="#2563eb", lw=0.9, label="ratio lissé")
    handles = ax.get_legend_handles_labels()[0] + [plt.Rectangle((0, 0), 1, 1, color=c)
                                                    for c in QUAD_COLORS.values()]
    labels = ax.get_legend_handles_labels()[1] + [QUAD_FR[k] for k in QUAD_COLORS]
    ax.legend(handles, labels, fontsize=6.3, loc="best", ncol=2, framealpha=0.85)
    ax.tick_params(labelsize=7)
    _plain_log_axis(ax)


def chart_wealth(res: Result, ax):
    infl = res.returns["inflation"].reindex(res.portfolios.index)
    colors = {"S&P 500": "#9ca3af", "60/40": "#a16207", BROWNE: "#2563eb", GAVE3: "#059669",
              TILTED: "#b91c1c"}
    for k in STRATEGIES:
        real = (1 + res.portfolios[k]) / (1 + infl) - 1
        ax.semilogy(res.portfolios.index.to_timestamp(), bt.wealth_index(real),
                    lw=1.6 if k in (BROWNE, TILTED) else 1.0, color=colors[k], label=k)
    ax.legend(fontsize=7, loc="upper left", framealpha=0.85)
    ax.tick_params(labelsize=7)
    lo, hi = ax.get_ylim()
    ax.set_yticks([2.0 ** k for k in range(-6, 12) if lo <= 2.0 ** k <= hi])
    _plain_log_axis(ax)


def chart_weights(res: Result, ax):
    w = res.weights
    ax.stackplot(w.index.to_timestamp(), [w[a] * 100 for a in bt.ASSETS],
                 labels=[ASSET_FR[a] for a in bt.ASSETS],
                 colors=[ASSET_COLORS[a] for a in bt.ASSETS], lw=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% du portefeuille", fontsize=7)
    ax.legend(fontsize=7, loc="upper center", ncol=4, framealpha=0.85)
    ax.tick_params(labelsize=7)


# ----------------------------------------------------------------- tables

def _metrics_table(m: pd.DataFrame, name: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "Réel/an": m["cagr_real"].map(_pct),
        "Nominal/an": m["cagr_nominal"].map(_pct),
        "Volatilité": m["volatility"].map(_pct),
        "Perte max.": m["max_drawdown"].map(lambda x: _pct(x, 0)),
        "Sharpe": m["sharpe"].map(_num)})
    out.index.name = name
    return out


def _returns_table(t: pd.DataFrame, name: str, rename: dict | None = None) -> pd.DataFrame:
    out = t[bt.ASSETS].apply(lambda c: c.map(_pct))
    out.columns = [ASSET_FR[c] for c in bt.ASSETS]
    out["Mois"] = t["months"].astype(int)
    out.index = [rename.get(i, i) if rename else i for i in out.index]
    out.index.name = name
    return out


def _mapping_table() -> pd.DataFrame:
    rows = [("Boom désinflationniste", "au-dessus", "au-dessus", "Prospérité", "actions, obligations"),
            ("Boom inflationniste", "au-dessus", "en dessous", "Inflation", "actions, or"),
            ("Récession inflationniste", "en dessous", "en dessous", "Récession, argent rare", "or, cash"),
            ("Récession déflationniste", "en dessous", "au-dessus", "Déflation", "obligations, cash")]
    df = pd.DataFrame(rows, columns=["Cadran (Gave)", "S&P 500/WTI", "Obligations/or",
                                     "État proche (Browne)", "Actifs favorisés"]).set_index("Cadran (Gave)")
    return df


def _weights_table() -> pd.DataFrame:
    rows = {}
    for (e, c), name in (((1, 1), "Deflationary boom"), ((1, -1), "Inflationary boom"),
                         ((-1, -1), "Inflationary bust"), ((-1, 1), "Deflationary bust")):
        w = {"equities": 1 + MAIN_TILT * e, "bonds": 1 + MAIN_TILT * c,
             "gold": 1 - MAIN_TILT * c, "cash": 1 - MAIN_TILT * e}
        rows[QUAD_FR[name]] = {ASSET_FR[a]: _pct(0.25 * w[a], 1) for a in bt.ASSETS}
    df = pd.DataFrame(rows).T
    df.index.name = f"Cadran (intensité {_num(MAIN_TILT)})"
    return df


# ----------------------------------------------------------------- the study

def write_pdf(res: Result, path: Path, author: str = "Gabriel Ferré"):
    y0, y1 = res.start[:4], res.end[:4]
    share = res.quadrants.reindex(res.portfolios.index).value_counts(normalize=True)
    with PdfPages(path) as pdf:
        d = Doc(pdf, res.demo, f"{author} · Les Four Quadrants et le portefeuille permanent · "
                               f"{CODE_NOTE}")
        d.text("Faut-il figer les poids du portefeuille permanent ?", size=17, bold=True, gap=0.004)
        d.text("Une lecture du portefeuille de Harry Browne à travers les Four Quadrants de "
               "Charles Gave", size=11, color="#374151", gap=0.006)
        d.text(f"{author} · données américaines mensuelles, {y0}-{y1} · étude théorique, sans "
               "valeur de conseil en investissement", size=8, color="#6b7280", gap=0.016)

        d.h("Introduction")
        d.text("Le portefeuille permanent de Harry Browne est l'une des allocations les plus "
               "simples qui existent : un quart en actions, un quart en obligations longues, un "
               "quart en or, un quart en cash, rééquilibré de temps en temps. Browne part d'un "
               "constat d'ignorance. L'économie traverse quatre états (prospérité, inflation, "
               "déflation, récession), chacun favorable à l'un de ces quatre actifs, et personne "
               "ne sait prévoir lequel vient. Autant détenir les quatre à parts égales, en "
               "permanence.")
        d.text("Charles Gave décrit l'économie avec une carte très proche, ses Four Quadrants, "
               "mais avec une idée opposée sur un point : dans The General Theory of Portfolio "
               "Construction (Gavekal, 2024), il soutient que deux ratios de prix suffisent à "
               "savoir dans quelle case on se trouve. Si c'est vrai, la raison d'être des 25 % "
               "fixes disparaît : on devrait détenir davantage des actifs que la case en cours "
               "favorise.")
        d.text("Cette étude teste ce point sur les données américaines depuis 1970. Elle procède "
               "en quatre temps : définir les deux indicateurs et les quatre cadrans (section 1) ; "
               "vérifier que le cadran lu un mois donné renseigne sur les rendements du mois "
               "suivant (section 3) ; construire un portefeuille de Browne dont les poids penchent "
               "vers le cadran en cours et le comparer aux poids fixes (section 4) ; mesurer ce "
               "que chaque indicateur apporte et si le résultat résiste à d'autres réglages "
               "(sections 5 et 6).")
        d.text("Résultat en bref", bold=True, gap=0.004)
        d.text(summary_text(res), gap=0.014)

        d.h("1. Les deux indicateurs et les quatre cadrans")
        d.text("Les deux indicateurs viennent du livre de Charles Gave. Chacun est un rapport "
               "entre deux prix, comparé à sa propre tendance longue.")
        d.bullets([
            "Axe énergie : S&P 500 divisé par le prix du baril de pétrole WTI, soit le nombre de "
            "barils qu'achète une unité d'indice. Quand ce ratio monte, les entreprises créent de "
            "la valeur plus vite que l'énergie ne renchérit : l'économie est en expansion. Quand "
            "il baisse, l'énergie coûte trop cher pour ce que l'économie produit.",
            "Axe monnaie : valeur d'un placement en obligations du Trésor américain à 10 ans "
            "(coupons réinvestis) divisée par le prix de l'or. Quand ce ratio monte, l'obligation "
            "conserve mieux la valeur que l'or : la monnaie est saine. Quand il baisse, l'or "
            "l'emporte : le régime est inflationniste.",
            f"Moyenne mobile : chaque mois, moyenne des {res.long_window} dernières valeurs "
            f"mensuelles du ratio ({res.long_window // 12} ans), mois en cours compris. La durée de "
            "sept ans est celle du livre ; je l'applique aux deux ratios.",
            "Signal : un axe est « au-dessus » si le ratio du mois dépasse sa moyenne mobile, "
            "« en dessous » sinon. Dans toute l'étude, au-dessus et en dessous s'entendent par "
            "rapport à cette moyenne. " + _last_values(res)])
        d.need(0.66)   # keep the table and both charts on one page
        d.text("Deux signaux à deux positions donnent quatre cadrans. Le tableau les met en face "
               "des quatre états de Browne et indique les deux actifs que chaque cadran favorise.")
        d.table(_mapping_table(), "Les quatre cadrans", first=0.24,
                note="La correspondance avec les états de Browne est approximative : c'est ma "
                     "lecture, pas une équivalence posée par les auteurs. La dernière colonne est "
                     "la règle testée ici : l'axe énergie arbitre entre actions (au-dessus) et "
                     "cash (en dessous), l'axe monnaie entre obligations (au-dessus) et or (en "
                     "dessous).")
        ax = d.axes(0.185, "Axe énergie : ratio S&P 500 / WTI (noir) et sa moyenne mobile sur "
                           "sept ans (rouge)")
        chart_ratio(res.energy, res.quadrants, ax)
        ax = d.axes(0.185, "Axe monnaie : ratio obligation à 10 ans / or (noir) et sa moyenne "
                           "mobile sur sept ans (rouge)")
        chart_ratio(res.currency, res.quadrants, ax)
        d.text("Les couleurs de fond indiquent le cadran de chaque mois. Échelle logarithmique : "
               "une même hauteur représente une même variation en pourcentage.", size=7.6,
               color="#4b5563")

        d.h("2. Données, méthode et mesures")
        d.bullets([
            "Données mensuelles gratuites : S&P 500 et dividendes (Robert Shiller), pétrole WTI, "
            "taux à 10 ans, taux à 3 mois et prix à la consommation (FRED), or en dollars.",
            "Obligations : aucune série gratuite ne donne le rendement d'une obligation à 10 ans "
            "sur soixante ans. Je le reconstruis à partir des taux : achat d'une obligation au "
            "pair, réévaluation un mois plus tard au nouveau taux, coupon du mois ajouté, puis "
            "renouvellement.",
            "Pas de regard vers l'avenir : les poids détenus pendant le mois t ne dépendent que "
            "des signaux connus à la fin du mois t-1. Rééquilibrage mensuel, sans frais ni "
            "impôts. Tout est en dollars, vu d'un investisseur américain.",
            "Rendement réel : rendement après inflation. Les rendements annualisés sont "
            "géométriques : produit des (1 + rendement mensuel), élevé à la puissance 12 / nombre "
            "de mois, moins 1.",
            "Volatilité : écart-type des rendements mensuels, multiplié par racine de 12. Perte "
            "maximale : plus forte baisse entre un sommet et le creux qui suit.",
            "Ratio de Sharpe : rendement gagné au-dessus du cash par unité de risque, soit "
            "(rendement mensuel moyen - rendement du cash) × 12, divisé par la volatilité. Le "
            "cash est le bon du Trésor à 3 mois. Plus il est élevé, mieux le risque est payé."])

        d.h("3. Le cadran lu aujourd'hui renseigne-t-il sur le mois suivant ?")
        d.text("Avant de construire un portefeuille, il faut vérifier que les cadrans portent une "
               "information utilisable à l'avance. Le calcul se fait en trois étapes : pour chaque "
               "mois, noter le cadran lu à la fin du mois précédent ; regrouper les mois selon ce "
               "cadran ; dans chaque groupe, calculer le rendement annualisé de chaque actif. Si "
               "les cadrans ne servaient à rien, les quatre lignes se ressembleraient.")
        d.table(_returns_table(res.by_quadrant, "Cadran lu le mois précédent", QUAD_FR),
                "Rendement annualisé de chaque actif, le mois qui suit chaque lecture",
                note="Part du temps dans chaque cadran : " + " ; ".join(
                    f"{QUAD_FR[k].lower()} {_pct(share.get(k, 0), 0)}" for k in bt.QUADRANT_ORDER)
                + f". Changements de cadran : {res.switches} sur la période. « Mois » : nombre de "
                  "mois dans le groupe.")
        d.table(_returns_table(res.by_axis, "Signal lu le mois précédent"),
                "Même calcul, un axe à la fois", first=0.40)
        d.text(_axis_reading(res))

        d.h("4. Du cadran au portefeuille : incliner les poids de Browne")
        d.text("« Incliner » signifie partir des 25 % de Browne et faire pencher les poids vers "
               "les deux actifs que le cadran favorise, sans abandonner les deux autres. Chaque "
               "axe règle une paire : l'axe énergie déplace du poids entre actions et cash, l'axe "
               "monnaie entre obligations et or. Dans chaque paire, l'actif favorisé reçoit "
               "25 % × (1 + i) et l'autre 25 % × (1 - i). Le nombre i, entre 0 et 1, est "
               "l'intensité de l'inclinaison.")
        d.bullets([
            "i = 0 : rien ne bouge, c'est le portefeuille de Browne.",
            "i = 0,5 : l'actif favorisé monte à 37,5 %, l'autre descend à 12,5 %.",
            "i = 1 : « cadran pur ». Le portefeuille ne détient plus que les deux actifs du "
            "cadran, 50 % chacun ; il ne reste rien de la diversification de Browne."])
        d.text("J'utilise i = 0,5 comme cas principal. Ce choix est arbitraire : c'est le milieu "
               "entre Browne et le cadran pur, retenu avant de regarder les résultats et non "
               "ajusté ensuite. Le second tableau donne toutes les intensités pour montrer que la "
               "conclusion n'en dépend pas.")
        d.table(_weights_table(), "Poids du portefeuille incliné selon le cadran (i = 0,5)",
                first=0.36)
        tab = _metrics_table(res.metrics.loc[STRATEGIES], "Portefeuille")
        d.table(tab, f"Résultats {y0}-{y1}",
                note="« Gave, 3 actifs » : un tiers cash, un tiers actions, un tiers en "
                     "obligations ou en or selon l'axe monnaie. Réel/an : rendement annualisé "
                     "après inflation. Nominal/an : avant inflation.")
        fam = _metrics_table(res.tilt_family, "Intensité i")
        fam.index = [_num(i) + (" (Browne)" if i == 0 else " (cadran pur)" if i == 1 else "")
                     for i in res.tilt_family.index]
        fam.index.name = "Intensité i"
        d.table(fam, "De Browne au cadran pur : toutes les intensités")
        ax = d.axes(0.17, "Richesse réelle pour 1 investi en 1970 (échelle logarithmique)")
        chart_wealth(res, ax)
        ax = d.axes(0.11, f"Poids du portefeuille incliné au fil du temps (i = {_num(MAIN_TILT)})")
        chart_weights(res, ax)

        d.h("5. Ce qu'apporte chaque axe")
        d.text("Comme chaque axe règle sa propre paire d'actifs, on peut les tester séparément. "
               "Le tableau compare quatre versions du même portefeuille à i = 0,5. « Axe énergie "
               "seul » : seuls les poids des actions et du cash suivent le signal S&P 500/WTI ; "
               "obligations et or restent à 25 %. « Axe monnaie seul » : seuls obligations et or "
               "bougent ; actions et cash restent à 25 %. « Les deux axes » : le portefeuille "
               "incliné complet.")
        d.table(_metrics_table(res.axes, "Version du portefeuille"),
                "Décomposition : un axe à la fois", first=0.36)
        d.text(_axis_sentence(verdict(res)))

        d.h("6. Robustesse")
        d.text("Un résultat de backtest peut tenir à un réglage particulier ou à une seule "
               "période. Trois vérifications. La longueur de la moyenne mobile : cinq et dix ans "
               "au lieu de sept. Un ratio lissé : comparer à la moyenne longue la moyenne du "
               "ratio sur douze mois plutôt que sa valeur du mois, pour éviter les allers-retours. "
               "Un délai supplémentaire : normalement, les poids du mois t suivent le signal de "
               "fin t-1 ; ici ils suivent celui de fin t-2. Ce dernier test compte parce que les "
               "prix utilisés sont des moyennes mensuelles et non des cours de fin de mois, ce "
               "qui peut avantager artificiellement un signal de tendance.")
        s = pd.DataFrame({
            "Incliné : réel/an": res.sensitivity["cagr_real"].map(_pct),
            "Incliné : perte max.": res.sensitivity["max_drawdown"].map(lambda x: _pct(x, 0)),
            "Gave 3 : réel/an": res.sensitivity["gave_cagr_real"].map(_pct),
            "Gave 3 : perte max.": res.sensitivity["gave_max_drawdown"].map(lambda x: _pct(x, 0))})
        s.index.name = "Réglage du signal"
        b = res.metrics.loc[BROWNE]
        d.table(s, "Autres réglages du signal", first=0.36,
                note=f"Repère : Browne à poids fixes {_pct(b.cagr_real)} réel par an, perte "
                     f"maximale {_pct(b.max_drawdown, 0)}.")
        sp = pd.DataFrame({
            "Browne fixe": res.subperiods["browne"].map(_pct),
            "Browne incliné": res.subperiods["tilted"].map(_pct),
            "Écart": (res.subperiods["tilted"] - res.subperiods["browne"]).map(
                lambda x: _pct(x, 1, sign=True))})
        sp.index.name = "Sous-période"
        d.table(sp, "Rendement réel annualisé, décennie par décennie", first=0.30)

        d.h("7. Conclusion")
        for para in conclusion_paragraphs(res):
            d.text(para)
        d.text(current_reading(res), bold=True)

        d.h("Limites")
        d.bullets([
            "L'or était fixé à 35 dollars jusqu'en 1971 : l'axe monnaie ne dit presque rien avant.",
            "Les moyennes mensuelles (Shiller, FRED) lissent les rendements : volatilité et pertes "
            "maximales sont sous-estimées. Les dividendes récents du S&P 500, non publiés dans "
            "la source, sont remplacés par le dernier dividende connu.",
            "Ni frais, ni impôts ; données américaines uniquement, en dollars.",
            "Une seule histoire et peu de changements de régime. La fenêtre de sept ans vient du "
            "livre ; l'intensité de l'inclinaison est un choix de l'étude."])
        d.close()


def write_outputs(res: Result, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("metrics", "by_quadrant", "by_axis", "tilt_family", "axes", "sensitivity",
                 "subperiods"):
        getattr(res, name).to_csv(out / f"{name}.csv")
    write_pdf(res, out / "etude_quatre_cadrans.pdf")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    chart_wealth(res, ax)
    ax.set_title("Richesse réelle pour 1 investi (échelle logarithmique)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(out / "richesse_reelle.png", dpi=140)
    plt.close(fig)
    from .latex import write_latex   # imported here: fq.latex imports this module
    write_latex(res, out / "latex")
    para = mail_paragraph(res)
    if res.demo:
        para = "[DONNÉES SYNTHÉTIQUES - NE PAS ENVOYER] " + para
    (out / "mail_paragraph.txt").write_text(para + "\n", encoding="utf-8")
    summary = {"start": res.start, "end": res.end, "demo": res.demo, "verdict": verdict(res),
               "metrics": res.metrics.to_dict(orient="index"),
               "current_reading": current_reading(res)}
    (out / "results.json").write_text(json.dumps(summary, indent=2, default=float,
                                                 ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/raw", help="folder with the raw CSV files")
    p.add_argument("--out", default="out")
    p.add_argument("--download", action="store_true", help="fetch the data first")
    p.add_argument("--demo", action="store_true", help="use synthetic data")
    p.add_argument("--start", default="1970-01")
    p.add_argument("--long-window", type=int, default=84)
    p.add_argument("--short-window", type=int, default=1)
    a = p.parse_args(argv)

    if a.demo:
        df = make_dataset()
    else:
        if a.download:
            failed = download(a.raw)
            if failed:
                print("Save these files by hand in", a.raw, "then rerun without --download:", failed)
        df = build_dataset(a.raw)
    res = analyse(df, a.start, a.long_window, a.short_window, demo=a.demo)
    summary = write_outputs(res, Path(a.out))
    print(res.metrics.round(4).to_string())
    print(summary["current_reading"])
    print("\nParagraphe pour le mail :\n"
          + (Path(a.out) / "mail_paragraph.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
