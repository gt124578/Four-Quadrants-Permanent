"""LaTeX version of the study: writes etude.tex and its figures from the results.

Every number, table and data-dependent sentence comes from the same Result
object as the PDF built by fq.report, so both versions always agree.

    python -m fq.report            # also writes out/latex/
    cd out/latex && latexmk -pdf etude.tex
"""
from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from . import backtest as bt
from . import report as rp

FIGSIZE = (7.2, 3.1)


# ----------------------------------------------------------------- helpers

def tex(s: str) -> str:
    """Escape plain text for LaTeX (French number formats kept)."""
    s = str(s)
    s = s.replace("\\", r"\textbackslash{}").replace("&", r"\&").replace("#", r"\#")
    s = s.replace("_", r"\_").replace("$", r"\$")
    s = s.replace(" %", "\x00").replace("%", r"\%").replace("\x00", r"\,\%")
    s = re.sub(r"(?<![\w,.])-(\d)", r"$-$\1", s)          # -13 -> minus sign
    s = re.sub(r"(?<![\w,.])\+(\d)", r"$+$\1", s)
    s = s.replace("×", r"$\times$")
    return s


def table(df: pd.DataFrame, caption: str, label: str, note: str | None = None,
          first: str = "l", cols: str | None = None, size: str = r"\small") -> str:
    """A booktabs table from a DataFrame of already formatted strings."""
    n = len(df.columns)
    spec = first + (cols or "r" * n)
    head = " & ".join([tex(df.index.name or "")] + [tex(c) for c in df.columns])
    rows = [" & ".join([tex(i)] + [tex(v) for v in r]) + r" \\"
            for i, r in zip(df.index, df.values)]
    out = [r"\begin{table}[H]", r"\centering", size, rf"\caption{{{caption}}}",
           rf"\label{{{label}}}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
           head + r" \\", r"\midrule", *rows, r"\bottomrule", r"\end{tabular}"]
    if note:
        out += [r"\par\smallskip", r"\begin{minipage}{0.92\linewidth}\footnotesize",
                rf"\emph{{Note.}} {note}", r"\end{minipage}"]
    out.append(r"\end{table}")
    return "\n".join(out)


def _save(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_figures(res: rp.Result, out: Path):
    for name, sig in (("fig_energie.pdf", res.energy), ("fig_monnaie.pdf", res.currency)):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        rp.chart_ratio(sig, res.quadrants, ax)
        _save(fig, out / name)
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    rp.chart_wealth(res, ax)
    _save(fig, out / "fig_richesse.pdf")
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    rp.chart_weights(res, ax)
    _save(fig, out / "fig_poids.pdf")


# ----------------------------------------------------------------- template

TEMPLATE = r"""% Étude générée par fq/latex.py à partir des résultats du backtest.
% Compilation : latexmk -pdf etude.tex   (ou pdflatex, deux passes)
\documentclass[11pt,a4paper]{article}

\usepackage[T1]{fontenc}
\usepackage[utf8]{inputenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage[a4paper,margin=2.5cm]{geometry}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{float}
\usepackage[font=small,labelfont=bf,labelsep=period]{caption}
\usepackage{enumitem}
\usepackage{xcolor}
\usepackage[hidelinks]{hyperref}
\hypersetup{pdftitle={Faut-il figer les poids du portefeuille permanent ?},pdfauthor={<<AUTHOR>>}}

% Français : babel si l'extension est installée, sinon libellés définis à la main.
\IfFileExists{french.ldf}{%
  \usepackage[french]{babel}%
}{%
  \renewcommand{\abstractname}{Résumé}%
  \renewcommand{\figurename}{Figure}%
  \renewcommand{\tablename}{Tableau}%
  \renewcommand{\refname}{Références}%
  \renewcommand{\contentsname}{Table des matières}%
}
\AtBeginDocument{\renewcommand{\tablename}{Tableau}}

\setlist{itemsep=2pt,topsep=4pt}
\setlength{\parskip}{4pt plus 1pt}
\newcommand{\RE}{R^{E}}   % ratio de l'axe énergie
\newcommand{\RM}{R^{M}}   % ratio de l'axe monnaie
\newcommand{\sE}{s^{E}}   % signal de l'axe énergie
\newcommand{\sM}{s^{M}}   % signal de l'axe monnaie

\title{\textbf{Faut-il figer les poids du portefeuille permanent ?}\\[4pt]
\large Une lecture du portefeuille de Harry Browne\\ à travers les \emph{Four Quadrants} de Charles Gave}
\author{<<AUTHOR>>}
\date{<<DATE>>}

\begin{document}
\maketitle

\begin{abstract}
\noindent <<SUMMARY>>
\end{abstract}

\section*{Introduction}
\addcontentsline{toc}{section}{Introduction}

Le portefeuille permanent de Harry Browne est l'une des allocations les plus simples qui
existent : un quart en actions, un quart en obligations longues, un quart en or, un quart en
cash, rééquilibré de temps en temps \cite{browne}. Browne part d'un constat d'ignorance.
L'économie traverse quatre états (prospérité, inflation, déflation, récession), chacun
favorable à l'un de ces quatre actifs, et personne ne sait prévoir lequel vient. Autant détenir
les quatre à parts égales, en permanence.

Charles Gave décrit l'économie avec une carte très proche, ses \emph{Four Quadrants}, mais avec
une idée opposée sur un point : dans \emph{The General Theory of Portfolio Construction}
\cite{gave}, il soutient que deux ratios de prix suffisent à savoir dans quelle case on se
trouve. Si c'est vrai, la raison d'être des 25\,\% fixes disparaît : on devrait détenir
davantage des actifs que la case en cours favorise.

Cette étude teste ce point sur les données américaines de <<Y0>> à <<Y1>>. Elle procède en
quatre temps : définir les deux indicateurs et les quatre cadrans (section~\ref{sec:cadrans}) ;
vérifier que le cadran lu un mois donné renseigne sur les rendements du mois suivant
(section~\ref{sec:prediction}) ; construire un portefeuille de Browne dont les poids penchent
vers le cadran en cours et le comparer aux poids fixes (section~\ref{sec:portefeuille}) ;
mesurer ce que chaque indicateur apporte et si le résultat résiste à d'autres réglages
(sections~\ref{sec:axes} et~\ref{sec:robustesse}).

Il s'agit d'une étude théorique, sans valeur de conseil en investissement.

\section{Les deux indicateurs et les quatre cadrans}
\label{sec:cadrans}

Les deux indicateurs viennent du livre de Charles Gave. Chacun est un rapport entre deux prix,
comparé à sa propre tendance longue.

\paragraph{Axe énergie.} On note $S_t$ le niveau du S\&P~500 et $W_t$ le prix du baril de
pétrole WTI au mois $t$. Le ratio
\begin{equation}
  \RE_t = \frac{S_t}{W_t}
\end{equation}
est le nombre de barils qu'achète une unité d'indice. Quand il monte, les entreprises créent
de la valeur plus vite que l'énergie ne renchérit : l'économie est en expansion. Quand il
baisse, l'énergie coûte trop cher pour ce que l'économie produit.

\paragraph{Axe monnaie.} On note $B_t$ la valeur d'un placement en obligations du Trésor
américain à 10 ans, coupons réinvestis, et $G_t$ le prix de l'once d'or. Le ratio
\begin{equation}
  \RM_t = \frac{B_t}{G_t}
\end{equation}
monte quand l'obligation conserve mieux la valeur que l'or : la monnaie est saine. Quand il
baisse, l'or l'emporte : le régime est inflationniste.

\paragraph{Moyenne mobile et signal.} Chaque ratio $R_t$ est comparé à sa moyenne mobile sur
$N = <<N>>$ mois (<<NYEARS>> ans), mois en cours compris :
\begin{equation}
  M_t = \frac{1}{N} \sum_{k=0}^{N-1} R_{t-k},
  \qquad
  s_t =
  \begin{cases}
    +1 & \text{si } R_t > M_t \quad \text{(« au-dessus »)},\\
    -1 & \text{sinon} \quad \text{(« en dessous »)}.
  \end{cases}
  \label{eq:signal}
\end{equation}
La durée de sept ans est celle du livre ; je l'applique aux deux ratios. Dans toute l'étude,
« au-dessus » et « en dessous » s'entendent par rapport à cette moyenne. <<LASTVALUES>>

\paragraph{Les quatre cadrans.} Deux signaux à deux positions donnent quatre cadrans. Le
tableau~\ref{tab:cadrans} les met en face des quatre états de Browne et indique les deux
actifs que chaque cadran favorise. Les figures~\ref{fig:energie} et~\ref{fig:monnaie} montrent
les deux ratios, leur moyenne mobile et le cadran de chaque mois.

<<TAB_MAPPING>>

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{fig_energie.pdf}
\caption{Axe énergie : ratio S\&P~500\,/\,WTI (noir) et sa moyenne mobile sur sept ans (rouge).
Les couleurs de fond indiquent le cadran de chaque mois. Échelle logarithmique.}
\label{fig:energie}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{fig_monnaie.pdf}
\caption{Axe monnaie : ratio obligation à 10 ans\,/\,or (noir) et sa moyenne mobile sur sept
ans (rouge). Échelle logarithmique.}
\label{fig:monnaie}
\end{figure}

\section{Données, méthode et mesures}
\label{sec:methode}

\paragraph{Données.} Les séries sont mensuelles et gratuites : S\&P~500 et dividendes
\cite{shiller} ; pétrole WTI, taux du Trésor à 10 ans, taux des bons du Trésor à 3 mois et prix
à la consommation \cite{fred} ; prix de l'or en dollars. Tout est exprimé en dollars, du point
de vue d'un investisseur américain.

\paragraph{Rendements des actifs.} On note $D_t$ le dividende annualisé du S\&P~500, $y_t$ le
taux à 10 ans, $c_t$ le taux à 3 mois et $P_t$ l'indice des prix. Les rendements mensuels sont
\begin{align}
  r^{A}_t &= \frac{S_t + D_t/12}{S_{t-1}} - 1 && \text{(actions)},\\
  r^{G}_t &= \frac{G_t}{G_{t-1}} - 1 && \text{(or)},\\
  r^{C}_t &= \frac{c_{t-1}}{12} && \text{(cash)}.
\end{align}
Aucune série gratuite ne donne le rendement d'une obligation à 10 ans sur soixante ans. Je le
reconstruis à partir des taux : on achète fin $t-1$ une obligation à 10 ans au pair, de coupon
$y_{t-1}$ ; un mois plus tard, il lui reste $T = 10 - \tfrac{1}{12}$ années et elle est
réévaluée au taux $y_t$, puis remplacée par une nouvelle obligation au pair. Avec des coupons
semestriels, le prix pour un nominal de 1 est
\begin{equation}
  \Pi(c, y, T) = \frac{c}{2}\,\frac{1 - (1 + y/2)^{-2T}}{y/2} + (1 + y/2)^{-2T},
\end{equation}
et le rendement mensuel de l'obligation vaut
\begin{equation}
  r^{O}_t = \Pi\!\left(y_{t-1},\, y_t,\, 10 - \tfrac{1}{12}\right) - 1 + \frac{y_{t-1}}{12}.
\end{equation}
La valeur $B_t$ de l'axe monnaie est le cumul de ces rendements.

\paragraph{Pas de regard vers l'avenir.} Les poids détenus pendant le mois $t$ ne dépendent
que des signaux connus à la fin du mois $t-1$. Les portefeuilles sont rééquilibrés chaque
mois, sans frais ni impôts.

\paragraph{Mesures.} Pour une suite de rendements mensuels $r_1, \dots, r_n$ :
\begin{itemize}
  \item le \textbf{rendement annualisé} est géométrique,
        $\bigl[\prod_{t=1}^{n} (1 + r_t)\bigr]^{12/n} - 1$ ;
  \item le \textbf{rendement réel} est le rendement après inflation,
        $(1 + r_t)/(1 + \pi_t) - 1$ avec $\pi_t = P_t/P_{t-1} - 1$ ;
  \item la \textbf{volatilité} est l'écart-type des rendements mensuels multiplié par
        $\sqrt{12}$ ;
  \item la \textbf{perte maximale} est la plus forte baisse entre un sommet et le creux qui
        suit ;
  \item le \textbf{ratio de Sharpe} mesure le rendement gagné au-dessus du cash par unité de
        risque :
        \begin{equation}
          \text{Sharpe} = \frac{12 \times \overline{(r_t - r^{C}_t)}}{\sqrt{12}\;\sigma(r_t)} .
        \end{equation}
        Plus il est élevé, mieux le risque est payé.
\end{itemize}

\section{Le cadran lu aujourd'hui renseigne-t-il sur le mois suivant ?}
\label{sec:prediction}

Avant de construire un portefeuille, il faut vérifier que les cadrans portent une information
utilisable à l'avance. Le calcul se fait en trois étapes :
\begin{enumerate}
  \item pour chaque mois $t$, noter le cadran lu à la fin du mois $t-1$ ;
  \item regrouper les mois selon ce cadran ;
  \item dans chaque groupe, calculer le rendement annualisé de chaque actif.
\end{enumerate}
Si les cadrans ne servaient à rien, les quatre lignes du tableau~\ref{tab:quadrants} se
ressembleraient. Le tableau~\ref{tab:axes_pred} refait le même calcul un axe à la fois.

<<TAB_BYQ>>

<<TAB_BYAXIS>>

<<AXIS_READING>>

\section{Du cadran au portefeuille : incliner les poids de Browne}
\label{sec:portefeuille}

« Incliner » signifie partir des 25\,\% de Browne et faire pencher les poids vers les deux
actifs que le cadran favorise, sans abandonner les deux autres. Chaque axe règle une paire :
l'axe énergie déplace du poids entre actions et cash, l'axe monnaie entre obligations et or.
Avec une intensité $i \in [0, 1]$, les poids du mois $t$ sont
\begin{equation}
\begin{aligned}
  w^{A}_t &= \tfrac14\bigl(1 + i\,\sE_{t-1}\bigr), &\qquad
  w^{C}_t &= \tfrac14\bigl(1 - i\,\sE_{t-1}\bigr),\\
  w^{O}_t &= \tfrac14\bigl(1 + i\,\sM_{t-1}\bigr), &\qquad
  w^{G}_t &= \tfrac14\bigl(1 - i\,\sM_{t-1}\bigr),
\end{aligned}
\label{eq:poids}
\end{equation}
où $A$, $C$, $O$ et $G$ désignent les actions, le cash, les obligations et l'or. La somme
vaut toujours 1, et chaque paire garde la moitié du portefeuille.
\begin{itemize}
  \item $i = 0$ : rien ne bouge, c'est le portefeuille de Browne ;
  \item $i = 0{,}5$ : l'actif favorisé monte à 37,5\,\%, l'autre descend à 12,5\,\%
        (tableau~\ref{tab:poids}) ;
  \item $i = 1$ : « cadran pur ». Le portefeuille ne détient plus que les deux actifs du
        cadran, 50\,\% chacun ; il ne reste rien de la diversification de Browne.
\end{itemize}
J'utilise $i = 0{,}5$ comme cas principal. Ce choix est arbitraire : c'est le milieu entre
Browne et le cadran pur, retenu avant de regarder les résultats et non ajusté ensuite. Le
tableau~\ref{tab:intensites} donne toutes les intensités pour montrer que la conclusion n'en
dépend pas.

<<TAB_WEIGHTS>>

<<TAB_RESULTS>>

<<TAB_FAMILY>>

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{fig_richesse.pdf}
\caption{Richesse réelle pour 1 investi en <<Y0>> (échelle logarithmique, rééquilibrage
mensuel).}
\label{fig:richesse}
\end{figure}

\begin{figure}[H]
\centering
\includegraphics[width=\linewidth]{fig_poids.pdf}
\caption{Poids du portefeuille incliné au fil du temps ($i = 0{,}5$).}
\label{fig:poids}
\end{figure}

\section{Ce qu'apporte chaque axe}
\label{sec:axes}

Comme chaque axe règle sa propre paire d'actifs dans l'équation~\eqref{eq:poids}, on peut les
tester séparément. Le tableau~\ref{tab:decomposition} compare quatre versions du même
portefeuille à $i = 0{,}5$ :
\begin{itemize}
  \item \textbf{aucun axe} : le portefeuille de Browne ;
  \item \textbf{axe énergie seul} : seuls les poids des actions et du cash suivent le signal
        S\&P~500\,/\,WTI ; obligations et or restent à 25\,\% ;
  \item \textbf{axe monnaie seul} : seuls obligations et or bougent ; actions et cash restent à
        25\,\% ;
  \item \textbf{les deux axes} : le portefeuille incliné complet.
\end{itemize}

<<TAB_AXES>>

<<AXIS_SENTENCE>>

\section{Robustesse}
\label{sec:robustesse}

Un résultat de backtest peut tenir à un réglage particulier ou à une seule période. Trois
vérifications portent sur le signal (tableau~\ref{tab:reglages}) :
\begin{itemize}
  \item \textbf{la longueur de la moyenne mobile} : cinq et dix ans au lieu de sept ;
  \item \textbf{un ratio lissé} : comparer à la moyenne longue la moyenne du ratio sur douze
        mois plutôt que sa valeur du mois, pour éviter les allers-retours ;
  \item \textbf{un délai supplémentaire} : normalement, les poids du mois $t$ suivent le signal
        de fin $t-1$ ; ici ils suivent celui de fin $t-2$. Ce test compte parce que les prix
        utilisés sont des moyennes mensuelles et non des cours de fin de mois, ce qui peut
        avantager artificiellement un signal de tendance.
\end{itemize}
Une quatrième vérification découpe la période en décennies (tableau~\ref{tab:decennies}).

<<TAB_SENS>>

<<TAB_SUB>>

\section{Conclusion}
\label{sec:conclusion}

<<CONCLUSION>>

\paragraph{Dernière lecture.} <<READING>>

\section*{Limites}
\addcontentsline{toc}{section}{Limites}
\begin{itemize}
  \item L'or était fixé à 35 dollars jusqu'en 1971 : l'axe monnaie ne dit presque rien avant.
  \item Les prix sont des moyennes mensuelles, ce qui lisse les rendements : volatilité et
        pertes maximales sont sous-estimées.
  \item Les dividendes récents du S\&P~500, non publiés dans la source, sont remplacés par le
        dernier dividende connu.
  \item Ni frais, ni impôts ; données américaines uniquement, en dollars.
  \item Une seule histoire et peu de changements de régime. La fenêtre de sept ans vient du
        livre ; l'intensité de l'inclinaison est un choix de l'étude.
  \item La correspondance entre les cadrans de Gave et les états de Browne est une lecture
        personnelle, pas une équivalence posée par les auteurs.
\end{itemize}

\paragraph{Code.} Les calculs sont faits en Python, avec une suite de tests (calcul
obligataire, absence de regard vers l'avenir, lecture des données) ; <<CODE_NOTE>>.

\begin{thebibliography}{9}
\bibitem{gave} Charles Gave, \emph{The General Theory of Portfolio Construction}, Gavekal
  Books, 2024.
\bibitem{browne} Harry Browne, \emph{Fail-Safe Investing: Lifelong Financial Security in 30
  Minutes}, St.~Martin's Press, 1999.
\bibitem{shiller} Robert J.~Shiller, données en ligne de \emph{Irrational Exuberance}
  (S\&P~500, dividendes), consultées via le dépôt \texttt{datasets/s-and-p-500}.
\bibitem{fred} Federal Reserve Bank of St.~Louis, \emph{FRED}, séries \texttt{WTISPLC},
  \texttt{GS10}, \texttt{TB3MS} et \texttt{CPIAUCSL}, \url{https://fred.stlouisfed.org}.
\end{thebibliography}

\end{document}
"""

MONTHS_FR = ["janvier", "février", "mars", "avril", "mai", "juin", "juillet", "août",
             "septembre", "octobre", "novembre", "décembre"]


def render(res: rp.Result, author: str = "Gabriel Ferré", date: str | None = None) -> str:
    y0, y1 = res.start[:4], res.end[:4]
    if date is None:
        end = pd.Period(res.end, "M")
        date = f"Données jusqu'à {MONTHS_FR[end.month - 1]} {end.year}"
    share = res.quadrants.reindex(res.portfolios.index).value_counts(normalize=True)
    share_txt = " ; ".join(f"{rp.QUAD_FR[k].lower()} {rp._pct(share.get(k, 0), 0)}"
                           for k in bt.QUADRANT_ORDER)
    b = res.metrics.loc[rp.BROWNE]

    fam = rp._metrics_table(res.tilt_family, "Intensité $i$")
    fam.index = [rp._num(i) + (" (Browne)" if i == 0 else " (cadran pur)" if i == 1 else "")
                 for i in res.tilt_family.index]
    sens = pd.DataFrame({
        "Incl., réel/an": res.sensitivity["cagr_real"].map(rp._pct),
        "Incl., perte max.": res.sensitivity["max_drawdown"].map(lambda x: rp._pct(x, 0)),
        "Gave 3, réel/an": res.sensitivity["gave_cagr_real"].map(rp._pct),
        "Gave 3, perte max.": res.sensitivity["gave_max_drawdown"].map(lambda x: rp._pct(x, 0))})
    sens.index.name = "Réglage du signal"
    sub = pd.DataFrame({
        "Browne fixe": res.subperiods["browne"].map(rp._pct),
        "Browne incliné": res.subperiods["tilted"].map(rp._pct),
        "Écart": (res.subperiods["tilted"] - res.subperiods["browne"]).map(
            lambda x: rp._pct(x, 1, sign=True))})
    sub.index.name = "Sous-période"
    weights = rp._weights_table()
    weights.index.name = "Cadran"

    def named(df: pd.DataFrame, name: str) -> pd.DataFrame:
        df = df.copy()
        df.index.name = name
        return df

    fam_tab = table(fam, "De Browne au cadran pur : toutes les intensités.", "tab:intensites")
    fam_tab = fam_tab.replace(tex("Intensité $i$"), "Intensité $i$")

    values = {
        "AUTHOR": tex(author), "DATE": tex(date), "Y0": y0, "Y1": y1,
        "N": str(res.long_window), "NYEARS": str(res.long_window // 12),
        "SUMMARY": tex(rp.summary_text(res)),
        "LASTVALUES": tex(rp._last_values(res)),
        "TAB_MAPPING": table(
            rp._mapping_table(), "Les quatre cadrans de Gave et les états de Browne.",
            "tab:cadrans", cols="llll", size=r"\footnotesize",
            note="La correspondance avec les états de Browne est approximative. La dernière "
                 "colonne est la règle testée ici : l'axe énergie arbitre entre actions "
                 "(au-dessus) et cash (en dessous), l'axe monnaie entre obligations (au-dessus) "
                 "et or (en dessous)."),
        "TAB_BYQ": table(
            rp._returns_table(res.by_quadrant, "Cadran lu le mois précédent", rp.QUAD_FR),
            "Rendement annualisé de chaque actif, le mois qui suit chaque lecture.",
            "tab:quadrants",
            note=tex(f"Part du temps dans chaque cadran : {share_txt}. Changements de cadran : "
                     f"{res.switches} sur la période. « Mois » : nombre de mois dans le groupe.")),
        "TAB_BYAXIS": table(
            rp._returns_table(res.by_axis, "Signal lu le mois précédent"),
            "Même calcul, un axe à la fois.", "tab:axes_pred"),
        "AXIS_READING": tex(rp._axis_reading(res)),
        "TAB_WEIGHTS": table(weights, r"Poids du portefeuille incliné selon le cadran "
                                      r"($i = 0{,}5$).", "tab:poids"),
        "TAB_RESULTS": table(
            rp._metrics_table(res.metrics.loc[rp.STRATEGIES], "Portefeuille"),
            f"Résultats {y0}--{y1}.", "tab:resultats",
            note="« Gave, 3 actifs » : un tiers cash, un tiers actions, un tiers en obligations "
                 "ou en or selon l'axe monnaie. Réel/an : rendement annualisé après inflation. "
                 "Nominal/an : avant inflation."),
        "TAB_FAMILY": fam_tab,
        "TAB_AXES": table(rp._metrics_table(res.axes, "Version du portefeuille"),
                          r"Décomposition : un axe à la fois ($i = 0{,}5$).",
                          "tab:decomposition"),
        "AXIS_SENTENCE": tex(rp._axis_sentence(rp.verdict(res))),
        "TAB_SENS": table(
            sens, "Autres réglages du signal.", "tab:reglages",
            size=r"\footnotesize\setlength{\tabcolsep}{3pt}",
            note="« Incl. » : Browne incliné ($i = 0{,}5$). " + tex(f"Repère : Browne à poids fixes {rp._pct(b.cagr_real)} réel par an, perte "
                     f"maximale {rp._pct(b.max_drawdown, 0)}.")),
        "TAB_SUB": table(sub, "Rendement réel annualisé, décennie par décennie.",
                         "tab:decennies"),
        "CONCLUSION": "\n\n".join(tex(p) for p in rp.conclusion_paragraphs(res))
                      .replace("(section 6)", r"(section~\ref{sec:robustesse})")
                      .replace("(section 3)", r"(section~\ref{sec:prediction})"),
        "READING": tex(rp.current_reading(res)).replace("Dernière lecture ", "", 1).lstrip(),
        "CODE_NOTE": tex(rp.CODE_NOTE),
    }
    out = TEMPLATE
    for key, val in values.items():
        out = out.replace(f"<<{key}>>", val)
    # French punctuation: no line break before : ; ? ! or inside « » (works with or without babel)
    lines = []
    for line in out.split("\n"):
        if not line.lstrip().startswith("%"):
            line = re.sub(r"(?<=[\w)}»%$.]) ([:;?!])(?=\s|$|\})", r"~\1", line)
            line = line.replace("« ", "«~").replace(" »", "~»")
        lines.append(line)
    out = "\n".join(lines)
    left = re.findall(r"<<[A-Z_0-9]+>>", out)
    if left:
        raise ValueError(f"unfilled placeholders: {left}")
    return out


def write_latex(res: rp.Result, out: Path, author: str = "Gabriel Ferré") -> Path:
    """Write etude.tex and its four figures into `out`; return the .tex path."""
    out.mkdir(parents=True, exist_ok=True)
    write_figures(res, out)
    path = out / "etude.tex"
    path.write_text(render(res, author), encoding="utf-8")
    return path
