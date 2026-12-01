# Faut-il figer les poids du portefeuille permanent ?

Une lecture du portefeuille permanent de Harry Browne à travers les *Four Quadrants* de
Charles Gave (*The General Theory of Portfolio Construction*, Gavekal, 2024).

L'étude complète (PDF) est disponible sur demande ; ce dépôt contient le code qui la produit.

> *English summary.* Harry Browne holds 25% each of equities, bonds, gold and cash because the
> state of the economy cannot be known. Charles Gave argues that two price ratios reveal it.
> This project tests whether those two ratios carry enough information to tilt Browne's fixed
> weights. On US monthly data (1970-2026), with signals lagged one month, the tilted portfolio
> earned 6.0% real per year against 4.1% for the fixed weights.

## La question

Browne répartit 25 % sur chaque actif parce qu'il suppose qu'on ne peut pas savoir dans quel
état se trouve l'économie (prospérité, inflation, déflation, récession). Gave part de la même
carte à quatre cases, mais soutient que deux ratios suffisent à savoir où l'on se trouve :

| Axe | Ratio | Signal |
|---|---|---|
| Énergie | S&P 500 / pétrole WTI | au-dessus ou en dessous de sa moyenne mobile sur 7 ans |
| Monnaie | obligation du Trésor américain à 10 ans (rendement total) / or | idem |

Si c'est vrai, l'hypothèse qui justifie les 25 % fixes tombe. L'étude teste ce point.

## La règle testée

Chaque axe arbitre une paire d'actifs : l'axe énergie choisit entre **actions et cash**, l'axe
monnaie entre **obligations et or**. Dans chaque paire, l'actif favorisé reçoit `25 % × (1 + i)`
et l'autre `25 % × (1 - i)`, où `i` est l'intensité de l'inclinaison.

- `i = 0` : le portefeuille de Browne, à poids fixes ;
- `i = 0,5` : chaque actif oscille entre 12,5 % et 37,5 % ;
- `i = 1` : seulement les deux actifs du cadran en cours.

Le signal est décalé d'un mois : les poids du mois *t* n'utilisent que les prix connus fin *t-1*.

## Résultats (janvier 1970 - septembre 2026)

| Portefeuille | Rendement réel/an | Volatilité | Perte maximale | Sharpe |
|---|---|---|---|---|
| S&P 500 | 6,9 % | 12,6 % | -49 % | 0,55 |
| 60/40 | 5,3 % | 8,2 % | -27 % | 0,61 |
| Browne (25 % × 4) | 4,1 % | 5,7 % | -13 % | 0,63 |
| Gave, 3 actifs | 5,6 % | 7,0 % | -18 % | 0,74 |
| **Browne incliné (i = 0,5)** | **6,0 %** | **6,9 %** | **-16 %** | **0,80** |

![Richesse réelle pour 1 investi](docs/richesse_reelle.png)

- **Les deux axes contribuent.** L'axe énergie seul apporte +0,7 point par an et réduit la perte
  maximale à 9 % ; l'axe monnaie seul apporte +1,2 point, avec une perte maximale de 20 %.
- **Le résultat est stable.** Le portefeuille incliné bat le Browne fixe sur chacune des six
  décennies, avec des moyennes mobiles de 5, 7 ou 10 ans, et avec un signal retardé d'un mois
  supplémentaire (5,8 %).
- **Conclusion.** Plutôt qu'un jeu de pourcentages à figer, une tendance : garder les quatre
  actifs en permanence et pencher vers les deux que le cadran favorise.

## Limites

- Données américaines uniquement, en dollars ; ni frais, ni impôts, ni coût des changements de
  poids.
- Les prix sont des moyennes mensuelles : la volatilité et les pertes maximales sont
  sous-estimées.
- L'or était fixé à 35 dollars jusqu'en 1971 : l'axe monnaie ne dit presque rien avant.
- Les dividendes du S&P 500 ne sont pas publiés dans la source depuis mi-2023 : le dernier
  dividende connu est reconduit.
- Une seule histoire et peu de changements de régime. La fenêtre de sept ans vient du livre et
  n'a pas été ajustée, mais l'intensité de l'inclinaison est un choix de l'étude.
- La correspondance entre les cadrans de Gave et les états de Browne est une lecture
  personnelle, pas une équivalence posée par les auteurs.

Étude théorique, sans valeur de conseil en investissement.

## Reproduire

```bash
pip install -r requirements.txt
python -m fq.report                 # recalcule tout à partir de data/raw -> out/
python -m fq.report --download      # retélécharge d'abord les données
python -m fq.report --demo          # données synthétiques, pour vérifier la chaîne
python -m pytest -q                 # 48 tests
```

Options : `--start 1970-01`, `--long-window 84` (mois), `--short-window 12` (compare la moyenne
sur 12 mois du ratio à sa moyenne longue).

Sorties dans `out/` : `etude_quatre_cadrans.pdf`, `richesse_reelle.png`, tableaux CSV,
`results.json`. Le résumé et la conclusion de l'étude sont rédigés à partir des résultats : le
texte change si l'inclinaison ne bat pas les poids fixes.

## Version LaTeX

`python -m fq.report` écrit aussi `out/latex/etude.tex` et ses quatre figures, à partir des
mêmes résultats que le PDF.

```bash
cd out/latex && latexmk -pdf etude.tex       # ou pdflatex, deux passes
```

## Organisation

```
fq/bonds.py        rendement total d'une obligation à maturité constante, à partir des taux
fq/indicators.py   les deux ratios, les signaux, les cadrans
fq/backtest.py     rendements des actifs, poids, portefeuilles, mesures
fq/data.py         téléchargement et lecture des données
fq/report.py       analyse, étude PDF, figures (ligne de commande)
fq/latex.py        version LaTeX de l'étude (etude.tex et figures)
fq/synthetic.py    données synthétiques à changements de régime, pour les tests
tests/             tests pytest (calcul obligataire, absence de biais d'anticipation, lecture des données)
data/raw/          données mensuelles utilisées (voir data/README.md)
docs/              la figure principale du README
```

## Données

Séries mensuelles gratuites : FRED (WTI, taux à 10 ans, taux à 3 mois, prix à la consommation),
données de Robert Shiller (S&P 500 et dividendes) et prix de l'or, via les dépôts `datasets` de
datahub. Détail et dates d'extraction dans [`data/README.md`](data/README.md).

## Références

- Charles Gave, *The General Theory of Portfolio Construction*, Gavekal, 2024.
- Harry Browne, *Fail-Safe Investing*, 1999.

## Licence

Code sous licence MIT (voir [`LICENSE`](LICENSE)). Les données restent soumises aux conditions
de leurs sources.
