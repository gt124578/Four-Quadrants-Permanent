# Données

Fichiers de `data/raw/`, extraits le 30 novembre 2026. Séries mensuelles.

| Fichier | Série | Source | Période |
|---|---|---|---|
| `shiller.csv` | S&P 500 (moyenne mensuelle) et dividendes annualisés | Robert Shiller, via `github.com/datasets/s-and-p-500` | 1871-01 à 2026-09 |
| `gold.csv` | Or, dollars l'once | `github.com/datasets/gold-prices` (`monthly.csv`) | 1833-01 à 2026-10 |
| `wti.csv` | Pétrole WTI au comptant | FRED, série `WTISPLC` | 1946-01 à 2026-10 |
| `gs10.csv` | Taux du Trésor américain à 10 ans, maturité constante | FRED, série `GS10` | 1953-04 à 2026-10 |
| `tbill.csv` | Taux des bons du Trésor à 3 mois | FRED, série `TB3MS` | 1934-01 à 2026-10 |
| `cpi.csv` | Prix à la consommation (CPI-U) | FRED, série `CPIAUCSL` | 1947-01 à 2026-10 |

Notes :

- `shiller.csv` ne garde que les colonnes utilisées (date, indice, dividende). Les dividendes
  valent 0 dans la source à partir de 2023-07 (non encore publiés) : `fq/data.py` reconduit le
  dernier dividende connu.
- L'étude utilise les mois où toutes les séries existent (1953-04 à 2026-09) ; les signaux
  demandent sept ans d'historique et les résultats sont présentés à partir de 1970.
- `python -m fq.report --download` retélécharge ces fichiers depuis les sources.

FRED : Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org.
