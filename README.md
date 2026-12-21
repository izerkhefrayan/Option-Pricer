# Option Pricer

Pricer d'options européennes (call et put) en Python, par **simulation Monte Carlo** (simple et avec **variables antithétiques**) et par la **formule fermée de Black-Scholes**. Chaque estimation Monte Carlo est livrée avec son erreur standard et un intervalle de confiance à 95 %, et validée face à Black-Scholes.

> Projet personnel de finance quantitative. Toute la théorie (de l'actualisation à la parité call-put) est reconstruite pas à pas dans un récapitulatif, résumé plus bas.

## Résultats

Paramètres : $S_0 = 100$, $K = 100$, $r = 5\,\%$, $\sigma = 20\,\%$, $T = 1$ an, graine fixée à 42.

Prix de référence Black-Scholes : **call = 10,4506**, **put = 5,5735**.

**Call**

| N tirages | MC simple | Erreur std | MC antithétique | Erreur std |
|---:|---:|---:|---:|---:|
| 1 000 | 9,9120 | 0,4483 | 10,0004 | 0,3136 |
| 10 000 | 10,3452 | 0,1477 | 10,4101 | 0,1049 |
| 100 000 | 10,4205 | 0,0468 | 10,4673 | 0,0331 |
| 1 000 000 | 10,4532 | 0,0147 | 10,4565 | 0,0104 |

**Put**

| N tirages | MC simple | Erreur std | MC antithétique | Erreur std |
|---:|---:|---:|---:|---:|
| 1 000 | 5,6607 | 0,2795 | 5,2839 | 0,2048 |
| 10 000 | 5,6478 | 0,0879 | 5,5346 | 0,0667 |
| 100 000 | 5,6122 | 0,0275 | 5,5797 | 0,0210 |
| 1 000 000 | 5,5723 | 0,0087 | 5,5762 | 0,0066 |

Deux constats :

- **Convergence en $1/\sqrt{N}$** : multiplier $N$ par 100 divise l'erreur standard par 10.
- **Antithétiques** : à nombre de payoffs égal, l'erreur standard est environ 1,4 fois plus petite pour le call et 1,3 fois pour le put.

![Convergence Monte Carlo vers Black-Scholes](docs/images/convergence.png)

## Fonctionnalités

- Call et put européens, en une seule interface (`type_option="call"` ou `"put"`).
- Black-Scholes en formule fermée : `call_price`, `put_price`, `d1`, `d2`.
- Monte Carlo simple et antithétique, avec erreur standard et intervalle de confiance à 95 %.
- Reproductibilité par graine (`seed`).
- Validation stricte des entrées (messages d'erreur explicites).
- Suite de 120 tests : valeurs de référence, parité call-put, bornes sans arbitrage, convergence, couverture de l'intervalle de confiance.

## Installation

```bash
git clone https://github.com/izerkhefrayan/Option-Pricer.git
cd Option-Pricer
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -e ".[dev,notebook]"
```

Python 3.10 ou plus est requis. L'installation en mode éditable (`-e`) rend le paquet importable partout sous le nom `option_pricer`, aussi bien dans tes scripts que dans les tests et le notebook. Les extras installent :

- `dev` : `pytest`, pour lancer les tests ;
- `notebook` : `matplotlib`, `pandas` et `jupyter`, pour le notebook.

Pour utiliser uniquement le pricer, `pip install -e .` suffit (il n'installe que `numpy` et `scipy`).

## Utilisation

```python
from option_pricer.black_scholes import call_price, put_price
from option_pricer.monte_carlo import monte_carlo_simple, monte_carlo_antitetique

S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1

# Formule fermée
print(call_price(S0, K, r, sigma, T))   # 10.4505...
print(put_price(S0, K, r, sigma, T))    # 5.5735...

# Monte Carlo
res = monte_carlo_antitetique(S0, K, r, sigma, T, "call", n=100_000, seed=42)
print(res)
# {'prix': ..., 'erreur_standard': ..., 'ic_bas': ..., 'ic_haut': ...}
```

Conventions : `r` et `sigma` sont des proportions (5 % s'écrit `0.05`), `T` est en années. Pour la version antithétique, `n` doit être pair.

## Théorie en bref

Le détail des démonstrations est dans le récapitulatif théorique (voir `docs/`). Voici les résultats utilisés par le code.

**Payoff à l'échéance** : $\max(S_T-K,0)$ pour un call, $\max(K-S_T,0)$ pour un put.

**Prime** : moyenne des payoffs sous la loi « risque-neutre », actualisée :

$$\text{prime} = e^{-rT}\,\mathbb{E}[\text{payoff}(S_T)]$$

**Prix à l'échéance** (modèle log-normal), avec $Z \sim \mathcal{N}(0,1)$ :

$$S_T = S_0 \exp\!\Big(\big(r-\tfrac{\sigma^2}{2}\big)T + \sigma\sqrt{T}\,Z\Big)$$

Le terme $\mu = r - \sigma^2/2$ vient de la condition $\mathbb{E}[S_T] = S_0 e^{rT}$, qui se déduit du calcul de $\mathbb{E}[e^{aZ}] = e^{a^2/2}$.

**Black-Scholes** :

$$C = S_0 N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S_0 N(-d_1)$$

$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

**Parité call-put** : $C - P = S_0 - K e^{-rT}$.

## Méthodes numériques

**Monte Carlo simple.** On tire $N$ valeurs de $Z$, on calcule les payoffs, puis le prix est leur moyenne actualisée. L'erreur standard vaut $\sigma_P/\sqrt{N}$, où $\sigma_P$ est l'écart-type des payoffs (estimé avec $N-1$). L'intervalle de confiance à 95 % est prix $\pm\ 1{,}96 \times$ erreur standard.

**Variables antithétiques.** La loi normale étant symétrique, on utilise des paires $(Z,-Z)$ et on garde la moyenne des deux payoffs. L'estimateur reste sans biais. Sa variance est multipliée par $(1+\rho)/2$ par paire, où $\rho \le 0$ est la corrélation entre les deux payoffs d'une paire (vrai pour tout payoff monotone). Dans le code, l'erreur standard est calculée sur les $N/2$ moyennes de paires, qui sont les vraies observations indépendantes.

**Black-Scholes.** Formule exacte pour l'option européenne : elle sert de référence pour valider le Monte Carlo.

## Validation et tests

```bash
python -m pytest
```

120 tests, qui couvrent :

- **Valeurs de référence** : $C \approx 10{,}45$ et $P \approx 5{,}57$ pour les paramètres ci-dessus, plus des valeurs de la littérature (Hull).
- **Propriétés théoriques** : parité call-put, prix positifs, bornes sans arbitrage, monotonie en $\sigma$, $K$ et $T$.
- **Cas limites** : strike très bas ou très élevé, volatilité très faible.
- **Monte Carlo** : prix proche de Black-Scholes, reproductibilité par graine, couverture de l'intervalle de confiance, décroissance de l'erreur en $1/\sqrt{N}$, réduction de l'erreur par les antithétiques, parité call-put sur les prix simulés.
- **Validation des entrées** : paramètres invalides, type d'option inconnu, $n$ invalide.

## Structure du dépôt

```
Option-Pricer/
├── src/option_pricer/
│   ├── black_scholes.py   # d1, d2, call_price, put_price, facteur d'actualisation
│   ├── monte_carlo.py     # tirages, prix terminaux, payoff, MC simple et antithétique
│   └── validation.py      # contrôle des paramètres d'entrée
├── tests/
│   ├── test_black_scholes.py
│   └── test_monte_carlo.py
├── notebooks/             # la convergence en $1/\sqrt{N}$
|                          # la comparaison simple / antithétique
|                          # vérification graphique de la parité call-put
|             
└── docs/                  # récapitulatif théorique et graphiques produits par le notebook
```

## Notebook 

## Notebook — Étude numérique

**Régénérer les graphiques.** Les trois images de `docs/images/` (`convergence.png`, `erreur_standard.png`, `parite.png`) sont enregistrées par le notebook lui-même. Pour les reproduire, depuis la racine du dépôt :

```bash
jupyter nbconvert --to notebook --execute notebooks/demo.ipynb --output-dir /tmp --output demo_execute.ipynb
```

Le notebook `notebooks/demo.ipynb` propose une étude numérique des méthodes de valorisation implémentées dans le projet. Il s'appuie directement sur les fonctions du paquet `option_pricer` et utilise des graphiques et des comparaisons numériques pour illustrer trois propriétés.

### 1. Convergence de Monte Carlo vers Black-Scholes

On étudie la convergence du prix estimé d'un call vers le prix exact donné par la formule de Black-Scholes.

- Faire varier le nombre de payoffs calculés, de 100 à 1 000 000.
- Comparer les estimations obtenues par Monte Carlo simple et par variables antithétiques.
- Représenter graphiquement les prix estimés en fonction du nombre de simulations.
- Étudier l'écart absolu entre les estimations et le prix théorique.

L'objectif est de vérifier expérimentalement la convergence de l'estimateur et de retrouver le comportement en \(1/\sqrt{n}\) de son erreur standard. Multiplier le nombre de simulations par 100 permet ainsi de diviser approximativement l'erreur standard par 10.

![Convergence des méthodes Monte Carlo](docs/images/convergence.png)

### 2. Comparaison de la précision : Monte Carlo simple et variables antithétiques

On compare les deux méthodes à nombre de payoffs calculés égal afin de mesurer l'intérêt de la réduction de variance.

- Tracer l'évolution de l'erreur standard en fonction du nombre de payoffs, avec les deux axes en échelle logarithmique.
- Comparer les rapports d'erreurs standards pour différentes tailles de simulation.
- Calculer le gain en précision, défini comme le carré du rapport des erreurs standards.
- Estimer la corrélation entre les deux payoffs d'une paire antithétique à partir de ce gain.

Cette expérience met en évidence la réduction de variance apportée par les variables antithétiques. Dans les simulations réalisées, l'erreur standard est environ 1,4 fois plus faible qu'avec Monte Carlo simple, ce qui correspond à un gain en variance d'environ 2.

![Comparaison des erreurs standards](docs/images/erreur_standard.png)

### 3. Vérification numérique de la parité call-put

On vérifie la relation fondamentale de valorisation des options européennes :

\[
C-P=S_0-Ke^{-rT}
\]

Pour cela, on fait varier le strike \(K\) sur un ensemble de 13 valeurs comprises entre 70 et 130.

- Calculer la différence entre le prix du call et celui du put avec Black-Scholes.
- Effectuer le même calcul avec la méthode Monte Carlo antithétique.
- Comparer graphiquement les résultats à la relation théorique.
- Représenter l'écart à la parité pour les deux méthodes.

La formule de Black-Scholes vérifie exactement cette relation, à l'arrondi numérique près. Pour Monte Carlo, l'écart observé provient de l'erreur de simulation.

L'utilisation de la même graine pour le call et le put permet de conserver les mêmes tirages aléatoires et de mieux isoler l'erreur liée à la simulation.

**Conclusion.** Cette étude numérique permet de confronter les résultats théoriques aux simulations, de mesurer le gain apporté par les variables antithétiques et de vérifier une propriété fondamentale de valorisation des options.

![Vérification numérique de la parité call-put](docs/images/parite.png)

## Hypothèses et limites

- Option **européenne** uniquement (exercice à l'échéance).
- Volatilité $\sigma$ et taux $r$ **constants**, prix **log-normal**.
- Pas de dividendes, pas de coûts de transaction, pas de marge de la banque : la prime calculée est le prix « juste » du modèle.
- Le modèle suppose des variations indépendantes. Sur les vrais marchés, les périodes agitées se regroupent, et Black-Scholes ignore cet effet.
- $\sigma$ est un paramètre d'entrée : elle n'est pas estimée à partir de données de marché.

## Pistes d'extension

- Grecques (delta, vega), avec le lien entre le delta et le $\Delta$ du portefeuille de couverture.
- Volatilité implicite.
- Estimation de $\sigma$ à partir de prix historiques.
- Options américaines.

## Auteur

Rayan Izerkhef — [LinkedIn](https://www.linkedin.com/in/rayan-izerkhef-3291453b0/) · [GitHub](https://github.com/izerkhefrayan)
