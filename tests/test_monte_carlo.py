"""Tests de la simulation Monte Carlo (src/option_pricer/monte_carlo.py).

Principe : toutes les graines sont fixées, donc chaque test donne toujours le
même verdict. Quand on compare à Black-Scholes, on tolère un écart de
plusieurs erreurs standards plutôt qu'une valeur fixe, parce que l'estimation
est aléatoire.
"""

import numpy as np
import pytest

from src.option_pricer.black_scholes import call_price, put_price
from src.option_pricer.monte_carlo import (
    generer_z,
    monte_carlo_antitetique,
    monte_carlo_simple,
    payoff,
    prix_terminaux,
)

# Jeux de paramètres (S0, K, r, sigma, T)
SCENARIOS = [
    (100, 100, 0.05, 0.2, 1),
    (100, 110, 0.05, 0.3, 0.5),
    (100, 80, 0.03, 0.25, 2),
    (50, 55, 0.01, 0.4, 0.25),
]

CLES_RESULTAT = {"prix", "erreur_standard", "ic_bas", "ic_haut"}


def prix_exact(type_option, S0, K, r, sigma, T):
    """Prix de Black-Scholes, utilisé comme référence."""
    if type_option == "call":
        return call_price(S0, K, r, sigma, T)
    return put_price(S0, K, r, sigma, T)


# --- Briques de base ---

def test_generer_z_taille():
    assert generer_z(1000, seed=1).shape == (1000,)


def test_generer_z_reproductible_avec_graine():
    assert np.array_equal(generer_z(50, seed=42), generer_z(50, seed=42))


def test_generer_z_differents_sans_graine():
    assert not np.array_equal(generer_z(50), generer_z(50))


def test_generer_z_suit_une_loi_normale_centree_reduite():
    z = generer_z(200000, seed=0)
    assert np.mean(z) == pytest.approx(0.0, abs=0.01)
    assert np.std(z) == pytest.approx(1.0, abs=0.01)


def test_prix_terminaux_valeurs_de_reference():
    z = np.array([-1, 0, 0.5, 1])
    attendu = np.array([84.37, 103.05, 113.88, 125.86])
    assert prix_terminaux(100, 0.05, 0.2, 1, z) == pytest.approx(attendu, abs=0.01)


def test_prix_terminaux_toujours_positifs():
    z = generer_z(10000, seed=3)
    assert np.all(prix_terminaux(100, 0.05, 0.5, 2, z) > 0)


def test_prix_terminaux_moyenne_egale_S0_exp_rT():
    # Condition de calibration : E[S_T] = S0 * exp(rT)
    z = generer_z(500000, seed=5)
    moyenne = np.mean(prix_terminaux(100, 0.05, 0.2, 1, z))
    assert moyenne == pytest.approx(100 * np.exp(0.05), rel=0.005)


def test_payoff_call_et_put():
    S_T = np.array([84.37, 103.05, 113.88, 125.86])
    assert payoff(S_T, 100, "call") == pytest.approx([0, 3.05, 13.88, 25.86], abs=0.01)
    assert payoff(S_T, 100, "put") == pytest.approx([15.63, 0, 0, 0], abs=0.01)


def test_payoff_jamais_negatif():
    S_T = generer_z(1000, seed=9) * 20 + 100
    assert np.all(payoff(S_T, 100, "call") >= 0)
    assert np.all(payoff(S_T, 100, "put") >= 0)


def test_payoff_refuse_un_type_inconnu():
    with pytest.raises(ValueError):
        payoff(np.array([100.0]), 100, "straddle")


# --- Structure du résultat ---

@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_le_resultat_contient_les_quatre_cles(fonction):
    res = fonction(100, 100, 0.05, 0.2, 1, "call", 1000, seed=1)
    assert set(res.keys()) == CLES_RESULTAT


@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_l_intervalle_est_centre_sur_le_prix(fonction):
    res = fonction(100, 100, 0.05, 0.2, 1, "call", 10000, seed=1)
    assert res["ic_bas"] < res["prix"] < res["ic_haut"]
    assert res["ic_haut"] - res["ic_bas"] == pytest.approx(2 * 1.96 * res["erreur_standard"])
    assert res["erreur_standard"] > 0


# --- Reproductibilité ---

@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_meme_graine_meme_resultat(fonction):
    r1 = fonction(100, 100, 0.05, 0.2, 1, "call", 10000, seed=7)
    r2 = fonction(100, 100, 0.05, 0.2, 1, "call", 10000, seed=7)
    assert r1 == r2


@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_graines_differentes_resultats_differents(fonction):
    r1 = fonction(100, 100, 0.05, 0.2, 1, "call", 10000, seed=1)
    r2 = fonction(100, 100, 0.05, 0.2, 1, "call", 10000, seed=2)
    assert r1["prix"] != r2["prix"]


# --- Comparaison avec Black-Scholes ---

@pytest.mark.parametrize("type_option", ["call", "put"])
@pytest.mark.parametrize("S0, K, r, sigma, T", SCENARIOS)
@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_le_prix_simule_est_proche_de_black_scholes(fonction, S0, K, r, sigma, T, type_option):
    # Tolérance : 4 erreurs standards (avec graine fixée, le verdict est stable)
    res = fonction(S0, K, r, sigma, T, type_option, 200000, seed=42)
    exact = prix_exact(type_option, S0, K, r, sigma, T)
    assert abs(res["prix"] - exact) < 4 * res["erreur_standard"]


def test_la_parite_call_put_tient_pour_la_simulation_antitetique():
    # Avec la même graine, les mêmes Z servent au call et au put.
    S0, K, r, sigma, T = 100, 100, 0.05, 0.2, 1
    c = monte_carlo_antitetique(S0, K, r, sigma, T, "call", 200000, seed=11)["prix"]
    p = monte_carlo_antitetique(S0, K, r, sigma, T, "put", 200000, seed=11)["prix"]
    assert c - p == pytest.approx(S0 - K * np.exp(-r * T), abs=0.05)


# --- Comportement statistique ---

@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_couverture_de_l_intervalle_de_confiance(fonction):
    # Sur 200 simulations (graines 0 à 199), environ 95 % des intervalles
    # doivent contenir le prix exact. Les graines sont fixées d'avance.
    exact = call_price(100, 100, 0.05, 0.2, 1)
    couverts = 0
    for graine in range(200):
        res = fonction(100, 100, 0.05, 0.2, 1, "call", 5000, seed=graine)
        if res["ic_bas"] <= exact <= res["ic_haut"]:
            couverts += 1
    assert 0.90 <= couverts / 200 <= 0.995


@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_l_erreur_standard_diminue_en_1_sur_racine_de_n(fonction):
    # Multiplier n par 4 divise l'erreur standard par 2.
    petit = fonction(100, 100, 0.05, 0.2, 1, "call", 20000, seed=1)["erreur_standard"]
    grand = fonction(100, 100, 0.05, 0.2, 1, "call", 80000, seed=1)["erreur_standard"]
    assert petit / grand == pytest.approx(2.0, rel=0.1)


@pytest.mark.parametrize("type_option", ["call", "put"])
def test_les_antithetiques_reduisent_l_erreur_standard(type_option):
    simple = monte_carlo_simple(100, 100, 0.05, 0.2, 1, type_option, 100000, seed=42)
    antith = monte_carlo_antitetique(100, 100, 0.05, 0.2, 1, type_option, 100000, seed=42)
    assert antith["erreur_standard"] < simple["erreur_standard"]


# --- Validation des entrées ---

@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
@pytest.mark.parametrize("S0, K, r, sigma, T", [
    (0, 100, 0.05, 0.2, 1),
    (100, -5, 0.05, 0.2, 1),
    (100, 100, 0.05, 0, 1),
    (100, 100, 0.05, 0.2, 0),
    (float("nan"), 100, 0.05, 0.2, 1),
])
def test_refuse_les_parametres_invalides(fonction, S0, K, r, sigma, T):
    with pytest.raises(ValueError):
        fonction(S0, K, r, sigma, T, "call", 1000)


@pytest.mark.parametrize("fonction", [monte_carlo_simple, monte_carlo_antitetique])
def test_refuse_un_type_d_option_inconnu(fonction):
    with pytest.raises(ValueError):
        fonction(100, 100, 0.05, 0.2, 1, "straddle", 1000)


@pytest.mark.parametrize("n", [0, 1, -10, 100.5, "1000"])
def test_simple_refuse_un_n_invalide(n):
    with pytest.raises(ValueError):
        monte_carlo_simple(100, 100, 0.05, 0.2, 1, "call", n)


@pytest.mark.parametrize("n", [0, 2, 3, 1001, -10, 100.5])
def test_antitetique_refuse_un_n_invalide(n):
    with pytest.raises(ValueError):
        monte_carlo_antitetique(100, 100, 0.05, 0.2, 1, "call", n)