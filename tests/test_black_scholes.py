"""Tests des formules de Black-Scholes (src/option_pricer/black_scholes.py)."""

import numpy as np
import pytest

from src.option_pricer.black_scholes import (
    call_price,
    d1,
    d2,
    facteur_actualisation,
    put_price,
)

# Jeux de paramètres (S0, K, r, sigma, T) utilisés dans plusieurs tests
SCENARIOS = [
    (100, 100, 0.05, 0.2, 1),      # à la monnaie, cas de référence
    (100, 110, 0.05, 0.3, 0.5),    # strike au-dessus de S0
    (100, 80, 0.03, 0.25, 2),      # strike bien en dessous de S0
    (50, 55, 0.01, 0.4, 0.25),     # échéance courte, forte volatilité
    (100, 100, 0.0, 0.2, 1),       # taux nul
    (100, 100, -0.01, 0.2, 1),     # taux négatif (permis)
]


# --- Valeurs de référence ---

def test_call_valeur_de_reference():
    assert call_price(100, 100, 0.05, 0.2, 1) == pytest.approx(10.4506, abs=1e-3)


def test_put_valeur_de_reference():
    assert put_price(100, 100, 0.05, 0.2, 1) == pytest.approx(5.5735, abs=1e-3)


def test_valeurs_de_reference_hull():
    # Exemple classique de manuel (Hull) : S0=42, K=40, r=10 %, sigma=20 %, T=0,5
    assert call_price(42, 40, 0.10, 0.2, 0.5) == pytest.approx(4.76, abs=0.01)
    assert put_price(42, 40, 0.10, 0.2, 0.5) == pytest.approx(0.81, abs=0.01)


def test_d1_d2_de_reference():
    assert d1(100, 100, 0.05, 0.2, 1) == pytest.approx(0.35)
    assert d2(100, 100, 0.05, 0.2, 1) == pytest.approx(0.15)


def test_facteur_actualisation():
    assert facteur_actualisation(0.05, 1) == pytest.approx(np.exp(-0.05))
    assert facteur_actualisation(0.0, 3) == pytest.approx(1.0)


# --- Propriétés qui doivent être vraies pour tous les paramètres ---

@pytest.mark.parametrize("S0, K, r, sigma, T", SCENARIOS)
def test_d2_egal_d1_moins_sigma_racine_T(S0, K, r, sigma, T):
    assert d2(S0, K, r, sigma, T) == pytest.approx(d1(S0, K, r, sigma, T) - sigma * np.sqrt(T))


@pytest.mark.parametrize("S0, K, r, sigma, T", SCENARIOS)
def test_parite_call_put(S0, K, r, sigma, T):
    # C - P = S0 - K * exp(-rT)
    c = call_price(S0, K, r, sigma, T)
    p = put_price(S0, K, r, sigma, T)
    assert c - p == pytest.approx(S0 - K * np.exp(-r * T), abs=1e-9)


@pytest.mark.parametrize("S0, K, r, sigma, T", SCENARIOS)
def test_prix_positifs(S0, K, r, sigma, T):
    assert call_price(S0, K, r, sigma, T) > 0
    assert put_price(S0, K, r, sigma, T) > 0


@pytest.mark.parametrize("S0, K, r, sigma, T", SCENARIOS)
def test_bornes_sans_arbitrage(S0, K, r, sigma, T):
    # Un call vaut au moins max(S0 - K*exp(-rT), 0) et au plus S0.
    c = call_price(S0, K, r, sigma, T)
    assert c >= max(S0 - K * np.exp(-r * T), 0) - 1e-9
    assert c <= S0 + 1e-9


# --- Cas limites ---

def test_strike_tres_bas_le_put_vaut_presque_zero():
    assert put_price(100, 1, 0.05, 0.2, 1) == pytest.approx(0.0, abs=1e-6)


def test_strike_tres_eleve_le_call_vaut_presque_zero():
    assert call_price(100, 10000, 0.05, 0.2, 1) == pytest.approx(0.0, abs=1e-6)


def test_volatilite_tres_faible_call_proche_de_la_valeur_intrinseque_actualisee():
    # sigma -> 0 : le call vaut max(S0 - K*exp(-rT), 0)
    assert call_price(100, 90, 0.05, 1e-6, 1) == pytest.approx(100 - 90 * np.exp(-0.05), abs=1e-4)


# --- Comportement attendu quand les paramètres varient ---

def test_le_call_augmente_avec_la_volatilite():
    prix = [call_price(100, 100, 0.05, s, 1) for s in (0.1, 0.2, 0.3, 0.5)]
    assert prix == sorted(prix)


def test_le_put_augmente_avec_la_volatilite():
    prix = [put_price(100, 100, 0.05, s, 1) for s in (0.1, 0.2, 0.3, 0.5)]
    assert prix == sorted(prix)


def test_le_call_diminue_quand_le_strike_augmente():
    prix = [call_price(100, k, 0.05, 0.2, 1) for k in (80, 90, 100, 110, 120)]
    assert prix == sorted(prix, reverse=True)


def test_le_call_augmente_avec_l_echeance():
    prix = [call_price(100, 100, 0.05, 0.2, t) for t in (0.25, 0.5, 1, 2)]
    assert prix == sorted(prix)


# --- Validation des entrées ---

PARAMETRES_INVALIDES = [
    (0, 100, 0.05, 0.2, 1),            # S0 nul
    (-100, 100, 0.05, 0.2, 1),         # S0 négatif
    (100, 0, 0.05, 0.2, 1),            # K nul
    (100, 100, 0.05, 0, 1),            # sigma nul
    (100, 100, 0.05, -0.2, 1),         # sigma négatif
    (100, 100, 0.05, 0.2, 0),          # T nul
    (100, 100, 0.05, 0.2, -1),         # T négatif
    (float("nan"), 100, 0.05, 0.2, 1), # nan
    (100, 100, float("inf"), 0.2, 1),  # infini
    ("100", 100, 0.05, 0.2, 1),        # texte
]


@pytest.mark.parametrize("S0, K, r, sigma, T", PARAMETRES_INVALIDES)
def test_call_refuse_les_parametres_invalides(S0, K, r, sigma, T):
    with pytest.raises(ValueError):
        call_price(S0, K, r, sigma, T)


@pytest.mark.parametrize("S0, K, r, sigma, T", PARAMETRES_INVALIDES)
def test_put_refuse_les_parametres_invalides(S0, K, r, sigma, T):
    with pytest.raises(ValueError):
        put_price(S0, K, r, sigma, T)