"""Contrôle des entrées du pricer d'options.

Les fonctions de ce module ne calculent rien : elles vérifient les valeurs
reçues et lèvent ValueError, avec un message clair, si l'une d'elles est
invalide. Elles ne retournent rien quand tout est correct.
"""

import math
from numbers import Integral, Real

TYPES_OPTION = ("call", "put")


def _verifier_nombre_fini(valeur, nom):
    """Vérifie que valeur est un nombre réel fini (ni nan, ni infini)."""
    if isinstance(valeur, bool) or not isinstance(valeur, Real):
        raise ValueError(f"{nom} doit être un nombre, reçu : {valeur!r}")
    if not math.isfinite(valeur):
        raise ValueError(f"{nom} doit être un nombre fini, reçu : {valeur}")


def _verifier_positif(valeur, nom):
    """Vérifie que valeur est un nombre fini strictement positif."""
    _verifier_nombre_fini(valeur, nom)
    if valeur <= 0:
        raise ValueError(f"{nom} doit être strictement positif, reçu : {valeur}")


def valider_parametres(S0, K, r, sigma, T):
    """Vérifie les paramètres du modèle de Black-Scholes.

    S0 : prix de l'actif aujourd'hui (strictement positif)
    K : strike de l'option (strictement positif)
    r : taux sans risque annuel, en proportion (tout réel fini : un taux négatif est permis)
    sigma : volatilité annuelle, en proportion (strictement positive)
    T : durée en années (strictement positive)

    Lève ValueError au premier paramètre invalide.
    """
    _verifier_positif(S0, "S0")
    _verifier_positif(K, "K")
    _verifier_nombre_fini(r, "r")
    _verifier_positif(sigma, "sigma")
    _verifier_positif(T, "T")


def valider_type_option(type_option):
    """Vérifie que type_option vaut "call" ou "put". Lève ValueError sinon."""
    if type_option not in TYPES_OPTION:
        raise ValueError(
            f"type_option doit valoir 'call' ou 'put', reçu : {type_option!r}"
        )


def valider_n(n, minimum=2, pair=False):
    """Vérifie le nombre de simulations n.

    n : nombre de tirages ou de payoffs
    minimum : valeur minimale acceptée (2 par défaut)
    pair : si True, n doit aussi être pair (nécessaire pour les variables antithétiques)

    Lève ValueError si n n'est pas un entier valide.
    """
    if isinstance(n, bool) or not isinstance(n, Integral):
        raise ValueError(f"n doit être un entier, reçu : {n!r}")
    if n < minimum:
        raise ValueError(f"n doit être supérieur ou égal à {minimum}, reçu : {n}")
    if pair and n % 2 != 0:
        raise ValueError(f"n doit être pair, reçu : {n}")