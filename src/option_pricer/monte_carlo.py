import numpy as np 

from src.option_pricer.black_scholes import facteur_actualisation
from src.option_pricer.validation import valider_parametres , valider_n, valider_type_option

# Quantile de la loi N(0, 1) pour un intervalle de confiance à 95 %
Z_95 = 1.96

def generer_z(n, seed=None):
    """Retourne un tableau de n tirages de loi normale centrée réduite N(0, 1).

    n : nombre de tirages (entier positif)
    seed : graine du générateur (entier, optionnel).
        Si seed est None, les tirages sont différents à chaque appel.
        Si seed est fixée, les tirages sont toujours les mêmes (utile pour les tests).
    """
    rng = np.random.default_rng(seed)
    return rng.standard_normal(n)

def prix_terminaux(S0, r, sigma, T, z):
    """Retourne les prix a l'instant T a partir de S0 (S_T suit une loi log normal , ln(ST) suit une loi normale )
    S0 : le prix de depart (a l'instant 0 )
    r : le taux sans rique annuel
    sigma : la volatilité de l'actif 
    T : durée en années
    z : vecteur aleatoire dont les valeurs ont été genegées suivany une loi N(0,1)
    """
    return S0*np.exp((r-(sigma**2)/2)*T+sigma*np.sqrt(T)*z)

def payoff(S_T, K , type_option):
    """Retourne le payoff de l'option choisie
    S_T : le prix final (a l'instant T )
    K : le strike de l'option 
    type_option : call ou put 
    """
    valider_type_option(type_option)
    
    if type_option=="call" :
        return np.maximum(S_T-K,0)
    elif type_option == "put":
        return np.maximum(K-S_T,0) 

def monte_carlo_simple(S0, K, r, sigma, T, type_option, n, seed=None):
    """Estime le prix d'une option européenne par simulation Monte Carlo simple.

    On tire n valeurs de Z indépendantes, on calcule les prix S_T puis les
    payoffs, et le prix estimé est la moyenne des payoffs actualisée.

    S0 : le prix de depart (a l'instant 0 )
    K : le strike de l'option 
    r : le taux sans rique annuel
    sigma : la volatilité de l'actif 
    T : durée en années
    type_option : call ou put 
    n : nombre de tirages (entier positif)
    seed : graine du générateur (entier, optionnel).
        Si seed est None, les tirages sont différents à chaque appel.
        Si seed est fixée, les tirages sont toujours les mêmes (utile pour les tests).

    Retourne un dictionnaire avec les clés :
        "prix" : prix estimé de l'option
        "erreur_standard" : erreur standard de cette estimation
        "ic_bas", "ic_haut" : bornes de l'intervalle de confiance à 95 %
    """
    valider_type_option(type_option)
    valider_n(n, minimum=2)
    valider_parametres(S0, K, r, sigma, T)
    
    z= generer_z(n , seed)
    S_T= prix_terminaux(S0, r, sigma, T, z)
    payoffs=payoff(S_T, K,type_option)

    df=facteur_actualisation(r,T)

    prix=np.mean(payoffs)*df
    erreur_standard = np.std(payoffs, ddof=1) / np.sqrt(n) * df

    return {
        "prix": prix,
        "erreur_standard": erreur_standard,
        "ic_bas": prix - Z_95 * erreur_standard,
        "ic_haut": prix + Z_95 * erreur_standard,
    }

def monte_carlo_antitetique(S0, K, r, sigma, T, type_option, n, seed=None):
    """Estime le prix d'une option européenne par Monte Carlo avec variables antithétiques.

    On tire n/2 valeurs de Z et on utilise aussi -Z : chaque paire (Z, -Z) donne
    deux payoffs dont on garde la moyenne. Le prix estimé est la moyenne de ces
    moyennes de paires, actualisée. À nombre de payoffs égal, l'erreur est plus
    petite que pour la version simple quand les deux payoffs d'une paire sont
    corrélés négativement (ce qui est le cas d'un call ou d'un put).

    S0 : le prix de depart (a l'instant 0 )
    K : le strike de l'option 
    r : le taux sans rique annuel
    sigma : la volatilité de l'actif 
    T : durée en années
    type_option : call ou put 
    n : nombre de tirages (entier positif)
    seed : graine du générateur (entier, optionnel).
        Si seed est None, les tirages sont différents à chaque appel.
        Si seed est fixée, les tirages sont toujours les mêmes (utile pour les tests).

    Retourne un dictionnaire avec les clés :
        "prix" : prix estimé de l'option
        "erreur_standard" : erreur standard de cette estimation, calculée sur
            les n/2 moyennes de paires
        "ic_bas", "ic_haut" : bornes de l'intervalle de confiance à 95 %
    """
    valider_type_option(type_option)
    valider_n(n, minimum=4, paire=True)
    valider_parametres(S0, K, r, sigma, T)

    n_paires = n // 2
    z = generer_z(n_paires, seed)

    S_T_1=prix_terminaux(S0, r, sigma, T, z)
    S_T_2=prix_terminaux(S0, r, sigma, T, -z)

    a=payoff(S_T_1, K,type_option)
    b=payoff(S_T_2, K, type_option)

    moyenne_paire=(a+b)/2
    df=facteur_actualisation(r,T)

    prix=np.mean(moyenne_paire)*df
    erreur_standard = np.std(moyenne_paire,ddof=1) / np.sqrt(n_paires)*df
    return {
        "prix": prix,
        "erreur_standard": erreur_standard,
        "ic_bas": prix - Z_95 * erreur_standard,
        "ic_haut": prix + Z_95 * erreur_standard,
    }