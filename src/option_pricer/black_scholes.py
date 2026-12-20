import numpy as np
from scipy.stats import norm

from src.option_pricer.validation import valider_parametres


def facteur_actualisation(r, T):
    """Retourne e^(-rT), le facteur qui ramène une somme future à aujourd'hui .

    r : taux sans risque annuel, en proportion (0.05 pour 5 %)
    T : durée en années
    """
    return np.exp(-r * T)

def d1(S0, K, r, sigma, T):
    """Retourne d1 , dans la formule de black scholes .
    
    S0 : le prix de deprt de l'actif a l'instant 0 
    K : le strike de l'option 
    r : taux sans risque annuel, en proportion (0.05 pour 5 %)
    sigma : la volatilité de l'actif 
    T : durée en années
    """
    return (np.log(S0/K)+(r+(sigma**2)/2)*T)/(sigma * np.sqrt(T))

def d2(S0, K, r, sigma, T):
    """Retourne d2 , dans la formule de black scholes .
        
        S0 : le prix de deprt de l'actif a l'instant 0 
        K : le strike de l'option 
        r : taux sans risque annuel, en proportion (0.05 pour 5 %)
        sigma : la volatilité de l'actif 
        T : durée en années
        """
    return d1(S0 , K , r , sigma , T) - sigma*np.sqrt(T) 

def call_price(S0, K, r, sigma, T):
    """Retourne le prix de la prime du call par la formule de black scholes . 
        
    S0 : le prix de deprt de l'actif a l'instant 0 
    K : le strike de l'option 
    r : taux sans risque annuel, en proportion (0.05 pour 5 %)
    sigma : la volatilité de l'actif 
    T : durée en années
    """
    valider_parametres(S0, K, r, sigma, T)
    
    return S0*norm.cdf(d1(S0, K, r, sigma, T))-K*facteur_actualisation(r,T)*norm.cdf(d2(S0, K, r, sigma, T))

def put_price(S0, K, r, sigma, T):
    """Retourne le prix de la prime du put par la formule de black scholes . 
        
        S0 : le prix de deprt de l'actif a l'instant 0 
        K : le strike de l'option 
        r : taux sans risque annuel, en proportion (0.05 pour 5 %)
        sigma : la volatilité de l'actif 
        T : durée en années
        """
    valider_parametres(S0, K, r, sigma, T)
    
    return K*facteur_actualisation(r,T)*norm.cdf(-d2(S0, K, r, sigma, T)) - S0*norm.cdf(-d1(S0, K, r, sigma, T))


