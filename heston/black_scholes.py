"""Black-Scholes price, vega and implied volatility (with a dividend yield q)."""
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def bs_price(S, K, T, r, q, vol, kind="call"):
    d1 = (np.log(S / K) + (r - q + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    if kind == "call":
        return call
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)  # put-call parity


def bs_vega(S, K, T, r, q, vol):
    d1 = (np.log(S / K) + (r - q + 0.5 * vol**2) * T) / (vol * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def implied_vol(price, S, K, T, r, q, kind="call"):
    """The vol that makes the Black-Scholes price equal to the given price."""
    def gap(vol):
        return bs_price(S, K, T, r, q, vol, kind) - price
    return brentq(gap, 0.001, 3.0)
