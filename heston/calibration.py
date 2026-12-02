"""Calibrate the 5 Heston parameters to market option prices.

We minimise the sum of squared pricing errors, each divided by the option's
Black-Scholes vega. A price error divided by vega is roughly an error in
implied vol, so the fit treats a 1-month put and a 5-year call fairly.
"""
import numpy as np
from scipy.optimize import least_squares

from heston.black_scholes import bs_vega, implied_vol
from heston.heston import heston_price
from heston.market import DIV

NAMES = ["v0", "kappa", "theta", "sigma", "rho"]
START = [0.03, 2.0, 0.04, 0.6, -0.6]
LOWER = [0.001, 0.1, 0.001, 0.05, -0.99]
UPPER = [0.5, 10.0, 0.5, 3.0, 0.5]


def model_prices(quotes, params):
    """Heston price of every quote (one Fourier integral per maturity)."""
    prices = np.zeros(len(quotes))
    for T, group in quotes.groupby("maturity"):
        spot, r, K = group["spot"].iloc[0], group["rate"].iloc[0], group["strike"].values
        calls = heston_price(spot, K, T, r, DIV, params)
        puts = calls - spot * np.exp(-DIV * T) + K * np.exp(-r * T)  # put-call parity
        is_put = (group["type"] == "put").values
        prices[quotes.index.get_indexer(group.index)] = np.where(is_put, puts, calls)
    return prices


def calibrate(quotes):
    vega = bs_vega(quotes["spot"], quotes["strike"], quotes["maturity"], quotes["rate"],
                   DIV, quotes["implied_vol"]).values
    market = quotes["mid"].values

    def errors(params):
        return (model_prices(quotes, params) - market) / vega

    result = least_squares(errors, START, bounds=(LOWER, UPPER), method="trf")
    return dict(zip(NAMES, result.x))


def heston_implied_vols(quotes, params):
    """Convert Heston prices back to implied vols, to compare with the market smile."""
    prices = model_prices(quotes, params)
    return np.array([
        implied_vol(p, row.spot, row.strike, row.maturity, row.rate, DIV, row.type)
        for p, row in zip(prices, quotes.itertuples())])
