import numpy as np

from heston.barrier import bs_params, down_and_in_put, simulate_paths
from heston.black_scholes import bs_price, implied_vol
from heston.heston import heston_price

S, T, r, q = 100.0, 1.0, 0.04, 0.013
PARAMS = [0.03, 2.0, 0.04, 0.7, -0.7]


def test_implied_vol_round_trip():
    price = bs_price(S, 90, T, r, q, 0.23, "put")
    assert abs(implied_vol(price, S, 90, T, r, q, "put") - 0.23) < 1e-6


def test_heston_without_vol_of_vol_is_black_scholes():
    strikes = np.array([80, 100, 120])
    heston = heston_price(S, strikes, T, r, q, [0.04, 1.0, 0.04, 1e-4, 0.0])
    assert np.allclose(heston, bs_price(S, strikes, T, r, q, 0.20), atol=1e-3)


def test_negative_rho_gives_put_skew():
    calls = heston_price(S, [80, 120], T, r, q, PARAMS)
    vol_80 = implied_vol(calls[0], S, 80, T, r, q)
    vol_120 = implied_vol(calls[1], S, 120, T, r, q)
    assert vol_80 > vol_120


def test_monte_carlo_matches_formula():
    S_T, _ = simulate_paths(S, T, r, q, PARAMS, n_paths=40_000)
    mc_put = np.exp(-r * T) * np.maximum(S - S_T, 0).mean()
    formula_put = heston_price(S, S, T, r, q, PARAMS, "put")[0]
    assert abs(mc_put - formula_put) < 0.15


def test_down_and_in_put_is_cheaper_than_vanilla_put():
    dip, _ = down_and_in_put(S, S, 70, T, r, q, bs_params(0.20), n_paths=20_000)
    assert 0 < dip < bs_price(S, S, T, r, q, 0.20, "put")
