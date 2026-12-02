"""Monte Carlo pricing of a down-and-in put under Heston and under Black-Scholes.

A down-and-in put is the option the investor sells inside a reverse convertible
or an autocall: if the index ever closes below the barrier, the investor takes
the loss of a put at maturity.

Black-Scholes is the special case of Heston with constant variance
(v0 = theta = vol^2, sigma = 0), so one simulator prices both.
"""
import numpy as np


def simulate_paths(S0, T, r, q, params, n_paths=50_000, steps_per_year=252, seed=42):
    """Daily paths of the index (Euler scheme, variance floored at zero)."""
    v0, kappa, theta, sigma, rho = params
    rng = np.random.default_rng(seed)
    n_steps = int(round(T * steps_per_year))
    dt = T / n_steps
    S = np.full(n_paths, S0)
    v = np.full(n_paths, v0)
    running_min = S.copy()
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = rho * z1 + np.sqrt(1 - rho**2) * rng.standard_normal(n_paths)
        v_pos = np.maximum(v, 0)
        S = S * np.exp((r - q - 0.5 * v_pos) * dt + np.sqrt(v_pos * dt) * z1)
        v = v + kappa * (theta - v_pos) * dt + sigma * np.sqrt(v_pos * dt) * z2
        running_min = np.minimum(running_min, S)
    return S, running_min


def down_and_in_put(S0, K, barrier, T, r, q, params, **mc):
    """Price (in index points) of a put that only exists if the barrier is touched."""
    S_T, running_min = simulate_paths(S0, T, r, q, params, **mc)
    knocked_in = running_min <= barrier
    payoff = np.where(knocked_in, np.maximum(K - S_T, 0), 0.0)
    return np.exp(-r * T) * payoff.mean(), knocked_in.mean()


def bs_params(vol):
    """Heston parameters that reproduce Black-Scholes with a flat vol."""
    return [vol**2, 1.0, vol**2, 1e-8, 0.0]
