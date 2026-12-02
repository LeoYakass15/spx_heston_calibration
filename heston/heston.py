"""Heston (1993) model: semi-closed-form price of European options.

Dynamics under the risk-neutral measure:
    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + sigma sqrt(v) dW2,   corr(dW1, dW2) = rho

Five parameters: v0 (today's variance), kappa (speed of mean reversion),
theta (long-term variance), sigma (vol of vol), rho (spot/vol correlation).
"""
import numpy as np

# Integration grid for the Fourier integrals (simple trapezoidal rule)
U = np.linspace(1e-6, 200, 4000)


def char_function(u, S, T, r, q, v0, kappa, theta, sigma, rho):
    """Characteristic function of ln(S_T), in the stable form of
    Albrecher et al. (2007), "The Little Heston Trap"."""
    iu = 1j * u
    b = kappa - rho * sigma * iu
    d = np.sqrt(b**2 + sigma**2 * (iu + u**2))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = (r - q) * iu * T + kappa * theta / sigma**2 * (
        (b - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / sigma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0 + iu * np.log(S))


def heston_price(S, K, T, r, q, params, kind="call"):
    """Price of a European option. K can be an array of strikes (same maturity).

    Call = S e^(-qT) P1 - K e^(-rT) P2, where P1 and P2 are probabilities
    computed from the characteristic function (Heston's original formula).
    """
    v0, kappa, theta, sigma, rho = params
    K = np.atleast_1d(np.asarray(K, dtype=float))
    u = U[:, None]
    lnK = np.log(K)[None, :]
    forward = S * np.exp((r - q) * T)

    phi_u = char_function(u, S, T, r, q, *params)
    phi_shift = char_function(u - 1j, S, T, r, q, *params)

    integrand1 = np.real(np.exp(-1j * u * lnK) * phi_shift / (1j * u * forward))
    integrand2 = np.real(np.exp(-1j * u * lnK) * phi_u / (1j * u))
    P1 = 0.5 + np.trapezoid(integrand1, U, axis=0) / np.pi
    P2 = 0.5 + np.trapezoid(integrand2, U, axis=0) / np.pi

    call = S * np.exp(-q * T) * P1 - K * np.exp(-r * T) * P2
    if kind == "call":
        return call
    return call - S * np.exp(-q * T) + K * np.exp(-r * T)
