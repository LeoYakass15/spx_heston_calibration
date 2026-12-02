"""Charts saved to results/."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from heston.black_scholes import implied_vol
from heston.heston import heston_price
from heston.market import DIV

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#7f7f7f"


def label(T):
    return f"{T * 12:.0f}M" if T < 0.95 else f"{T:.1f}Y"


def plot_smiles(quotes, path):
    maturities = sorted(quotes["maturity"].unique())
    fig, axes = plt.subplots(2, 5, figsize=(19, 7), sharey=True)
    for ax, T in zip(axes.flat, maturities):
        g = quotes[quotes["maturity"] == T]
        atm = g.loc[g["moneyness"] == 1.0, "implied_vol"].iloc[0]
        ax.scatter(g["moneyness"] * 100, g["implied_vol"] * 100, color=BLUE, s=18, label="Market")
        ax.plot(g["moneyness"] * 100, g["heston_vol"] * 100, color=ORANGE, lw=2, label="Heston")
        ax.axhline(atm * 100, color=GREY, ls="--", lw=1, label="Black-Scholes (ATM vol)")
        ax.set_title(f"{label(T)} ({g['expiry'].iloc[0]})")
        ax.set_xlabel("Strike (% of spot)")
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Implied vol (%)")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("S&P 500 smile on 29 Oct 2026 (Bloomberg OVDV) vs calibrated Heston", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fit_errors(errors, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([label(T) for T in errors.index], errors.values, color=ORANGE)
    ax.set_ylabel("RMSE (vol points)")
    ax.set_title("Heston fit error by maturity")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_parameter_effects(params, spot, rate, path, T=1.0):
    """How rho and sigma shape the 1-year smile, all else equal."""
    strikes = spot * np.linspace(0.7, 1.2, 26)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, name, values in [(axes[0], "rho", [-0.9, -0.6, -0.3, 0.0]),
                             (axes[1], "sigma", [0.3, 0.6, 1.0, 1.5])]:
        for value in values:
            p = dict(params)
            p[name] = value
            calls = heston_price(spot, strikes, T, rate, DIV, list(p.values()))
            vols = [implied_vol(c, spot, k, T, rate, DIV) for c, k in zip(calls, strikes)]
            ax.plot(strikes / spot * 100, np.array(vols) * 100, lw=2, label=f"{name} = {value}")
        ax.set_title(f"Effect of {name} on the 1Y smile")
        ax.set_xlabel("Strike (% of spot)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Implied vol (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_barrier(bs_curve, heston_value, atm_vol, barrier_vol, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(bs_curve.index * 100, bs_curve.values, color=GREY, lw=2, label="Black-Scholes, flat vol")
    ax.axhline(heston_value, color=ORANGE, lw=2, label=f"Heston: {heston_value:.2f}%")
    for vol, name in [(atm_vol, "ATM vol"), (barrier_vol, "vol at barrier")]:
        ax.axvline(vol * 100, color=BLUE, ls=":", lw=1)
        ax.text(vol * 100 + 0.2, ax.get_ylim()[1] * 0.9, name, color=BLUE)
    ax.set_xlabel("Black-Scholes vol (%)")
    ax.set_ylabel("Price (% of notional)")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
