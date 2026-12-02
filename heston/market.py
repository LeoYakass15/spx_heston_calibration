"""S&P 500 implied vol surface from Bloomberg (screen OVDV, 29 Oct 2026, 3pm New York).

data/spx_vol_surface.csv has one row per listed expiry: the implied forward and
the implied vol at 9 strikes, from 80% to 120% of spot.
Bloomberg data is licensed: keep the CSV out of a public GitHub repo.
"""
import numpy as np
import pandas as pd

from heston.black_scholes import bs_price

PRICING_DATE = pd.Timestamp("2026-10-29")
SPOT = 7700.24   # SPX reference level on the OVDV screen
DIV = 0.01213    # dividend yield shown by Bloomberg

# We calibrate on 10 maturities, from 1 month to 5 years
TARGETS = [1 / 12, 2 / 12, 3 / 12, 6 / 12, 9 / 12, 1.0, 1.5, 2.0, 3.0, 5.0]


def load_surface(path="data/spx_vol_surface.csv"):
    surface = pd.read_csv(path, parse_dates=["expiry"])
    surface["maturity"] = (surface["expiry"] - PRICING_DATE).dt.days / 365
    # Rate implied by the forward: F = S exp((r - q) T)
    surface["rate"] = DIV + np.log(surface["forward"] / SPOT) / surface["maturity"]
    return surface


def pick_maturities(surface):
    """For each target, keep the listed expiry closest to it."""
    rows = [(surface["maturity"] - target).abs().idxmin() for target in TARGETS]
    return surface.loc[rows].reset_index(drop=True)


def load_quotes(path="data/spx_vol_surface.csv"):
    """One row per (maturity, strike), with the option price implied by the vol.

    Below spot we use puts, above spot calls: out-of-the-money options are the
    liquid ones, and the ones the vol surface is built from.
    """
    surface = pick_maturities(load_surface(path))
    rows = []
    for _, exp in surface.iterrows():
        for col in ["80", "90", "95", "97.5", "100", "102.5", "105", "110", "120"]:
            moneyness = float(col) / 100
            strike = SPOT * moneyness
            vol = exp[col] / 100
            kind = "put" if moneyness < 1 else "call"
            rows.append({
                "expiry": exp["expiry"].date(), "maturity": exp["maturity"], "rate": exp["rate"],
                "spot": SPOT, "strike": strike, "moneyness": moneyness, "type": kind,
                "implied_vol": vol,
                "mid": bs_price(SPOT, strike, exp["maturity"], exp["rate"], DIV, vol, kind),
            })
    return pd.DataFrame(rows)
