"""Calibrate Heston to the S&P 500 smile and reprice a barrier. Run: python run_analysis.py

Reads the Bloomberg vol surface in data/ and writes charts and tables to results/.
"""
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from heston import plots
from heston.barrier import bs_params, down_and_in_put
from heston.calibration import calibrate, heston_implied_vols
from heston.market import DIV, SPOT, load_quotes

OUT = "results"
os.makedirs(OUT, exist_ok=True)

# 1. Market data: Bloomberg SPX vol surface, 29 Oct 2026
quotes = load_quotes()
print(f"{len(quotes)} SPX options, {quotes['maturity'].nunique()} maturities "
      f"({quotes['expiry'].iloc[0]} to {quotes['expiry'].iloc[-1]}), spot {SPOT:,.2f}")

# 2. Calibration on the whole surface
params = calibrate(quotes)
quotes["heston_vol"] = heston_implied_vols(quotes, list(params.values()))
quotes["error_vol_pts"] = (quotes["heston_vol"] - quotes["implied_vol"]) * 100
quotes.round(5).to_csv(f"{OUT}/calibration_fit.csv", index=False)

print("\nCalibrated Heston parameters")
print(f"  v0    = {params['v0']:.4f}  (spot vol {np.sqrt(params['v0']):.1%})")
print(f"  kappa = {params['kappa']:.2f}    (half-life of a vol shock {np.log(2) / params['kappa'] * 12:.1f} months)")
print(f"  theta = {params['theta']:.4f}  (long-term vol {np.sqrt(params['theta']):.1%})")
print(f"  sigma = {params['sigma']:.2f}    (vol of vol)")
print(f"  rho   = {params['rho']:.2f}   (spot/vol correlation)")
feller = 2 * params["kappa"] * params["theta"] / params["sigma"] ** 2
print(f"  Feller ratio 2*kappa*theta/sigma^2 = {feller:.2f} (above 1 means variance never hits 0)")

errors = quotes.groupby("maturity")["error_vol_pts"].apply(lambda e: np.sqrt((e**2).mean()))
errors.round(2).to_csv(f"{OUT}/fit_errors.csv", header=["rmse_vol_pts"])
print(f"\nFit error (RMSE): {np.sqrt((quotes['error_vol_pts'] ** 2).mean()):.2f} vol pts overall")
print(errors.round(2).to_string())

# 3. Same calibration without the 1-month and 2-month smiles
long_end = quotes[quotes["maturity"] > 0.2].reset_index(drop=True)
params_long = calibrate(long_end)
table = pd.DataFrame({"all maturities": params, "3M and longer": params_long})
table.round(4).to_csv(f"{OUT}/heston_parameters.csv")
print("\nParameters with and without the short end")
print(table.round(3).to_string())

# 4. Reprice a barrier: 1Y down-and-in put, strike 100%, barrier 80%, daily close
one_year = quotes[(quotes["maturity"] - 1).abs() == (quotes["maturity"] - 1).abs().min()]
T, r = one_year["maturity"].iloc[0], one_year["rate"].iloc[0]
strike, barrier = SPOT, 0.80 * SPOT
atm_vol = one_year.loc[one_year["moneyness"] == 1.0, "implied_vol"].iloc[0]
barrier_vol = one_year.loc[one_year["moneyness"] == 0.80, "implied_vol"].iloc[0]


def dip_pct(p, level=0.80):
    price, prob = down_and_in_put(SPOT, strike, level * SPOT, T, r, DIV, p)
    return price / SPOT * 100, prob


heston_value, heston_prob = dip_pct(list(params.values()))
bs_atm, bs_atm_prob = dip_pct(bs_params(atm_vol))
bs_bar, bs_bar_prob = dip_pct(bs_params(barrier_vol))
equivalent_vol = brentq(lambda v: dip_pct(bs_params(v))[0] - heston_value, 0.10, 0.40)

barrier_table = pd.DataFrame({
    "model": ["Black-Scholes, ATM vol", "Black-Scholes, vol at barrier", "Heston (calibrated)"],
    "vol_used": [atm_vol, barrier_vol, np.nan],
    "price_pct_notional": [bs_atm, bs_bar, heston_value],
    "knock_in_probability": [bs_atm_prob, bs_bar_prob, heston_prob],
})
barrier_table.round(4).to_csv(f"{OUT}/barrier_prices.csv", index=False)
print(f"\n{T:.2f}Y down-and-in put (strike 100%, barrier 80%)")
print(barrier_table.round(4).to_string(index=False))
print(f"Flat vol that gives the Heston price: {equivalent_vol:.1%}")

# Same comparison for several barrier levels
rows = []
for level in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85]:
    rows.append({"barrier_pct": level * 100,
                 "heston_pct": dip_pct(list(params.values()), level)[0],
                 "bs_atm_pct": dip_pct(bs_params(atm_vol), level)[0]})
by_level = pd.DataFrame(rows)
by_level["heston_minus_bs"] = by_level["heston_pct"] - by_level["bs_atm_pct"]
by_level.round(3).to_csv(f"{OUT}/barrier_by_level.csv", index=False)
print("\nBy barrier level (% of notional)")
print(by_level.round(2).to_string(index=False))

# 5. Charts
bs_curve = pd.Series({v: dip_pct(bs_params(v))[0] for v in np.arange(0.12, 0.321, 0.01)})
plots.plot_smiles(quotes, f"{OUT}/01_smile_fit.png")
plots.plot_fit_errors(errors, f"{OUT}/02_fit_errors.png")
plots.plot_parameter_effects(params, SPOT, r, f"{OUT}/03_parameter_effects.png")
plots.plot_barrier(bs_curve, heston_value, atm_vol, barrier_vol,
                   "1Y down-and-in put on the SPX, strike 100%, barrier 80%",
                   f"{OUT}/04_barrier_pricing.png")
print(f"\nCharts and tables saved in {OUT}/")
