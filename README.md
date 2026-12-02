# Heston Calibration on the S&P 500 Smile

Black-Scholes uses one volatility for every option. The market does not: on
29 October 2026, a 1-year S&P 500 put struck at 80% of spot traded at **25.1%**
implied vol, while the at-the-money option traded at **17.7%**. This shape is the
**smile** (on equity indices it is mostly a **skew**). It exists because investors
pay up for crash protection, and because the index becomes more volatile when it
falls.

The **Heston model** explains the skew by making volatility random and correlated
with the index. In this project I:

1. calibrate Heston to the real SPX vol surface (Bloomberg, 1 month to 5 years),
2. look at what the parameters say and where the model fails,
3. reprice a **barrier option** and show how far Black-Scholes is from the right price.

**Data.** Bloomberg screen OVDV, SPX Index, mid, 29 Oct 2026 at 3pm New York. Spot
7,700.24, dividend yield 1.213%, implied forward for each expiry, implied vols at
9 strikes from 80% to 120%. I keep 10 expiries: about 1M, 2M, 3M, 6M, 9M, 1Y,
1.6Y, 2.1Y, 3.1Y and 5.1Y, so 90 options. Bloomberg data is licensed, so the CSV
is not in the public repo.

![Smile fit](results/01_smile_fit.png)

## 1. The model in one minute

Heston adds a second equation, for the variance *v*:

- dS = (r − q) S dt + √v S dW₁
- dv = κ (θ − v) dt + σ √v dW₂, with corr(dW₁, dW₂) = ρ

| Parameter | Meaning | What it does to the smile |
|---|---|---|
| v₀ | variance today | level of short-dated vols |
| θ | long-term variance | level of long-dated vols |
| κ | speed at which variance returns to θ | shape of the term structure |
| σ | vol of vol | curvature, fat tails on both sides |
| ρ | correlation between index and vol | **skew**: ρ < 0 means vol rises when the index falls |

![Parameter effects](results/03_parameter_effects.png)

Why Heston and not another stochastic vol model? European options have a
**semi-closed-form price**: the characteristic function of ln(S_T) is known, and one
integral gives the price (Heston, 1993). That makes calibration fast (about 10
seconds here). I use the formulation of Albrecher et al. (2007), "The Little Heston
Trap", which avoids a numerical bug at long maturities.

## 2. Calibration

**Inputs.** Bloomberg gives vols, not prices. I convert each vol into an option
price with Black-Scholes: puts below spot, calls above (out-of-the-money options
are the liquid ones). The rate for each expiry is backed out from the Bloomberg
forward, F = S·e^((r−q)T).

**Objective.** Find the 5 parameters that minimise the sum of squared pricing
errors, each divided by the option's Black-Scholes vega. A price error divided by
vega is approximately an implied vol error, so a cheap 1-month put and an expensive
5-year call count the same. Solver: least squares with bounds (scipy).

**Result.**

| Parameter | Value | Reading |
|---|---|---|
| v₀ | 0.0207 | spot vol 14.4% |
| κ | 5.94 | a vol shock loses half its size in 1.4 months |
| θ | 0.0472 | long-term vol 21.7% |
| σ | 2.01 | very high vol of vol |
| ρ | −0.69 | strong negative spot/vol correlation |

The average error is **0.58 vol points**. From 6 months to 5 years the fit is
very good (0.1 to 0.5 vol pts). The short end is the problem:

![Fit errors](results/02_fit_errors.png)

## 3. Where Heston breaks, and why it matters

**The 1-month smile is the worst fit (1.1 vol pts).** At 1 month the 80% put trades
at 37.7% vol against 13.3% at the money: a 24-point skew. In Heston, variance moves
continuously, so it cannot create such a steep skew over a few weeks. The
optimiser reacts by pushing the vol of vol very high (σ = 2) and making vol mean
revert very fast (κ = 6): that buys a steep short-term skew without making the
long-term skew too steep.

You can see the tension by removing the 1M and 2M expiries:

| | All maturities | 3M and longer |
|---|---|---|
| v₀ | 0.021 | 0.026 |
| κ | 5.94 | 2.86 |
| θ | 0.047 | 0.051 |
| σ | 2.01 | 1.22 |
| ρ | −0.69 | −0.70 |

ρ barely moves: it is the stable parameter, set by the slope of the skew. κ and σ
halve: they are set by whichever part of the surface you ask the model to fit. In
practice, a desk adds **jumps** (Bates model) for the short end, or uses
**stochastic local vol**.

**The Feller condition fails** (2κθ/σ² = 0.14, it should be above 1), so variance
can touch zero in the model. This is normal on SPX data: a steep skew needs a large
σ. In the Monte Carlo I floor the variance at zero.

## 4. Repricing a barrier

The product: a **1-year down-and-in put**, strike 100%, barrier 80% observed at
every daily close. If the S&P 500 ever closes below 80% of its starting level, the
holder gets a put at maturity; otherwise nothing. It is the option an investor
**sells** inside an autocall or a reverse convertible.

I price it by Monte Carlo (50,000 daily paths). Black-Scholes is just Heston with
constant variance (σ = 0), so the same simulator prices both models.

| Model | Vol used | Price (% of notional) | Probability of hitting 80% |
|---|---|---|---|
| Black-Scholes, ATM vol | 17.7% | 2.83% | 15% |
| Black-Scholes, vol at 80% strike | 25.1% | 6.35% | 33% |
| **Heston (calibrated)** | | **4.38%** | **21%** |

![Barrier pricing](results/04_barrier_pricing.png)

**No single Black-Scholes vol gives the right price.** With the ATM vol the put is
35% too cheap; with the vol at the barrier it is 45% too expensive. The flat vol that
matches Heston is 20.9%, and you can only find that number with a smile model.

Why is Heston higher than Black-Scholes at the ATM vol? Because ρ < 0: when the
index falls, vol rises, the fall accelerates, and the barrier is hit more often.

The gap gets bigger as the barrier gets further away:

| Barrier | Heston | Black-Scholes (ATM vol) | Difference |
|---|---|---|---|
| 60% | 2.53% | 0.07% | +2.5 pts |
| 70% | 3.49% | 0.77% | +2.7 pts |
| 80% | 4.38% | 2.83% | +1.6 pts |
| 85% | 4.72% | 4.00% | +0.7 pts |

With a 60% barrier, Black-Scholes says the put is almost worthless. Heston says it is
worth 2.5% of notional. This is the tail risk that investors sell when they
buy autocalls with "safe" low barriers.

## 5. Questions I would expect in an interview

**Why is ρ negative on equity indices?** The leverage effect (a falling stock
price raises the firm's leverage and risk) and, mostly, demand: in a sell-off
everyone buys puts at the same time, so implied vol jumps. That is why the VIX goes
up when the S&P 500 goes down.

**Why weight errors by vega?** Without it, the fit is dominated by expensive
long-dated options and ignores cheap short-dated puts. Dividing by vega turns price
errors into vol errors, which is how traders read a fit.

**Is the calibration stable?** ρ and the vol levels (v₀, θ) are stable. κ and σ
trade off against each other and move a lot with the maturities used (Section 3).
A trader would watch the day-to-day changes of the parameters before trusting the
model's hedges.

**What does Heston get wrong for exotics?** It fits the vanilla smile today, but it
also implies how the smile moves tomorrow (the forward skew). For barriers and
autocalls, that dynamic matters. Local vol fits today's surface exactly but gives a
forward skew that is too flat; Heston is in between. That is why banks use
stochastic local vol for autocalls.

**What would you trade from this?** If Heston, fitted on the long end, says the
short-dated put wing is too expensive, that is a vol relative value signal: sell
1M 80% puts and hedge with longer-dated options. The model says the short-end skew
contains a **jump risk premium** that the diffusion cannot explain.

## How to run

```bash
pip install -r requirements.txt
python run_analysis.py      # about 1 minute
pytest                      # 5 tests
```

Put the Bloomberg surface in `data/spx_vol_surface.csv` (one row per expiry:
expiry, forward, vols at 80, 90, 95, 97.5, 100, 102.5, 105, 110, 120). Spot and
dividend yield are set in `heston/market.py`.