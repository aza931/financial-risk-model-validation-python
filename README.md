# Quantitative Finance Basics: Options Pricing and Risk Analysis

This repository contains a small educational project in quantitative finance.

The goal is to implement basic tools used in option pricing and portfolio risk analysis, including European option payoffs, present value, Black-Scholes pricing, Monte Carlo simulation, Value at Risk, Expected Shortfall and stress testing.

The project is intentionally simple and pedagogical. It focuses on understanding the mathematical and numerical structure behind option pricing and risk measures.

---

## Project Structure

The repository is organized as follows:

- `01_payoffs_and_discounting.py`: introduces European call and put payoffs, as well as present value and discounting.
- `02_black_scholes_pricing.py`: implements the Black-Scholes formula for European call and put options.
- `03_monte_carlo_pricing.py`: prices European options using Monte Carlo simulation and compares the results with Black-Scholes prices.
- `04_covered_call_var_expected_shortfall.py`: analyzes the risk of a covered call portfolio using simulated P&L, Value at Risk and Expected Shortfall.
- `05_stress_testing.py`: applies deterministic stress scenarios to the covered call portfolio and compares stress losses with statistical risk measures.

---

## 1. Payoffs and Discounting

The first script introduces the payoff functions of European options.

A European call option gives the right to buy the underlying asset at the strike price. Its payoff at maturity is:

max(S_T - K, 0)

A European put option gives the right to sell the underlying asset at the strike price. Its payoff at maturity is:

max(K - S_T, 0)

The script also introduces present value (PV) using continuous compounding:

PV = FV × exp(-rT)

This provides the intuition that a future cash flow (FV) must be discounted to be expressed in today's value.

---

## 2. Black-Scholes Pricing

The second script implements the Black-Scholes formula for European options without dividends.

It computes:

- d1 and d2
- European call prices
- European put prices
- Delta
- Gamma
- Vega

It also studies how option prices change when the underlying asset price or volatility changes.

This part introduces the link between option prices and their main market risk factors.

---

## 3. Monte Carlo Pricing

The third script prices European options using Monte Carlo simulation.

The terminal stock price is simulated under the Black-Scholes risk-neutral dynamics:

S_T = S_0 × exp((r - 0.5σ²)T + σ√T Z)

where Z is a standard normal random variable.

The option price is estimated as the discounted average payoff:

Price = exp(-rT) × E[Payoff]

The Monte Carlo price is then compared with the analytical Black-Scholes price.

This section illustrates the use of numerical simulation in option pricing.

---

## 4. Covered Call Portfolio Risk

The fourth script studies the risk of a covered call portfolio.

The portfolio consists of:

- a long position in the underlying stock
- a short position in a European call option

The portfolio is revalued after a short risk horizon using simulated stock price scenarios.

The script computes:

- simulated portfolio values
- profit and loss distribution
- losses
- Value at Risk
- Expected Shortfall
- worst simulated scenarios

This part connects option pricing with portfolio-level risk analysis.

---

## 5. Stress Testing

The fifth script applies deterministic stress scenarios to the covered call portfolio.

The stress scenarios include:

- equity price declines
- volatility shocks
- interest rate shocks
- combined severe scenarios

The objective is to compare statistical risk measures, such as Value at Risk and Expected Shortfall, with deterministic stress losses.

Stress testing is useful because a simple Monte Carlo model may not fully capture extreme market events.

---

## Risk Measures

### Value at Risk

Value at Risk, or VaR, estimates a loss threshold at a given confidence level.

For example, a 99% VaR estimates the loss level that should not be exceeded in 99% of simulated scenarios.

### Expected Shortfall

Expected Shortfall measures the average loss conditional on losses exceeding VaR.

It provides additional information about the tail of the loss distribution and is often more informative than VaR alone for extreme losses.

---

## Model Assumptions and Limitations

This project relies on simplified assumptions:

- the underlying asset follows a geometric Brownian motion
- returns are lognormally distributed
- volatility is constant
- the risk-free rate is constant
- there are no transaction costs
- there are no bid-ask spreads
- there are no liquidity constraints
- options are European and without dividends
- the portfolio is limited to one stock and one short call position

These assumptions make the models easier to understand and implement.

However, they may underestimate real-world risks. In practice, volatility changes over time, liquidity can deteriorate, transaction costs matter, and financial returns may exhibit extreme events more frequently than predicted by a normal distribution.

---

## Requirements

The project uses the following Python libraries:

- numpy
- pandas
- matplotlib
- scipy

They can be installed with:

pip install -r requirements.txt

---

## Disclaimer

This project is for educational purposes only.

It is not financial advice and, of course, should not be used for real investment decisions.
