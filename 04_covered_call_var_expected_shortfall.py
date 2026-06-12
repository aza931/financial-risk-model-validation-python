from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Black-Scholes parameters
S0 = 100      # current asset price
K = 100       # strike price
r = 0.03      # annual risk-free rate in years**-1 units
T = 1.0       # maturity in years
sigma = 0.20  # annual volatility, 20% in sqrt(years)**-1 units


# Portfolio definition
n_shares = 100 #Number of shares held in the underlying asset
n_call_contracts_short = 1 # Number of call option contracts sold
option_multiplier = 100 # One option contract controls 100 shares


# This is a covered call portfolio because the short call exposure is backed by the shares held.
# Here: n_shares = n_call_contracts_short * option_multiplier.


# Risk horizon
trading_days_per_year = 252 #number of days where the market is open
horizon_days = 10 # Risk evaluation period (in days)
horizon = horizon_days / trading_days_per_year #  Risk horizon in years

# Number of risk scenarios simulated 
n_scenarios = 200000

# Real-world drift assumption for risk simulation
# # For short risk horizons, volatility usually dominates the drift effect.
mu = 0.00 #Expected annual return under the real-world probability measure



def black_scholes_d1_d2(S0, K, r, T, sigma):
    """
    Computes d1 and d2 for the Black-Scholes model.
    
    S0: current asset price
    K: strike price
    r: annual risk-free rate
    T: time to maturity in years
    sigma: annual volatility
    """
    d1 = (np.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T)) #log = ln
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def black_scholes_call_price(S0, K, r, T, sigma):
    """
    Black-Scholes price of a European call option without dividends.
    """
    d1, d2 = black_scholes_d1_d2(S0, K, r, T, sigma)
    call_price = S0 * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2) 
    return call_price


def covered_call_portfolio_value(S,K,r,T_remaining,sigma,n_shares=100,n_call_contracts_short=1,option_multiplier=100):
    """
    Value of a covered call portfolio:
    
    Long n_shares shares
    Short n_call_contracts_short call contracts
    
    Each call contract has an option multiplier.
    """
    T_remaining = max(T_remaining, 1e-8)
    
    call_price = black_scholes_call_price(S, K, r, T_remaining, sigma)
    
    stock_value = n_shares * S
    short_call_value = -n_call_contracts_short * option_multiplier * call_price #value of calls on the market if you want "to close" it
    
    return stock_value + short_call_value

call_price_0 = black_scholes_call_price(S0, K, r, T, sigma)

portfolio_value_0 = covered_call_portfolio_value(S0,K,r,T,sigma,n_shares=n_shares,n_call_contracts_short=n_call_contracts_short,option_multiplier=option_multiplier)

print(f"Initial stock position value: {n_shares * S0:.2f}")
print(f"Initial short call position value: {-n_call_contracts_short * option_multiplier * call_price_0:.2f}")
print(f"Initial portfolio value: {portfolio_value_0:.2f}")





rng = np.random.default_rng(42)

Z = rng.standard_normal(n_scenarios)

S_horizon = S0 * np.exp(((mu - 0.5 * sigma**2) * horizon) + (sigma * np.sqrt(horizon) * Z))

print(f"Mean simulated price after {horizon_days} days: {np.mean(S_horizon):.4f}")
print(f"5% quantile:  {np.quantile(S_horizon, 0.05):.4f}") #here we take the value under wich there is the 5% smallest data
print(f"95% quantile: {np.quantile(S_horizon, 0.95):.4f}") #here we take the value under wich there is the 95% smallest data


T_remaining = T - horizon

portfolio_values_horizon = covered_call_portfolio_value(    
    S_horizon,
    K,
    r,
    T_remaining,
    sigma,
    n_shares=n_shares,
    n_call_contracts_short=n_call_contracts_short,
    option_multiplier=option_multiplier
)

pnl = portfolio_values_horizon - portfolio_value_0 #profit and loss
losses = -pnl

print(f"Mean P&L: {np.mean(pnl):.2f}")
print(f"Median P&L: {np.median(pnl):.2f}")
print(f"Mean loss: {np.mean(losses):.2f}")
print(f"Worst simulated loss: {np.max(losses):.2f}")



def value_at_risk(losses, confidence_level):
    """
    Computes historical/simulation-based Value at Risk.
    """
    return np.quantile(losses, confidence_level)


def expected_shortfall(losses, confidence_level):
    """
    Computes Expected Shortfall as the average loss beyond VaR.
    """
    var = value_at_risk(losses, confidence_level)
    tail_losses = losses[losses >= var]
    return np.mean(tail_losses)


confidence_levels = [0.95, 0.99]

risk_results = []

for alpha in confidence_levels:
    var = value_at_risk(losses, alpha)
    es = expected_shortfall(losses, alpha)
    
    risk_results.append({
        "Confidence level": f"{int(alpha * 100)}%", #in 95% or 99% of the scenario you won't lose more than "VaR"
        "VaR": var,
        "Expected Shortfall": es, #in 5% or 1% of worst scenarios you will lose "Expected Shortfall" on average
        "ES / VaR": es / var
    })

risk_table = pd.DataFrame(risk_results)
print(risk_table.to_string(index=False))



var_95 = value_at_risk(losses, 0.95)
var_99 = value_at_risk(losses, 0.99)
es_99 = expected_shortfall(losses, 0.99)

plt.figure(figsize=(8, 5))
plt.hist(losses, bins=100, density=True)
plt.axvline(var_95, color='red', linestyle="--", label=f"VaR 95% = {var_95:.2f}")
plt.axvline(var_99, color='blue', linestyle="--", label=f"VaR 99% = {var_99:.2f}")
plt.axvline(es_99, color='black', linestyle="--", label=f"ES 99% = {es_99:.2f}")
plt.xlabel("Loss")
plt.ylabel("Density")
plt.title(f"Simulated Loss Distribution over {horizon_days} Days")
plt.legend()
plt.grid(True)
plt.show()






worst_indices = np.argsort(losses)[-10:] #ten worst scenario indices

worst_scenarios = pd.DataFrame({
    "Simulated stock price": S_horizon[worst_indices],
    "Portfolio value": portfolio_values_horizon[worst_indices],
    "P&L": pnl[worst_indices],
    "Loss": losses[worst_indices]
})

worst_scenarios.sort_values("Loss", ascending=False)
print(worst_scenarios.to_string(index=False))


























