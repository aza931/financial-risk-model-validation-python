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
n_shares = 100 
n_call_contracts_short = 1  
option_multiplier = 100  


# Risk horizon
trading_days_per_year = 252 
horizon_days = 10 
horizon = horizon_days / trading_days_per_year  

# Number of risk scenarios simulated 
n_scenarios = 200000

# Real-world drift assumption for risk simulation
mu = 0.00  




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







def stress_test_portfolio(
    S0,
    K,
    r,
    T,
    sigma,
    horizon,
    portfolio_value_0,
    stress_scenarios,
    n_shares=100,
    n_call_contracts_short=1,
    option_multiplier=100
):
    
    """
    Applies deterministic stress scenarios to the portfolio.

    Each scenario can shock:
    - underlying price
    - volatility
    - risk-free rate

    The portfolio is revalued after the risk horizon.
    """
    results = []
    T_remaining = T - horizon

    for scenario in stress_scenarios:
        stressed_S = S0 * (1 + scenario["stock_shock"])
        stressed_sigma = sigma * (1 + scenario["vol_shock"])
        stressed_r = r + scenario["rate_shock"]

        stressed_value = covered_call_portfolio_value(
            stressed_S,
            K,
            stressed_r,
            T_remaining,
            stressed_sigma,
            n_shares=n_shares,
            n_call_contracts_short=n_call_contracts_short,
            option_multiplier=option_multiplier
        )

        pnl = stressed_value - portfolio_value_0
        loss = -pnl

        results.append({
            "Scenario": scenario["name"],
            "Stock shock": scenario["stock_shock"],
            "Volatility shock": scenario["vol_shock"],
            "Rate shock": scenario["rate_shock"],
            "Stressed stock price": stressed_S,
            "Stressed volatility": stressed_sigma,
            "Stressed rate": stressed_r,
            "Portfolio value": stressed_value,
            "P&L": pnl,
            "Loss": loss
        })

    return pd.DataFrame(results)


stress_scenarios = [
    {
        "name": "Equity down 10%",
        "stock_shock": -0.10,
        "vol_shock": 0.00,
        "rate_shock": 0.00
    },
    {
        "name": "Equity down 20%",
        "stock_shock": -0.20,
        "vol_shock": 0.00,
        "rate_shock": 0.00
    },
    {
        "name": "Equity down 30%",
        "stock_shock": -0.30,
        "vol_shock": 0.00,
        "rate_shock": 0.00
    },
    {
        "name": "Volatility up 50%",
        "stock_shock": 0.00,
        "vol_shock": 0.50,
        "rate_shock": 0.00
    },
    {
        "name": "Rate up 100 bps",
        "stock_shock": 0.00,
        "vol_shock": 0.00,
        "rate_shock": 0.01
    },
    {
        "name": "Equity down 20% + vol up 50%",
        "stock_shock": -0.20,
        "vol_shock": 0.50,
        "rate_shock": 0.00
    },
    {
        "name": "Combined severe stress",
        "stock_shock": -0.20,
        "vol_shock": 0.50,
        "rate_shock": 0.01
    }
]



portfolio_value_0 = covered_call_portfolio_value(S0,K,r,T,sigma,n_shares=n_shares,n_call_contracts_short=n_call_contracts_short,option_multiplier=option_multiplier)




stress_results = stress_test_portfolio(
    S0=S0,
    K=K,
    r=r,
    T=T,
    sigma=sigma,
    horizon=horizon,
    portfolio_value_0=portfolio_value_0,
    stress_scenarios=stress_scenarios,
    n_shares=n_shares,
    n_call_contracts_short=n_call_contracts_short,
    option_multiplier=option_multiplier
)


# Format stress test results for readability. 

stress_results_display = stress_results.copy()

percentage_columns = ["Stock shock", "Volatility shock", "Rate shock"]

for col in percentage_columns:
    stress_results_display[col] = stress_results_display[col].apply(lambda x: f"{x * 100:.1f}%")

numeric_columns = [
    "Stressed stock price",
    "Stressed volatility",
    "Stressed rate",
    "Portfolio value",
    "P&L",
    "Loss"
]

for col in numeric_columns:
    stress_results_display[col] = stress_results_display[col].apply(lambda x: round(x, 2))

print("\nStress test results")
print(stress_results_display.to_string(index=False))





# Compare Monte Carlo simulated losses with deterministic stress scenario losses.

rng = np.random.default_rng(42)

Z = rng.standard_normal(n_scenarios)

S_horizon = S0 * np.exp(((mu - 0.5 * sigma**2) * horizon) + (sigma * np.sqrt(horizon) * Z))

T_remainin = T - horizon

portfolio_values_horizon = covered_call_portfolio_value(    
    S_horizon,
    K,
    r,
    T_remainin,
    sigma,
    n_shares=n_shares,
    n_call_contracts_short=n_call_contracts_short,
    option_multiplier=option_multiplier
)

pnl = portfolio_values_horizon - portfolio_value_0 #profit and loss
losses = -pnl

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


var_95 = value_at_risk(losses, 0.95)
var_99 = value_at_risk(losses, 0.99)
es_99 = expected_shortfall(losses, 0.99)


plt.figure(figsize=(10, 5))
plt.bar(stress_results["Scenario"], stress_results["Loss"])
plt.axhline(var_99, color='red', linestyle="--", label=f"VaR 99% = {var_99:.2f}")
plt.axhline(es_99, color='blue', linestyle="--", label=f"ES 99% = {es_99:.2f}")
plt.xticks(rotation=45, ha="right")
plt.ylabel("Loss")
plt.title("Stress Test Losses Compared with VaR and Expected Shortfall")
plt.legend()
plt.grid(True)
plt.show()


worst_stress = stress_results.loc[stress_results["Loss"].idxmax()]

print("Worst stress scenario")
print("---------------------")
print(f"Scenario: {worst_stress['Scenario']}")
print(f"Loss: {worst_stress['Loss']:.2f}")
print(f"P&L: {worst_stress['P&L']:.2f}")
print(f"Portfolio value: {worst_stress['Portfolio value']:.2f}")



stock_shocks = np.array([-0.30, -0.20, -0.10, 0.00, 0.10])
vol_shocks = np.array([0.00, 0.25, 0.50, 1.00])

grid_results = []

T_remaining = T - horizon 

for stock_shock in stock_shocks:
    for vol_shock in vol_shocks:
        stressed_S = S0 * (1 + stock_shock)
        stressed_sigma = sigma * (1 + vol_shock)

        stressed_value = covered_call_portfolio_value(
            stressed_S,
            K,
            r,
            T_remaining,
            stressed_sigma,
            n_shares=n_shares,
            n_call_contracts_short=n_call_contracts_short,
            option_multiplier=option_multiplier
        )

        pnl = stressed_value - portfolio_value_0
        loss = -pnl

        grid_results.append({
            "Stock shock": stock_shock,
            "Volatility shock": vol_shock,
            "Loss": loss
        })

stress_grid = pd.DataFrame(grid_results)

stress_grid_pivot = stress_grid.pivot(
    index="Stock shock",
    columns="Volatility shock",
    values="Loss"
)

print("\nStress loss grid")
print(stress_grid_pivot.round(2).to_string())


plt.figure(figsize=(8, 5))
plt.imshow(stress_grid_pivot.values, aspect="auto")
plt.xticks(
    ticks=np.arange(len(stress_grid_pivot.columns)),
    labels=[f"{x * 100:.0f}%" for x in stress_grid_pivot.columns]
)

plt.yticks(
    ticks=np.arange(len(stress_grid_pivot.index)),
    labels=[f"{x * 100:.0f}%" for x in stress_grid_pivot.index]
)
plt.xlabel("Volatility shock")
plt.ylabel("Stock price shock")
plt.title("Stress Test Loss Grid")

plt.colorbar(label="Loss")

plt.show()


















