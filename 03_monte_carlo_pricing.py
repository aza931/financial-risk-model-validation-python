from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt

# Black-Scholes parameters
S0 = 100      # current asset price
K = 100       # strike price
r = 0.03      # annual risk-free rate in years**-1 units
T = 1.0       # maturity in years
sigma = 0.20  # annual volatility, 20% in sqrt(years)**-1 units


def simulate_terminal_prices(S0, r, T, sigma, n_simulations, seed=42):
    """
    Simulates terminal asset prices under the Black-Scholes risk-neutral dynamics.
    S0: current asset price
    r: annual risk-free rate
    T: maturity in years
    sigma: annual volatility
    n_simulations: number of Monte Carlo simulations
    seed: random seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal(n_simulations)
    
    S_T = S0 * np.exp(((r - 0.5 * sigma**2) * T) + (sigma * np.sqrt(T) * Z))
    
    return S_T

n_simulations = 200000

S_T_mc = simulate_terminal_prices(S0, r, T, sigma, n_simulations)

print(f"Mean terminal price: {np.mean(S_T_mc):.4f}")
print(f"Min terminal price:  {np.min(S_T_mc):.4f}")
print(f"Max terminal price:  {np.max(S_T_mc):.4f}")

plt.figure(figsize=(8, 5))
plt.hist(S_T_mc, bins=80, density=True)
plt.axvline(S0, color='red', linestyle="--", label="Initial price $S_0$")
plt.xlabel("Terminal asset price $S_T$")
plt.ylabel("Density")
plt.title("Monte Carlo Simulation of Terminal Asset Prices")
plt.legend()
plt.grid(True)
plt.show()





def call_payoff(S_T, K):
    """
    Payoff of a European call option at maturity.
    
    S_T: asset price at maturity
    K: strike price
    """
    return np.maximum(S_T - K, 0)


def put_payoff(S_T, K):
    """
    Payoff of a European put option at maturity.
    
    S_T: asset price at maturity
    K: strike price
    """
    return np.maximum(K - S_T, 0)



def monte_carlo_option_price(S0, K, r, T, sigma, n_simulations, option_type="call", seed=42):
    """
    Prices a European option using Monte Carlo simulation.
    
    The asset price is simulated under risk-neutral Black-Scholes dynamics.
    The option price is the discounted average payoff.
    """
    S_T = simulate_terminal_prices(S0, r, T, sigma, n_simulations, seed)
    
    if option_type == "call":
        payoffs = call_payoff(S_T, K)
    elif option_type == "put":
        payoffs = put_payoff(S_T, K)
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    
    discounted_payoffs = np.exp(-r * T) * payoffs
    price = np.mean(discounted_payoffs) # Under the central limit theorem, the Monte Carlo estimator is asymptotically normal.
# We estimate the expected discounted payoff and compare it with the analytical Black-Scholes price.
    standard_error = np.std(discounted_payoffs, ddof=1) / np.sqrt(n_simulations)
    
    return price, standard_error

n_simulations = 100000

call_mc, call_mc_std = monte_carlo_option_price(S0, K, r, T, sigma, n_simulations, option_type="call")
put_mc, put_mc_std = monte_carlo_option_price(S0, K, r, T, sigma, n_simulations, option_type="put")

print(f"Monte Carlo call price: {call_mc:.4f} ± {1.96 * call_mc_std:.4f}") # Approximate 95% confidence interval for the Monte Carlo estimator
print(f"Monte Carlo put price:  {put_mc:.4f} ± {1.96 * put_mc_std:.4f}")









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


def black_scholes_put_price(S0, K, r, T, sigma):
    """
    Black-Scholes price of a European put option without dividends.
    """
    d1, d2 = black_scholes_d1_d2(S0, K, r, T, sigma)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S0 * norm.cdf(-d1)
    return put_price


call_bs = black_scholes_call_price(S0, K, r, T, sigma)
put_bs = black_scholes_put_price(S0, K, r, T, sigma)

print("Call option")
print(f"Black-Scholes price: {call_bs:.4f}")
print(f"Monte Carlo price:   {call_mc:.4f}")
print(f"Absolute error:      {abs(call_mc - call_bs):.4f}")
print(f"Relative error:      {abs(call_mc - call_bs) / call_bs * 100:.2f}%")

print("\nPut option")
print(f"Black-Scholes price: {put_bs:.4f}")
print(f"Monte Carlo price:   {put_mc:.4f}")
print(f"Absolute error:      {abs(put_mc - put_bs):.4f}")
print(f"Relative error:      {abs(put_mc - put_bs) / put_bs * 100:.5f}%")



simulation_counts = np.array(np.linspace(1000, 200000,500)).astype(int)

mc_call_prices = []
mc_call_errors = []

for n in simulation_counts:
    price, se = monte_carlo_option_price(S0, K, r, T, sigma, n, option_type="call", seed=42)
    mc_call_prices.append(price)
    mc_call_errors.append(abs(price - call_bs))

mc_call_prices = np.array(mc_call_prices)
mc_call_errors = np.array(mc_call_errors)

plt.figure(figsize=(8, 5))
plt.plot(simulation_counts, mc_call_prices,label="Monte Carlo call price")
plt.axhline(call_bs, linestyle="--", label="Black-Scholes call price")
plt.xscale("log")
plt.xlabel("Number of simulations")
plt.ylabel("Call price")
plt.title("Monte Carlo Convergence Toward Black-Scholes Price")
plt.legend()
plt.grid(True)
plt.show()


plt.figure(figsize=(8, 5))
plt.plot(simulation_counts, mc_call_errors)
plt.xscale("log")
plt.yscale("log")
plt.xlabel("Number of simulations")
plt.ylabel("Absolute error")
plt.title("Monte Carlo Pricing Error")
plt.grid(True)
plt.show()







call_payoffs_mc = call_payoff(S_T_mc, K)
put_payoffs_mc = put_payoff(S_T_mc, K)

plt.figure(figsize=(8, 5))
plt.hist(call_payoffs_mc, bins=85, density=True)
plt.xlabel("Call payoff")
plt.ylabel("Density")
plt.title("Distribution of Simulated Call Payoffs")
plt.grid(True)
plt.show()




