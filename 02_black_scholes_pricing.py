from scipy.stats import norm
import numpy as np
import matplotlib.pyplot as plt

# Black-Scholes parameters
S0 = 100      # current asset price
K = 100       # strike price
r = 0.03      # annual risk-free rate in years**-1 units
T = 1.0       # maturity in years
sigma = 0.20  # annual volatility, 20% in sqrt(years)**-1 units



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

d1, d2 = black_scholes_d1_d2(S0, K, r, T, sigma)

print(f"d1 = {d1:.4f}")
print(f"d2 = {d2:.4f}")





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

print(f"Black-Scholes call price: {call_bs:.4f}")
print(f"Black-Scholes put price: {put_bs:.4f}")

lhs = call_bs - put_bs #coherence check
rhs = S0 - K * np.exp(-r * T)

print(f"C - P = {lhs:.6f}")
print(f"S0 - K exp(-rT) = {rhs:.6f}")
print(f"Difference = {lhs - rhs:.10f}")





    
# Option price sensitivity analysis to the Underlying Asset Price (S_0)

S0_range = np.linspace(50, 150, 200)

call_prices = [black_scholes_call_price(S, K, r, T, sigma) for S in S0_range]
put_prices = [black_scholes_put_price(S, K, r, T, sigma) for S in S0_range]

plt.figure(figsize=(8, 5))
plt.plot(S0_range, call_prices, label="Call price")
plt.plot(S0_range, put_prices, label="Put price")
#plt.axvline(K, linestyle="--", label="Strike K")
plt.xlabel("Current asset price $S_0$")
plt.ylabel("Option price")
plt.title("Black-Scholes Option Prices as a Function of $S_0$")
plt.legend()
plt.grid(True)
plt.show()


#Option price sensitivity analysis to volatility


sigma_range = np.linspace(0.05, 0.80, 200)

call_prices_vol = [black_scholes_call_price(S0, K, r, T, vol) for vol in sigma_range]
put_prices_vol = [black_scholes_put_price(S0, K, r, T, vol) for vol in sigma_range]

plt.figure(figsize=(8, 5))
plt.plot(sigma_range, call_prices_vol, label="Call price")
plt.plot(sigma_range, put_prices_vol, label="Put price")
plt.xlabel("Volatility $\\sigma$")
plt.ylabel("Option price")
plt.title("Black-Scholes Option Prices as a Function of Volatility")
plt.legend()
plt.grid(True)
plt.show()





#Sensitivity analysis


def black_scholes_greeks(S0, K, r, T, sigma, option_type):
    """
    Computes Delta, Gamma and Vega for a European option under Black-Scholes.
    
    Vega is expressed for a 1.00 change in volatility !
    """
    d1, d2 = black_scholes_d1_d2(S0, K, r, T, sigma)
    
    if option_type == "call":
        delta = norm.cdf(d1) 
    elif option_type == "put":
        delta = norm.cdf(d1) - 1
    else:
        raise ValueError("option_type must be 'call' or 'put'")
    
    gamma = norm.pdf(d1) / (S0 * sigma * np.sqrt(T))
    vega = S0 * norm.pdf(d1) * np.sqrt(T) 
    
    return delta, gamma, vega

call_delta, call_gamma, call_vega = black_scholes_greeks(S0, K, r, T, sigma, "call")
put_delta, put_gamma, put_vega = black_scholes_greeks(S0, K, r, T, sigma, "put")

print("Call Greeks")
print(f"Delta: {call_delta:.4f}")
print(f"Gamma: {call_gamma:.4f}")
print(f"Vega:  {call_vega:.4f}")

print("\nPut Greeks")
print(f"Delta: {put_delta:.4f}")
print(f"Gamma: {put_gamma:.4f}")
print(f"Vega:  {put_vega:.4f}")





