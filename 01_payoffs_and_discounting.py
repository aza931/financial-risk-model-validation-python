import numpy as np
import matplotlib.pyplot as plt


# Basic option parameters
Kk = 100  # strike price

# Range of possible asset prices at maturity
S_T = np.linspace(50, 150, 500)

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



call_values = call_payoff(S_T, Kk)
put_values = put_payoff(S_T, Kk)


plt.figure(figsize=(8, 5))
plt.plot(S_T, call_values, label="Call payoff")
plt.plot(S_T, put_values, label="Put payoff")
#plt.axvline(Kk, linestyle="--", label="Strike K")
plt.xlabel("Asset price at maturity $S_T$")
plt.ylabel("Payoff")
plt.title("European Call and Put Payoffs")
plt.legend()
plt.grid(True)
plt.show()



## Payoff functions
#
#A European call option gives the right to buy the underlying asset at the strike price K at maturity. Its payoff is max(S_T - K, 0).
#
#A European put option gives the right to sell the underlying asset at the strike price K at maturity. Its payoff is max(K - S_T, 0).
#
#These nonlinear payoff structures are the basis for option pricing and risk analysis.


# Financial parameters
S0 = 100      # current asset price
K = 100       # strike price
r = 0.03      # annual risk-free rate, 3%
T = 1.0       # maturity in years

discount_factor = np.exp(-r * T)

print(discount_factor)
# The discount factor converts a cash flow received at maturity into its present value.

def present_value(future_value, r, T):
    """
    Present value of a future cash flow using continuous compounding.
    
    future_value: amount received at maturity
    r: annual risk-free rate
    T: maturity in years
    """
    return future_value * np.exp(-r * T)



future_cash_flow = 110

pv = present_value(future_cash_flow, r, T)

print(f"Future value: {future_cash_flow:.2f}")
print(f"Present value: {pv:.2f}")


# Simple pedagogical scenarios for the asset price at maturity
S_T_scenarios = np.array([80, 100, 120])

# Associated probabilities
probabilities = np.array([0.25, 0.50, 0.25])


call_payoffs = call_payoff(S_T_scenarios, Kk)
put_payoffs = put_payoff(S_T_scenarios, Kk)

print("Terminal prices:", S_T_scenarios)
print("Call payoffs:", call_payoffs)
print("Put payoffs:", put_payoffs)

expected_call_payoff = np.sum(probabilities * call_payoffs)
expected_put_payoff = np.sum(probabilities * put_payoffs)

print(f"Expected call payoff: {expected_call_payoff:.2f}")
print(f"Expected put payoff: {expected_put_payoff:.2f}")

call_price_toy = present_value(expected_call_payoff, r, T)
put_price_toy = present_value(expected_put_payoff, r, T)

print(f"Toy call price: {call_price_toy:.2f}")
print(f"Toy put price: {put_price_toy:.2f}")



plt.figure(figsize=(8, 5))
plt.bar(S_T_scenarios, call_payoffs, width=3, label="Call payoff")
plt.bar(S_T_scenarios , put_payoffs, width=3, label="Put payoff")
plt.xlabel("Asset price at maturity $S_T$")
plt.ylabel("Payoff")
plt.title("Call and Put Payoffs Across Simple Scenarios")
plt.legend()
plt.grid(True)
plt.show()

















