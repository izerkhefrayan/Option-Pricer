from src.option_pricer.monte_carlo import monte_carlo_simple, monte_carlo_antitetique

params = dict(S0=100, K=100, r=0.05, sigma=0.2, T=1, type_option="call", n=100000, seed=42)

print(monte_carlo_simple(**params))
print(monte_carlo_antitetique(**params))
