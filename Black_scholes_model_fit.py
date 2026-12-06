import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
from scipy.integrate import quad
from datetime import datetime
from scipy.optimize import minimize_scalar
import plotly.express as px
from pathlib import Path
from scipy.stats import norm
import plotly.graph_objects as go

def black_scholes(S, K, T, r, sigma, option_type, q=0):
    """
    Price a European option using the Black–Scholes model.

    Parameters:
        S      : Current price of the underlying asset.
        K      : Option strike (exercise) price.
        T      : Time to expiration, in years.
        r      : Annualized risk-free interest rate, as a decimal.
        sigma  : Annualized volatility of the underlying, as a decimal.
        q      : Annualized continuous dividend yield, as a decimal; defaults to 0.
        
    """


    if S <= 0 or K <= 0:
        raise ValueError("S and K must be positive")

    if T <= 0 or sigma <= 0:
        raise ValueError("T and sigma must be positive")

    

    d1 = (
        np.log(S / K)
        + (r - q + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    
    if option_type=='CE':
        return (
            S * np.exp(-q*T) * norm.cdf(d1)
            - K * np.exp(-r*T) * norm.cdf(d2)
        )
    else:
        return (
             K * np.exp(-r*T) * norm.cdf(-d2)
             - S * np.exp(-q*T) * norm.cdf(-d1)
            )

def fit_sigma_on_dataset(market_prices, spots, strikes, times, rates, types, dividends):
    def mean_squared_error(sigma):
        predictions = np.array([
            black_scholes(
                spots[i], strikes[i], times[i], rates[i],
                sigma, types[i], dividends[i]
            )
            for i in range(len(market_prices))
        ])
        return np.mean((predictions - market_prices) ** 2)

    result = minimize_scalar(
        mean_squared_error,
        bounds=(1e-4, 5.0),
        method="bounded",
    )
    return result


df = pd.read_csv("../data/Train_tbill.csv")
test_data=np.array(df)
trad_date=np.array(test_data[:,1])
exp_date=np.array(test_data[:,2])
option_type=np.array(test_data[:,3])
strike_price=np.array(test_data[:,4])
option_price=np.array(test_data[:,10])
spot_price=np.array(test_data[:,16])
trad_date = np.array([
    datetime.strptime(x.strip(), "%d-%b-%y").date()
    for x in test_data[:, 1]
])

exp_date = np.array([
    datetime.strptime(x.strip(), "%d-%b-%y").date()
    for x in test_data[:, 2]
])

option_type = test_data[:, 3].astype(str)    
strike_price = test_data[:, 4].astype(float)
option_price = test_data[:, 10].astype(float)  
spot_price = test_data[:, 16].astype(float) 
time_to_expiry = np.array([
    (expiry - trade).days / 365.0
    for trade, expiry in zip(trad_date, exp_date)
], dtype=float)
drift=np.array(test_data[:,17]).astype(float) 
r=np.array(test_data[:,18]).astype(float) 
divident=np.array(test_data[:,19]).astype(float)

sigma_fit = fit_sigma_on_dataset(
    option_price, spot_price, strike_price,
    time_to_expiry, r, option_type, divident
)

# Model prices using fitted sigma
predictions = np.array([
    black_scholes(
        spot_price[i],
        strike_price[i],
        time_to_expiry[i],
        r[i],
        sigma_fit.x,
        option_type[i],
        divident[i]
    )
    for i in range(len(option_price))
])

# Actual market prices
actual = np.array(option_price)

# Errors
errors = predictions - actual

# Metrics
mse = np.mean(errors ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(errors))
bias = np.mean(errors)
print("===== Training Error ======")
print(f"Fitted Sigma : {sigma_fit.x:.6f}")
print(f"MSE          : {mse:.6f}")
print(f"RMSE         : {rmse:.6f}")
print(f"MAE          : {mae:.6f}")
print(f"Bias         : {bias:.6f}")

df = pd.read_csv("../data/validate_tbill.csv")
validate_data=np.array(df)
valtrad_date = np.array([
    datetime.strptime(x.strip(), "%d-%b-%y").date()
    for x in validate_data[:, 1]
])
valexp_date = np.array([
    datetime.strptime(x.strip(), "%d-%b-%y").date()
    for x in validate_data[:, 2]
])

val_option_type = validate_data[:, 3].astype(str)
val_strike = validate_data[:, 4].astype(float)
val_market_price = validate_data[:, 10].astype(float)
val_spot = validate_data[:, 16].astype(float)
val_time = np.array([
    (expiry - trade).days / 365.0
    for trade, expiry in zip(valtrad_date, valexp_date)
])
val_rate = validate_data[:, 18].astype(float)
val_dividend = validate_data[:, 19].astype(float)

val_model_price = np.array([
    black_scholes(
        val_spot[i],
        val_strike[i],
        val_time[i],
        val_rate[i],
        sigma_fit.x,
        val_option_type[i],
        val_dividend[i],
    )
    for i in range(len(val_market_price))
])

val_error = val_model_price - val_market_price
print("" \
" ============ Result ===========")


print("" \
" ============ Validation ===========")
print("Validation quotes:", len(val_error))
print("Validation MAE:", np.mean(np.abs(val_error)))
print("Validation RMSE:", np.sqrt(np.mean(val_error ** 2)))
print("Validation bias:", np.mean(val_error))
valuation = pd.DataFrame({
    "valuation_date": valtrad_date,
    "expiry": valexp_date,
    "option_type": val_option_type,
    "strike": val_strike,
    "market_price": val_market_price,
    "model_price": val_model_price,
})

valuation["error"] = valuation["model_price"] - valuation["market_price"]
valuation["absolute_error"] = valuation["error"].abs()

summary = (
    valuation
    .groupby(["valuation_date", "option_type"], as_index=False)
    .agg(
        count=("error", "size"),
        mean_market_price=("market_price", "mean"),
        mean_model_price=("model_price", "mean"),
        mae=("absolute_error", "mean"),
        rmse=("error", lambda errors: (errors.pow(2).mean()) ** 0.5),
        bias=("error", "mean"),
    )
)

print(summary.to_string(index=False))
valuation.to_csv("bs_validation_option_valuation_updated.csv", index=False)
summary.to_csv("bs_validation_option_error_summary_updated.csv", index=False)
print(summary.to_string(index=False))
valuation.to_csv("bs_validation_option_valuation_updated.csv", index=False)
summary.to_csv("bs_validation_option_error_summary_updated_methodb.csv", index=False)

df1 = pd.read_csv("validation_option_error_summary_updated.csv")
df2 = pd.read_csv("bs_validation_option_error_summary_updated_methodb.csv")

df1.columns = [c.lower() for c in df1.columns]
df2.columns = [c.lower() for c in df2.columns]

metrics = ["mae", "rmse", "bias"]
option_types = ["CE", "PE"]

for metric in metrics:
    for opt_type in option_types:
        plt.figure(figsize=(8, 4))

        d1 = df1[df1["option_type"] == opt_type]
        d2 = df2[df2["option_type"] == opt_type]

        plt.plot(
            d1["valuation_date"],
            d1[metric],
            marker="o",
            linewidth=2,
            label="Heston Model"
        )

        plt.plot(
            d2["valuation_date"],
            d2[metric],
            marker="s",
            linewidth=2,
            linestyle="--",
            label="Black-Scholes"
        )

        plt.title(f"{metric.upper()} - {opt_type}")
        plt.xlabel("Valuation Date")
        plt.ylabel(metric.upper())
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.xticks(rotation=45)
        plt.tight_layout()
        filename = f"Method_b_{metric}_{opt_type}.png"
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()
