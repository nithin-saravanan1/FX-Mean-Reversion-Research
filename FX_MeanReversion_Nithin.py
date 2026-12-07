import os
import warnings
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.ar_model import ar_select_order
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression
from itertools import combinations

warnings.filterwarnings("ignore")

# Settings: currency pair, history length, rolling windows and trading thresholds
A, B = "AUD", "NZD"
PERIOD = "10y"
CORR_WINDOW = 60
Z_WINDOW = 252
Z_ENTRY = 2.0
P_OK_MIN = 0.7
BREAKDOWN_HL = 120
MIN_REGIME_DAYS = 5

# Currencies and their Yahoo tickers; INVERT lists the ones quoted as currency per USD
FX = {
    "EUR": "EURUSD=X", "GBP": "GBPUSD=X", "AUD": "AUDUSD=X", "NZD": "NZDUSD=X",
    "CAD": "CAD=X", "JPY": "JPY=X", "CHF": "CHF=X", "NOK": "NOK=X", "SEK": "SEK=X",
}
INVERT = ["CAD", "JPY", "CHF", "NOK", "SEK"]


# Save the current chart to the images folder, then display it
def show(name):
    os.makedirs("images", exist_ok=True)
    plt.savefig(f"images/{name}.png", dpi=150, bbox_inches="tight")
    plt.show()


# Number of periods for half of a shock to fade, given an AR(1) coefficient
def half_life(phi):
    if phi <= 0:
        return 0.0
    if phi >= 1:
        return np.inf
    return np.log(0.5) / np.log(phi)


# Download prices and VIX, then flip quotes so every currency is USD per 1 unit
raw = yf.download(list(FX.values()) + ["^VIX"], period=PERIOD, auto_adjust=True, progress=False)
names = {v: k for k, v in FX.items()} | {"^VIX": "VIX"}
close = raw["Close"].rename(columns=names)
high = raw["High"].rename(columns=names)
low = raw["Low"].rename(columns=names)

for c in INVERT:
    close[c] = 1 / close[c]
    new_high, new_low = 1 / low[c], 1 / high[c]
    high[c], low[c] = new_high, new_low

prices = close[list(FX)].dropna()
vix = close["VIX"].reindex(prices.index).ffill()
returns = np.log(prices / prices.shift(1)).dropna()
print(f"Data from {prices.index[0].date()} to {prices.index[-1].date()}")

# Scan every currency pair: return correlation, cointegration p-value and spread half-life
scan_rows = []
for x, y in combinations(prices.columns, 2):
    lp = np.log(prices[[x, y]])
    b = np.polyfit(lp[y], lp[x], 1)[0]
    sp = lp[x] - b * lp[y]
    phi_sp = np.polyfit(sp.shift(1).dropna(), sp.iloc[1:], 1)[0]
    scan_rows.append((f"{x}/{y}", returns[x].corr(returns[y]), coint(lp[x], lp[y])[1], half_life(phi_sp)))
scan = pd.DataFrame(scan_rows, columns=["Pair", "Return corr", "Coint p-value", "Spread half-life (days)"])
print("\nPairs ranked by cointegration (lowest p-value first)")
print(scan.sort_values("Coint p-value").round(3).head(10).to_string(index=False))

# Correlation heatmap of daily returns across all currencies
corr = returns.corr()
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns)
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, shrink=0.8)
ax.set_title("Daily return correlations (USD per unit of currency)")
plt.tight_layout()
show("01_correlation_heatmap")

# Both currencies over time, indexed to 100
plt.figure(figsize=(12, 5))
plt.plot(prices[A] / prices[A].iloc[0] * 100, label=A)
plt.plot(prices[B] / prices[B].iloc[0] * 100, label=B)
plt.title(f"{A} and {B} vs USD (indexed to 100)")
plt.ylabel("Index")
plt.legend()
plt.tight_layout()
show("02_prices")

# Daily high-low range and close for each currency over the last year
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
recent = prices.index[-252:]
for ax, c in zip(axes, [A, B]):
    ax.fill_between(recent, low[c].reindex(recent), high[c].reindex(recent), alpha=0.3, label="High-low range")
    ax.plot(recent, prices[c].reindex(recent), lw=1, label="Close")
    ax.set_title(f"{c}: daily range, last year")
    ax.legend()
plt.tight_layout()
show("03_daily_range")

# Rolling correlation, then an AR(1) on monthly correlations to find the long-run level and half-life
roll_corr = returns[A].rolling(CORR_WINDOW).corr(returns[B]).dropna()

monthly_corr = (returns.groupby(pd.Grouper(freq="ME"))
                .apply(lambda x: x[A].corr(x[B]))
                .dropna())
prev = monthly_corr.shift(1).dropna()
phi_c, c_c = np.polyfit(prev, monthly_corr.loc[prev.index], 1)
corr_long_run = c_c / (1 - phi_c)

print(f"\n{A}/{B} full-period return correlation = {returns[A].corr(returns[B]):.2f}")
print(f"Correlation AR(1): phi = {phi_c:.2f}, long-run = {corr_long_run:.2f}, "
      f"half-life = {half_life(phi_c):.1f} months, current {CORR_WINDOW}d = {roll_corr.iloc[-1]:.2f}")

# Rolling correlation against the long-run level it reverts to
plt.figure(figsize=(12, 4))
plt.plot(roll_corr, label=f"{CORR_WINDOW}-day correlation")
plt.axhline(corr_long_run, color="r", ls="--", label=f"Long-run mean ({corr_long_run:.2f})")
plt.title(f"{A}/{B} rolling correlation")
plt.legend()
plt.tight_layout()
show("04_rolling_correlation")

# Cointegration test, hedge ratio, spread and its rolling z-score
log_p = np.log(prices[[A, B]])
coint_p = coint(log_p[A], log_p[B])[1]
beta, alpha = np.polyfit(log_p[B], log_p[A], 1)
spread = log_p[A] - beta * log_p[B]
spread_z = (spread - spread.rolling(Z_WINDOW).mean()) / spread.rolling(Z_WINDOW).std()

print(f"Hedge ratio beta = {beta:.3f}, cointegration p-value = {coint_p:.3f}")

df = pd.DataFrame({"spread": spread})
df["spread_lag"] = df["spread"].shift(1)
df["vix_lag"] = vix.shift(1)

# Spread and lagged spread on top, lagged VIX below
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].plot(df["spread"], label="Spread")
axes[0].plot(df["spread_lag"], label="Spread (lag 1)", alpha=0.6)
axes[0].set_title(f"{A}/{B} spread: log({A}) - {beta:.2f} x log({B})")
axes[0].legend()
axes[1].plot(df["vix_lag"], color="tab:red", label="VIX (lag 1)")
axes[1].set_title("Market stress driver")
axes[1].legend()
plt.tight_layout()
show("05_spread_vix")

# ACF and PACF of the spread, then choose the number of lags by BIC
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sm.graphics.tsa.plot_acf(df["spread"].dropna(), lags=50, ax=axes[0])
sm.graphics.tsa.plot_pacf(df["spread"].dropna(), lags=50, ax=axes[1])
plt.tight_layout()
show("06_acf_pacf")

sel = ar_select_order(df["spread"].dropna(), maxlag=10, ic="bic")
print("Lags selected by BIC:", sel.ar_lags)

# AR(1) regression of the spread on its lag, with HAC standard errors, and the resulting half-life
d = df.dropna()
ar1 = sm.OLS(d["spread"], sm.add_constant(d["spread_lag"])).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
print(ar1.summary())

phi = ar1.params["spread_lag"]
hl = half_life(phi)
print(f"phi = {phi:.4f}, half-life = {hl:.1f} days")

# Impulse response: how much of a one-time shock to the spread remains after each day
periods = int(min(hl * 4, 1000)) if np.isfinite(hl) else 500
shock = phi ** np.arange(periods)
plt.figure(figsize=(10, 4))
plt.plot(shock)
if np.isfinite(hl):
    plt.axvline(hl, color="red", ls="--", label=f"Half-life: {hl:.0f} days")
plt.axhline(0.5, color="gray", ls=":")
plt.title(f"{A}/{B} spread impulse response: how long does a dislocation last?")
plt.xlabel("Days after shock")
plt.ylabel("Remaining dislocation (normalized)")
plt.legend()
plt.tight_layout()
show("07_impulse_response")

# Regression with lagged VIX and a spread x VIX interaction, to test whether reversion slows under stress
d = df.dropna().copy()
d["s_dm"] = d["spread_lag"] - d["spread_lag"].mean()
d["v_dm"] = d["vix_lag"] - d["vix_lag"].mean()
d["s_x_v"] = d["s_dm"] * d["v_dm"]

vix_model = sm.OLS(d["spread"], sm.add_constant(d[["s_dm", "v_dm", "s_x_v"]])).fit(
    cov_type="HAC", cov_kwds={"maxlags": 5})
print(vix_model.summary())

vix_levels = np.arange(12, 46, 2)
hl_by_vix = [half_life(vix_model.params["s_dm"] + vix_model.params["s_x_v"] * (v - d["vix_lag"].mean()))
             for v in vix_levels]
for v in [15, 35]:
    phi_v = vix_model.params["s_dm"] + vix_model.params["s_x_v"] * (v - d["vix_lag"].mean())
    print(f"Spread half-life at VIX {v} = {half_life(phi_v):.0f} days")

# Spread half-life at different VIX levels
plt.figure(figsize=(10, 4))
plt.plot(vix_levels, hl_by_vix, marker="o")
plt.title(f"{A}/{B} spread half-life vs market stress "
          f"(interaction p-value = {vix_model.pvalues['s_x_v']:.3f})")
plt.xlabel("VIX level")
plt.ylabel("Half-life (days)")
plt.tight_layout()
show("08_halflife_vs_vix")

# Two-regime Markov-switching AR(1) on the spread (in %), with a fixed seed and a fallback fit
s = (d["spread"] - d["spread"].mean()) * 100
ms = MarkovAutoregression(s, k_regimes=2, order=1, switching_ar=True, switching_variance=True)
np.random.seed(0)
try:
    ms_res = ms.fit(search_reps=20)
except np.linalg.LinAlgError:
    ms_res = ms.fit()
print(ms_res.summary())

phis = [ms_res.params[f"ar.L1[{k}]"] for k in range(2)]
sigmas = [np.sqrt(ms_res.params[f"sigma2[{k}]"]) for k in range(2)]
durations = np.asarray(ms_res.expected_durations)
for k in range(2):
    print(f"Regime {k}: phi = {phis[k]:.4f}, half-life = {half_life(phis[k]):.1f} days, "
          f"daily vol = {sigmas[k]:.3f}%, expected duration = {durations[k]:.1f} days")

# Use the regime filter only if both regimes last at least MIN_REGIME_DAYS, one regime reverts
# within BREAKDOWN_HL and the other does not; otherwise switch the filter off
slow, fast = int(np.argmax(phis)), int(np.argmin(phis))
regimes_valid = (durations.min() >= MIN_REGIME_DAYS
                 and half_life(phis[fast]) <= BREAKDOWN_HL < half_life(phis[slow]))
if regimes_valid:
    prob_ok = 1 - ms_res.filtered_marginal_probabilities[slow]
    print(f"Regime {slow} is the breakdown regime (half-life > {BREAKDOWN_HL} days).")
else:
    prob_ok = pd.Series(1.0, index=ms_res.filtered_marginal_probabilities.index)
    print("No persistent breakdown regime found (a regime is too short-lived, or both regimes "
          "revert at similar speeds), so the regime filter is switched off.")

# Spread with breakdown periods shaded, and the filtered probability of not being in breakdown
fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
axes[0].plot(spread, color="k", lw=1)
axes[0].fill_between(prob_ok.index, spread.min(), spread.max(),
                     where=prob_ok < 0.5, color="tab:red", alpha=0.15, label="Breakdown regime")
axes[0].set_title(f"{A}/{B} spread (red = breakdown regime more likely)")
axes[0].legend()
axes[1].plot(prob_ok, color="tab:green")
axes[1].axhline(P_OK_MIN, color="gray", ls="--", label=f"Trade threshold ({P_OK_MIN})")
axes[1].set_title("Filtered probability: NOT in breakdown regime")
axes[1].set_ylim(0, 1)
axes[1].legend()
plt.tight_layout()
show("09_regimes")

# Entry signals: buy A / sell B when z < -Z_ENTRY, sell A / buy B when z > Z_ENTRY,
# only when the probability of not being in breakdown is above P_OK_MIN
signal = pd.DataFrame({"z": spread_z, "p_ok": prob_ok}).dropna()
signal["entry"] = 0
signal.loc[(signal["z"] < -Z_ENTRY) & (signal["p_ok"] > P_OK_MIN), "entry"] = 1
signal.loc[(signal["z"] > Z_ENTRY) & (signal["p_ok"] > P_OK_MIN), "entry"] = -1
print(signal.tail(10))
print(f"Today: z = {signal['z'].iloc[-1]:.2f}, P(not breakdown) = {signal['p_ok'].iloc[-1]:.2f}, "
      f"entry signal = {signal['entry'].iloc[-1]}")

# Spread z-score with entry signals marked
plt.figure(figsize=(12, 5))
plt.plot(signal["z"], color="k", lw=1, label="Spread z-score")
for lvl in [Z_ENTRY, -Z_ENTRY]:
    plt.axhline(lvl, color="r", ls="--")
plt.axhline(0, color="gray", lw=0.5)
longs = signal[signal["entry"] == 1]
shorts = signal[signal["entry"] == -1]
plt.scatter(longs.index, longs["z"], marker="^", color="tab:green", s=30, label=f"Buy {A} / sell {B}")
plt.scatter(shorts.index, shorts["z"], marker="v", color="tab:red", s=30, label=f"Sell {A} / buy {B}")
plt.title(f"{A}/{B} entry signals (|z| > {Z_ENTRY} and P(not breakdown) > {P_OK_MIN})")
plt.legend()
plt.tight_layout()
show("10_signals")