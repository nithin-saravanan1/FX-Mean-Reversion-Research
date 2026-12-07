# FX Mean Reversion: Correlation, Spreads and Regimes

A Python research project that looks for mean-reversion opportunities between currencies. It measures how strongly currencies move together, estimates what level their correlation reverts to, and turns that into a pairs-trading signal on the price spread. A regime-switching model then flags when a relationship appears to have broken down.

The project applies the toolkit from my earlier SPY/VOO order-book dislocation study (AR(1) half-life, impulse response, OLS with an exogenous driver, ACF/PACF diagnostics, Markov regime switching) to a very different market. ETF dislocations close in minutes because both funds hold the same assets. Currency relationships rest on two separate economies, so they revert over weeks to months and depend on global risk sentiment.

![Rolling correlation](images/04_rolling_correlation.png)

---

## Key question

Correlation itself cannot be traded. If AUD and NZD usually have a 0.85 correlation and it drops to 0.5, there is no instrument that pays when it recovers. What *can* be traded is the **spread** between the two prices. So the project answers three questions in order:

1. **Which currencies move together, and what correlation do they revert to?**
2. **Does the price spread between them mean-revert, and how fast?**
3. **When is that relationship reliable enough to trade, and when has it broken?**

---

## Data

- **Universe:** 9 major currencies against USD: EUR, GBP, AUD, NZD, CAD, JPY, CHF, NOK, SEK.
- **Source:** daily prices from Yahoo Finance via `yfinance`, 10 years.
- **Quote standardization:** Yahoo quotes some pairs as USD per currency (AUDUSD) and others as currency per USD (USDJPY). The second group is inverted so every series is **USD per 1 unit of the currency**. Without this, a strengthening yen would look like a falling number and correlations would have the wrong sign.
- **Market stress:** the VIX index, lagged one day.

---

## Methodology

### 1. Pair scan

Every pair of the nine currencies (36 pairs) is ranked by its Engle-Granger cointegration p-value, alongside its daily return correlation and spread half-life. This shows which pairs are worth studying before going deeper on one.

### 2. Correlation and its mean reversion

Daily log returns give a full correlation matrix across all nine currencies. For the chosen pair, a 60-day rolling correlation shows how the relationship changes over time.

To measure how fast correlation reverts, the model uses **monthly, non-overlapping** correlations. Overlapping 60-day windows share 59 days of data, which makes correlation look far more persistent than it is. An AR(1) model is fitted to the monthly series:

```
corr_t = c + φ × corr_(t−1)

Long-run correlation = c / (1 − φ)
Half-life (months)   = ln(0.5) / ln(φ)
Forecast k months ahead = long-run + φ^k × (current − long-run)
```

### 3. The spread (the FX "mispricing")

The hedge ratio β comes from regressing one log price on the other:

```
spread = log(A) − β × log(B)
z-score = (spread − 252-day mean) / 252-day standard deviation
```

An **Engle-Granger cointegration test** checks whether the spread actually reverts. High correlation alone is not enough: two currencies can move together day to day while their price levels drift apart for years.

### 4. Speed of reversion (AR(1) and impulse response)

```
spread_t = c + φ × spread_(t−1) + ε
Half-life (days) = ln(0.5) / ln(φ)
```

ACF/PACF plots and BIC lag selection (`ar_select_order`) confirm whether one lag is enough. The impulse response shows how a one-time dislocation fades: after k days, φ^k of it remains. Standard errors are HAC (Newey-West) to correct for autocorrelation in daily data.

### 5. Market stress as a driver (in place of liquidity)

In the SPY/VOO study, order-book liquidity explained the mispricing. In currencies, the main driver is risk sentiment: in a sell-off, investors dump commodity currencies (AUD, NZD, NOK) and buy safe havens (JPY, CHF). The model adds lagged VIX and an interaction term to test whether **reversion slows down when markets are stressed**:

```
spread_t = c + φ × s + γ × v + δ × (s × v) + ε
           (s, v = demeaned lagged spread and lagged VIX)

Effective φ at a VIX level = φ + δ × (VIX − average VIX)
```

A positive, significant δ means the spread takes longer to close when VIX is high.

### 6. Regime switching

A two-regime Markov-switching AR(1) model lets both φ and the volatility change between regimes. **Filtered** probabilities are used, not smoothed ones, because filtered probabilities only use data up to each day and so avoid look-ahead bias.

The regime filter is used only if the fitted regimes are meaningful:

- both regimes last at least 5 days on average (expected duration), and
- one regime reverts within 120 days while the other does not.

Otherwise the filter is switched off and the script says so. This check exists because the model often does not find two economically distinct regimes. It can split on volatility instead (calm vs. jumpy days), or put a handful of days into a second regime that it never returns to. Without the check, a degenerate fit can label the pair's normal state as "breakdown" and block every trade.

### 7. Trading signal

| Condition | Action |
|---|---|
| z < −2 and P(not breakdown) > 0.7 | Buy A, sell B |
| z > +2 and P(not breakdown) > 0.7 | Sell A, buy B |
| z back near 0 | Exit |
| P(not breakdown) falls during a trade | Treat as a stop-loss signal |

---

## Results

Pair: `AUD / NZD` · Data: `2016-12-07` to `2026-12-07`

| Measure | Value |
|---|---|
| Full-period return correlation | <!-- from output --> |
| Long-run correlation (AR(1) on monthly correlations) | 0.82 |
| Correlation half-life | 1.0 month |
| Current 60-day correlation | 0.63 |
| Hedge ratio β | 0.707 |
| Cointegration p-value | 0.435 |
| Spread AR(1) φ | 0.9958 (95% CI 0.991 to 1.000) |
| Spread half-life | 163 days |
| VIX interaction p-value | 0.424 |
| Regime model | No persistent second regime found |
| Current z-score / signal | −0.49 / no trade |

**Observations**

- **Correlation reverts quickly; the price spread does not.** AUD and NZD returns have a long-run correlation of 0.82, and deviations from it halve in about a month. The current 60-day reading of 0.63 is well below that level, so the model expects it to recover. But the cointegration test does not reject "no long-run relationship" (p = 0.435), and the spread's AR(1) coefficient of 0.9958 has a confidence interval that reaches 1.0. The two currencies move together day to day, while their price levels have drifted apart over the decade. **High correlation is not the same as a tradable mean-reverting spread.**
- **Reversion is too slow to trade.** Even taking the estimate at face value, a 163-day half-life means a dislocation takes about five months to halve, which is long for a strategy that pays or earns carry on both legs.
- **Market stress shifts the spread but does not change its reversion speed.** Lagged VIX has a small, significant negative effect on the spread level (AUD tends to weaken against NZD when VIX rises), but the interaction term is insignificant (p = 0.424).
- **The regime model found no meaningful second regime.** Its second regime covered only a few days at the start of the sample, with an expected duration of about 3 days and essentially no chance of returning, so the regime filter switched off.
- **Contrast with SPY/VOO.** The ETF pair reverts within minutes because both funds hold the same assets. AUD and NZD reflect two separate economies with different central banks and commodity exposures, and over 10 years that was enough to break the price relationship despite strong day-to-day co-movement.

<!-- Add the top rows of the pair scan here once you've run the updated script. -->

---

## Charts

| | |
|---|---|
| ![Correlation heatmap](images/01_correlation_heatmap.png) | ![Regimes](images/09_regimes.png) |
| Daily return correlations across all nine currencies | Spread with regime probabilities |
| ![Spread and VIX](images/05_spread_vix.png) | ![ACF and PACF](images/06_acf_pacf.png) |
| Spread, lagged spread and lagged VIX | ACF and PACF of the spread |
| ![Impulse response](images/07_impulse_response.png) | ![Half-life vs VIX](images/08_halflife_vs_vix.png) |
| How long a dislocation lasts | Spread half-life at different stress levels |
| ![Prices](images/02_prices.png) | ![Signals](images/10_signals.png) |
| Both currencies, indexed to 100 | Spread z-score with entry signals |

---

## How to run

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
python FX_MeanReversion_Nithin.py
```

The script is split into `# %%` cells, so it also runs cell by cell in PyCharm, VS Code or Colab. Every chart is saved to `images/` automatically.

### Settings

| Setting | Default | Meaning |
|---|---|---|
| `A, B` | `"AUD", "NZD"` | The pair to study (try EUR/CHF, NOK/SEK, EUR/GBP) |
| `PERIOD` | `"10y"` | Price history |
| `CORR_WINDOW` | `60` | Days in the rolling correlation |
| `Z_WINDOW` | `252` | Days in the rolling mean and std for the z-score |
| `Z_ENTRY` | `2.0` | Enter when the z-score is beyond ± this |
| `P_OK_MIN` | `0.7` | Minimum probability of not being in a breakdown regime |
| `BREAKDOWN_HL` | `120` | Half-life (days) above which a regime counts as breakdown |
| `MIN_REGIME_DAYS` | `5` | Minimum average regime duration for the regime filter to be used |

---

## Limitations

- **Full-sample estimates.** The hedge ratio, AR(1) coefficients and Markov parameters are estimated on the whole sample, so the signals use information that was not available at the time. This is fine for research, but a backtest must re-estimate them on a rolling or expanding window.
- **No backtest yet.** The project identifies entry points but does not yet measure profit and loss.
- **One fixed relationship over 10 years.** A single hedge ratio is assumed for the whole decade. Relationships between currencies shift with central-bank policy, so a rolling window may find periods of cointegration that the full sample hides.
- **Carry is ignored.** Holding one currency against another earns or pays the interest-rate difference between the two countries. For pairs like AUD/NZD this can be a large part of the return.
- **Costs and leverage.** Spreads, financing and the leverage typical of FX trading are not modeled.
- **Data quality.** Yahoo Finance FX data can contain gaps and bad ticks.

## Next steps

- [ ] Walk-forward backtest of the signal, with transaction costs and carry
- [ ] Rolling re-estimation of β, φ and the regime model
- [ ] Add the interest-rate differential (from FRED) as a second driver
- [ ] Re-run the pair scan on rolling 2–3 year windows to find periods when pairs were cointegrated

---

## Built with

Python · pandas · NumPy · statsmodels · yfinance · Matplotlib

**Author:** Nithin Saravanan, Finance & Business Analytics, Indiana University Kelley School of Business
