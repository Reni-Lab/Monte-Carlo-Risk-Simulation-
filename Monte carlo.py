import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

selected_symbols = [
    "^NSEI", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "INFY.NS", "SUNPHARMA.NS", "HINDUNILVR.NS", "M&M.NS", "LT.NS",
]

TRADING_DAYS = 252


def getstockdata(symbol):
    """Return ~10 years of daily closing prices for one symbol (or None)."""
    stock = yf.Ticker(symbol)
    enddate = datetime.now()
    startdate = enddate - timedelta(days=3650)
    price = stock.history(start=startdate, end=enddate)
    if price.empty:
        return None
    return price["Close"]


def build_price_frame(symbols):
    """Download all symbols and combine their Close series into one DataFrame."""
    prices = {}
    for sym in symbols:
        data = getstockdata(sym)
        if data is not None and not data.empty:
            prices[sym] = data
        else:
            print(f"Warning: no data for {sym}, skipping.")
    if not prices:
        raise ValueError("No price data was downloaded for any symbol.")
    return pd.DataFrame(prices).sort_index()


def pct_change_over(df, sessions_back):
    """% change of latest close vs `sessions_back` sessions ago, per symbol."""
    if len(df) <= sessions_back:
        return pd.Series(np.nan, index=df.columns)
    latest = df.iloc[-1]
    base = df.iloc[-(sessions_back + 1)]
    return (latest - base) / base * 100


def main():
    df = build_price_frame(selected_symbols)

    # Keep only dates where ALL symbols have prices, so returns line up
    df = df.dropna(how="any")
    if df.empty:
        raise ValueError("No complete price data after aligning symbols.")
    if len(df) < 3:
        raise ValueError("At least three aligned price observations are needed.")

    df.to_csv("nsecleandata.csv")

    # Percentage changes per symbol (index included)
    dailychange = pct_change_over(df, 1)
    weeklychange = pct_change_over(df, 5)              # 5 sessions ≈ 1 week
    yearlychange = pct_change_over(df, TRADING_DAYS)   # ~1 year (was 22 ≈ 1 month)

    # Daily log returns
    logreturns = np.log(df / df.shift(1)).dropna(how="any")

    dailymean = logreturns.mean()
    dailyvolatility = logreturns.std(ddof=1)

    # Annualized estimates
    annualizedlogdrift = dailymean * TRADING_DAYS
    annualizedvolatility = dailyvolatility * np.sqrt(TRADING_DAYS)
    annualizedcovariance = logreturns.cov() * TRADING_DAYS
    correlation = logreturns.corr()

    # Save outputs
    logreturns.to_csv("daily_log_returns.csv")
    parameters = pd.DataFrame({
        "annualized_log_drift": annualizedlogdrift,
        "annualized_volatility": annualizedvolatility,
    })
    parameters.to_csv("asset_parameters.csv")
    annualizedcovariance.to_csv("annualized_covariance.csv")
    correlation.to_csv("correlation.csv")

    # Report
    print(parameters.round(4))
    print("\nCovariance matrix shape:", annualizedcovariance.shape)
    print("Correlation matrix shape:", correlation.shape)

    changes = pd.DataFrame({
        "daily_%": dailychange,
        "weekly_%": weeklychange,
        "yearly_%": yearlychange,
    }).round(2)
    print("\nPrice changes (%):")
    print(changes)


if __name__ == "__main__":
    main()
