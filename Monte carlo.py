import yfinance as yf
import pandas as pd
import numpy as np
import scipy as sp
import plotly as pt
import streamlit as st
from datetime import datetime, timedelta
#getting price data
def getstockdata(symbol):
    stock = yf.Ticker(symbol)
    enddate = datetime.now()
    startdate = enddate - timedelta(days = 3650) #getting 10 years of data
    price = stock.history(start=startdate,end = enddate)
    if price.empty:
        return None
    return price["Close"]
selected_symbols = [
    "^NSEI", "RELIANCE.NS", "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
    "TCS.NS", "INFY.NS", "SUNPHARMA.NS", "HINDUNILVR.NS", "M&M.NS", "LT.NS"]
prices = {}
for sym in selected_symbols:
    data = getstockdata(sym)
    if data is not None:
        prices[sym] = data

df = pd.DataFrame(prices).dropna()
df.to_csv("nsecleandata.csv")

pd.set_option("display.max_rows", None)
print(df)
