import yfinance as yf
import pandas as pd
import numpy as np

def index_correlation(ticker: str, benchmark: str, start: str, end: str = None, return_type: str = "log"):
    stock = yf.download(ticker, start=start, end=end)
    index = yf.download(benchmark, start=start, end=end)

    if stock.empty:
        raise ValueError(f"No data found for ticker: {ticker}")

    if index.empty:
        raise ValueError(f"No data found for benchmark: {benchmark}")
    
    stock_prices = stock["Close"].squeeze().rename(ticker)
    index_prices = index["Close"].squeeze().rename(benchmark)

    data = pd.concat([stock_prices, index_prices], axis=1).dropna()

    if return_type == "log":
        returns = data.apply(lambda x: pd.Series(
            np.log(x/x.shift(1))
        ))
    elif return_type == "normal":
        returns = data.pct_change()
    else:
        raise ValueError("return_type must be 'log' or 'normal'")
    
    returns = returns.dropna()
    correlation = returns[ticker].corr(returns[benchmark])

    return {
        "ticker": ticker,
        "benchmark": benchmark,
        "correlation": correlation,
        "observations": len(returns),
        "returns": returns,
    }