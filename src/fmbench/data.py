"""Download and cache daily OHLC prices."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

# Long histories for statistical power, plus UCITS ETFs a European retail investor holds.
UNIVERSE: dict[str, str] = {
    "^GSPC": "S&P 500",
    "^IXIC": "Nasdaq Composite",
    "^STOXX50E": "Euro Stoxx 50",
    "FTSEMIB.MI": "FTSE MIB",
    "BTC-USD": "Bitcoin",
    "SWDA.MI": "iShares Core MSCI World",
    "XMME.MI": "Xtrackers MSCI Emerging Markets",
    "CSBGE7.MI": "iShares EUR Govt Bond 3-7yr",
}

# Markets that trade around the clock: Open equal to the previous Close is normal there.
# EUR/USD and gold futures were left out: their free daily OHLC bars give range-based
# variance far from close-to-close variance, so they cannot be scored on volatility.
CONTINUOUS = {"BTC-USD"}

# Thinly traded UCITS ETFs: intraday bars are unreliable, so volatility is scored on
# squared close-to-close returns instead of Garman–Klass.
CLOSE_ONLY = {"SWDA.MI", "XMME.MI", "CSBGE7.MI"}

START = "2000-01-01"


def download(ticker: str, start: str = START) -> pd.DataFrame:
    """Daily OHLC adjusted for splits and dividends, indexed by date."""
    df = yf.download(ticker, start=start, auto_adjust=True, progress=False, multi_level_index=False)
    df = df[["Open", "High", "Low", "Close"]].dropna()
    df = df[(df > 0).all(axis=1)]
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "date"
    return df


def path_for(ticker: str) -> Path:
    safe = ticker.replace("^", "").replace("=", "_").replace(".", "_")
    return DATA_DIR / f"{safe}.parquet"


def load(ticker: str, refresh: bool = False) -> pd.DataFrame:
    """Load prices from the cache, downloading them on first use."""
    path = path_for(ticker)
    if refresh or not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        download(ticker).to_parquet(path)
    return pd.read_parquet(path)


def main() -> None:
    for ticker, name in UNIVERSE.items():
        df = load(ticker, refresh=True)
        print(
            f"{ticker:<11} {name:<34} {len(df):>6} days  "
            f"{df.index[0]:%Y-%m-%d} → {df.index[-1]:%Y-%m-%d}"
        )


if __name__ == "__main__":
    main()
