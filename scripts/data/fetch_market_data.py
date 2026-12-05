"""Fetch real daily ETF OHLCV+adj_close (Yahoo Finance) and Treasury spread (FRED).

Uses Python standard library HTTP (`urllib`) to avoid adding external dependencies
(`ADR-0003`). Outputs are written to gitignored `data/raw/` and `data/context/`.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import time
import urllib.parse
import urllib.request
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yaml

from poc.data.schema import validate_market_panel

_USER_AGENT = "Mozilla/5.0 (compatible; NeuralFactor/0.1)"
_YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
_FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"


def _to_unix_seconds(date_str: str) -> int:
    dt = datetime.fromisoformat(date_str).replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def parse_yahoo_chart_payload(payload: dict, ticker: str) -> pd.DataFrame:
    """Parse Yahoo Finance v8 chart JSON into canonical OHLCV+adj_close DataFrame."""
    chart = payload.get("chart", {})
    if chart.get("error"):
        raise ValueError(f"Yahoo Finance error for {ticker}: {chart['error']}")
    results = chart.get("result") or []
    if not results:
        raise ValueError(f"Empty Yahoo Finance result for {ticker}.")

    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators", {})
    quote = (indicators.get("quote") or [{}])[0]
    adjclose_list = (indicators.get("adjclose") or [{}])[0].get("adjclose")

    if not timestamps or adjclose_list is None:
        raise ValueError(f"Missing timestamps or adjclose for {ticker}.")

    dates = pd.to_datetime(timestamps, unit="s", utc=True).tz_localize(None).normalize()
    df = pd.DataFrame(
        {
            "date": dates,
            "ticker": ticker,
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "adj_close": adjclose_list,
            "volume": quote.get("volume"),
        }
    )
    df = df.dropna(subset=["open", "high", "low", "close", "adj_close", "volume"])
    df = df[df["adj_close"] > 0.0]
    df = df.drop_duplicates(subset=["date", "ticker"], keep="last").sort_values("date")
    panel = df.set_index(["date", "ticker"])
    validate_market_panel(panel)
    return df.reset_index(drop=True)


def parse_fred_csv(csv_text: str, series_id: str = "T10Y2Y") -> pd.DataFrame:
    """Parse FRED CSV response into `(date, yield_spread)` DataFrame."""
    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[dict[str, object]] = []
    for row in reader:
        raw_date = row.get("observation_date") or row.get("DATE")
        raw_val = row.get(series_id)
        if not raw_date or raw_val in (None, "", "."):
            continue
        rows.append({"date": pd.Timestamp(raw_date), "yield_spread": float(raw_val)})
    if not rows:
        raise ValueError(f"No valid observations parsed for FRED series '{series_id}'.")
    return pd.DataFrame(rows).drop_duplicates(subset=["date"], keep="last").sort_values("date")


def fetch_yahoo_etf(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV + adj_close bars for a single ticker from Yahoo Finance."""
    period1 = _to_unix_seconds(start)
    period2 = _to_unix_seconds(end) if end else int(time.time())
    query = urllib.parse.urlencode(
        {
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,split",
        }
    )
    url = f"{_YAHOO_CHART_URL.format(ticker=urllib.parse.quote(ticker))}?{query}"
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    return parse_yahoo_chart_payload(payload, ticker=ticker)


def fetch_fred_series(series_id: str = "T10Y2Y") -> pd.DataFrame:
    """Download a macroeconomic daily CSV series from FRED."""
    url = _FRED_CSV_URL.format(series_id=urllib.parse.quote(series_id))
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        csv_text = resp.read().decode("utf-8")
    return parse_fred_csv(csv_text, series_id=series_id)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint to download ETFs and FRED macro spread from `configs/dataset.yaml`."""
    parser = argparse.ArgumentParser(description="Fetch Yahoo ETF OHLCV + FRED T10Y2Y data.")
    parser.add_argument("--dataset-config", default="configs/dataset.yaml")
    parser.add_argument("--fred-series", default="T10Y2Y")
    parser.add_argument("--delay-seconds", type=float, default=0.5)
    args = parser.parse_args(argv)

    with open(args.dataset_config, encoding="utf-8") as fh:
        ds_cfg = yaml.safe_load(fh) or {}

    uni = ds_cfg.get("universe", {})
    paths = ds_cfg.get("paths", {})
    tickers: list[str] = list(uni.get("tickers", []))
    start: str = str(uni.get("start", "2010-01-01"))
    end: str | None = uni.get("end")

    raw_dir = Path(paths.get("raw", "data/raw"))
    ctx_dir = Path(paths.get("context", "data/context"))
    raw_dir.mkdir(parents=True, exist_ok=True)
    ctx_dir.mkdir(parents=True, exist_ok=True)

    for idx, ticker in enumerate(tickers):
        df = fetch_yahoo_etf(ticker, start=start, end=end)
        out_path = raw_dir / f"{ticker}.parquet"
        df.drop(columns=["ticker"]).to_parquet(out_path, index=False)
        print(f"Saved {ticker}: {len(df)} rows -> {out_path}")
        if idx + 1 < len(tickers) and args.delay_seconds > 0:
            time.sleep(args.delay_seconds)

    spread_df = fetch_fred_series(args.fred_series)
    ctx_path = ctx_dir / "yield_spread.parquet"
    spread_df.to_parquet(ctx_path, index=False)
    print(f"Saved {args.fred_series}: {len(spread_df)} rows -> {ctx_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
