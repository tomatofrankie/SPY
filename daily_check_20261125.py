#!/usr/bin/env python3
"""
Post-close daily action check for the SPY trend/momentum strategy.

Run this after the market close (typically around 4:00 PM ET) to decide what
position action to take for the next trading session.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MAIN_DIR = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import tg

import numpy as np
import pandas as pd
import yfinance as yf

TRADING_DAYS = 252


@dataclass(frozen=True)
class DailyCheckConfig:
    ticker: str = "SPY"
    start: str = "2004-01-01"
    sma_window: int = 200
    momentum_window: int = 63
    vol_window: int = 20
    target_vol: float = 0.12
    max_leverage: float = 1.0
    current_weight: float = 0.0
    portfolio_value: float = 10_000.0
    entry_price: float = 0.0
    outdir: Path = MAIN_DIR / "outputs"
    logdir: Path = MAIN_DIR / "log"
    position_file: Path | None = MAIN_DIR / "positions.csv"


def monthly_log_path(logdir: Path) -> Path:
    logdir.mkdir(parents=False, exist_ok=True)
    month = datetime.now().strftime("%Y-%m")
    return logdir / f"daily_check_{month}.log"


def write_log(message: str, logdir: Path) -> None:
    path = monthly_log_path(logdir)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")


def download_prices(config: DailyCheckConfig) -> pd.DataFrame:
    data = yf.download(
        config.ticker,
        start=config.start,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if data.empty:
        raise RuntimeError(f"No price data downloaded for {config.ticker}.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in needed if col not in data.columns]
    if missing:
        raise RuntimeError(f"Downloaded data is missing columns: {missing}")

    return data.loc[:, needed].dropna()


def compute_signal(config: DailyCheckConfig, prices: pd.DataFrame) -> pd.DataFrame:
    close = prices["Close"]
    daily_returns = close.pct_change()

    sma = close.rolling(config.sma_window).mean()
    momentum = close.pct_change(config.momentum_window)
    realized_vol = daily_returns.rolling(config.vol_window).std() * np.sqrt(TRADING_DAYS)

    trend_on = (close > sma) & (momentum > 0)
    raw_weight = config.target_vol / realized_vol
    target_weight = raw_weight.clip(lower=0.0, upper=config.max_leverage).where(trend_on, 0.0)

    result = prices.copy()
    result["SMA"] = sma
    result["Momentum"] = momentum
    result["RealizedVol"] = realized_vol
    result["TargetWeight"] = target_weight
    result["Position"] = target_weight.shift(1).fillna(0.0)
    return result


def ensure_position_csv(position_file: Path, ticker: str) -> None:
    if position_file is None:
        return

    position_file.parent.mkdir(parents=True, exist_ok=True)
    if position_file.exists():
        return

    default_df = pd.DataFrame(
        [{
            "Ticker": ticker.upper(),
            "CurrentWeight": 0.0,
            "PortfolioValue": float(portfolio_value) if "portfolio_value" in locals() else 0.0,
            "EntryPrice": 0.0,
            "TargetWeight": 0.0,
            "Action": "HOLD",
            "TradeValue": 0.0,
            "TradeShares": 0.0,
            "Date": datetime.now().strftime("%Y-%m-%d"),
            "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }]
    )
    default_df.to_csv(position_file, index=False)


def load_current_weight_from_csv(position_file: Path | None, ticker: str, portfolio_value: float, last_price: float) -> tuple[float, float, float]:
    if position_file is None:
        return 0.0, portfolio_value, 0.0

    ensure_position_csv(position_file, ticker)

    df = pd.read_csv(position_file)
    if df.empty:
        raise ValueError(f"Position CSV is empty: {position_file}")

    normalized = df.rename(columns={c: c.strip() for c in df.columns})
    normalized.columns = [str(c).strip() for c in normalized.columns]

    stored_portfolio_value = portfolio_value
    for value_name in ["PortfolioValue", "AccountValue", "Portfolio", "TotalValue", "NetLiquidationValue"]:
        if value_name in normalized.columns:
            vals = pd.to_numeric(normalized[value_name], errors="coerce")
            if vals.notna().any():
                stored_portfolio_value = float(vals.dropna().iloc[-1])
                break

    stored_entry_price = 0.0
    for price_name in ["EntryPrice", "AvgEntryPrice", "CostBasis", "PositionEntryPrice"]:
        if price_name in normalized.columns:
            vals = pd.to_numeric(normalized[price_name], errors="coerce")
            if vals.notna().any():
                stored_entry_price = float(vals.dropna().iloc[-1])
                break

    ticker_matches = [
        "Ticker",
        "Symbol",
        "Asset",
        "Instrument",
    ]
    for col in ticker_matches:
        if col in normalized.columns:
            mask = normalized[col].astype(str).str.lower().eq(ticker.lower())
            if mask.any():
                row = normalized.loc[mask].iloc[0]
                for weight_name in ["CurrentWeight", "Weight", "PositionWeight", "TargetWeight"]:
                    if weight_name in row.index and pd.notna(row[weight_name]):
                        return float(row[weight_name]), stored_portfolio_value, stored_entry_price
                for shares_name in ["Shares", "Qty", "Quantity", "PositionShares"]:
                    if shares_name in row.index and pd.notna(row[shares_name]):
                        shares = float(row[shares_name])
                        return shares * last_price / max(stored_portfolio_value, 1e-9), stored_portfolio_value, stored_entry_price
                for value_name in ["PositionValue", "Value", "Exposure"]:
                    if value_name in row.index and pd.notna(row[value_name]):
                        value = float(row[value_name])
                        return value / max(stored_portfolio_value, 1e-9), stored_portfolio_value, stored_entry_price

    for weight_name in ["CurrentWeight", "Weight", "PositionWeight", "TargetWeight"]:
        if weight_name in normalized.columns:
            vals = pd.to_numeric(normalized[weight_name], errors="coerce")
            if vals.notna().any():
                return float(vals.dropna().iloc[-1]), stored_portfolio_value, stored_entry_price

    for shares_name in ["Shares", "Qty", "Quantity", "PositionShares"]:
        if shares_name in normalized.columns:
            vals = pd.to_numeric(normalized[shares_name], errors="coerce")
            if vals.notna().any():
                shares = float(vals.dropna().iloc[-1])
                return shares * last_price / max(stored_portfolio_value, 1e-9), stored_portfolio_value, stored_entry_price

    for value_name in ["PositionValue", "Value", "Exposure"]:
        if value_name in normalized.columns:
            vals = pd.to_numeric(normalized[value_name], errors="coerce")
            if vals.notna().any():
                value = float(vals.dropna().iloc[-1])
                return value / max(stored_portfolio_value, 1e-9), stored_portfolio_value, stored_entry_price

    numeric = pd.to_numeric(normalized.iloc[:, 0], errors="coerce")
    if numeric.notna().any():
        return float(numeric.dropna().iloc[-1]), stored_portfolio_value, stored_entry_price

    raise ValueError(f"Could not find a usable weight or position value in CSV: {position_file}")


def action_for_today(config: DailyCheckConfig, signal: pd.Series, last_price: float) -> dict[str, float | str]:
    target_weight = float(signal.iloc[-1])
    current_weight = float(config.current_weight)
    delta_weight = target_weight - current_weight

    if abs(delta_weight) < 1e-9:
        action = "HOLD"
        trade_value = 0.0
        shares = 0.0
        entry_price = float(config.entry_price) if config.entry_price > 0 else (last_price if target_weight > 0 else 0.0)
    elif delta_weight > 0:
        action = "BUY"
        trade_value = (delta_weight * config.portfolio_value)
        shares = trade_value / last_price
        entry_price = last_price
    else:
        action = "SELL"
        trade_value = (abs(delta_weight) * config.portfolio_value)
        shares = trade_value / last_price
        entry_price = 0.0

    return {
        "Date": str(signal.index[-1].date()),
        "Ticker": config.ticker.upper(),
        "Close": last_price,
        "CurrentWeight": current_weight,
        "PortfolioValue": float(config.portfolio_value),
        "EntryPrice": float(entry_price),
        "TargetWeight": target_weight,
        "Action": action,
        "DeltaWeight": delta_weight,
        "TradeValue": trade_value,
        "TradeShares": shares,
    }


def should_send_telegram_notification(decision: dict[str, float | str]) -> bool:
    action = str(decision.get("Action", "HOLD")).upper()
    return action in {"BUY", "SELL"}


def update_position_csv(position_file: Path, ticker: str, decision: dict[str, float | str]) -> None:
    position_file.parent.mkdir(parents=True, exist_ok=True)

    if position_file.exists():
        try:
            df = pd.read_csv(position_file)
        except pd.errors.EmptyDataError:
            df = pd.DataFrame()
    else:
        df = pd.DataFrame()

    required_columns = ["Ticker", "CurrentWeight", "PortfolioValue", "EntryPrice", "TargetWeight", "Action", "TradeValue", "TradeShares", "Date", "LastUpdated"]
    if df.empty:
        df = pd.DataFrame(columns=required_columns)

    normalized = df.rename(columns={c: str(c).strip() for c in df.columns})
    normalized.columns = [str(c).strip() for c in normalized.columns]

    for col in required_columns:
        if col not in normalized.columns:
            normalized[col] = np.nan

    if "Ticker" not in normalized.columns:
        normalized["Ticker"] = ""

    numeric_cols = ["CurrentWeight", "PortfolioValue", "EntryPrice", "TargetWeight", "TradeValue", "TradeShares"]
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce").astype(float)

    for col in ["Action", "Date", "LastUpdated"]:
        normalized[col] = normalized[col].astype(object)

    row_mask = normalized["Ticker"].astype(str).str.upper().eq(ticker.upper())
    row = {
        "Ticker": ticker.upper(),
        "CurrentWeight": float(decision["TargetWeight"]),
        "PortfolioValue": float(decision["PortfolioValue"]),
        "EntryPrice": float(decision["EntryPrice"]),
        "TargetWeight": float(decision["TargetWeight"]),
        "Action": decision["Action"],
        "TradeValue": float(decision["TradeValue"]),
        "TradeShares": float(decision["TradeShares"]),
        "Date": decision["Date"],
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if row_mask.any():
        for key, value in row.items():
            if key in numeric_cols:
                normalized.loc[row_mask, key] = float(value)
            else:
                normalized.loc[row_mask, key] = value
    else:
        normalized = pd.concat([normalized, pd.DataFrame([row])], ignore_index=True)

    normalized = normalized[required_columns]
    normalized.to_csv(position_file, index=False)


def append_daily_signal(output_path: Path, config: DailyCheckConfig, decision: dict[str, float | str], last_close: float, current_weight: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "Date": decision["Date"],
        "Ticker": config.ticker.upper(),
        "Close": float(last_close),
        "CurrentWeight": float(current_weight),
        "TargetWeight": float(decision["TargetWeight"]),
        "Action": decision["Action"],
        "PortfolioValue": float(config.portfolio_value),
        "EntryPrice": float(decision["EntryPrice"]),
        "TradeValue": float(decision["TradeValue"]),
        "TradeShares": float(decision["TradeShares"]),
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if output_path.exists():
        existing = pd.read_csv(output_path)
        append_df = pd.DataFrame([row])
        combined = pd.concat([existing, append_df], ignore_index=True)
        combined.to_csv(output_path, index=False)
        return

    pd.DataFrame([row]).to_csv(output_path, index=False)


def parse_args() -> DailyCheckConfig:
    parser = argparse.ArgumentParser(description="Daily post-close signal check for the equity trend strategy.")
    parser.add_argument("--ticker", default="SPY", help="Ticker to monitor, e.g. SPY, QQQ, NVDA.")
    parser.add_argument("--start", default="2004-01-01", help="Start date for the data window.")
    parser.add_argument("--sma-window", type=int, default=200, help="Trend moving average window.")
    parser.add_argument("--momentum-window", type=int, default=63, help="Momentum lookback window.")
    parser.add_argument("--vol-window", type=int, default=20, help="Realized volatility lookback window.")
    parser.add_argument("--target-vol", type=float, default=0.12, help="Annualized volatility target.")
    parser.add_argument("--max-leverage", type=float, default=1.0, help="Maximum gross exposure.")
    parser.add_argument("--current-weight", type=float, default=0.0, help="Fallback current portfolio weight in this ticker when no position CSV is provided.")
    parser.add_argument("--portfolio-value", type=float, default=10_000.0, help="Portfolio value used to size the trade.")
    parser.add_argument("--outdir", type=Path, default=MAIN_DIR / "outputs", help="Directory for output files.")
    parser.add_argument("--logdir", type=Path, default=MAIN_DIR / "log", help="Directory for monthly log files.")
    parser.add_argument("--position-file", type=Path, default=MAIN_DIR / "positions.csv", help="CSV file containing the current portfolio position for the ticker.")
    args = parser.parse_args()

    return DailyCheckConfig(
        ticker=args.ticker.upper(),
        start=args.start,
        sma_window=args.sma_window,
        momentum_window=args.momentum_window,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        current_weight=args.current_weight,
        portfolio_value=args.portfolio_value,
        outdir=args.outdir,
        logdir=args.logdir,
        position_file=args.position_file,
    )


def main() -> None:
    config = parse_args()
    log_path = monthly_log_path(config.logdir)

    if config.position_file is not None:
        ensure_position_csv(config.position_file, config.ticker)

    prices = download_prices(config)
    signal = compute_signal(config, prices)
    last_close = float(signal["Close"].iloc[-1])

    current_weight, stored_portfolio_value, stored_entry_price = load_current_weight_from_csv(config.position_file, config.ticker, config.portfolio_value, last_close)
    effective_portfolio_value = stored_portfolio_value if stored_portfolio_value > 0 else config.portfolio_value
    config = DailyCheckConfig(
        ticker=config.ticker,
        start=config.start,
        sma_window=config.sma_window,
        momentum_window=config.momentum_window,
        vol_window=config.vol_window,
        target_vol=config.target_vol,
        max_leverage=config.max_leverage,
        current_weight=current_weight,
        portfolio_value=effective_portfolio_value,
        entry_price=stored_entry_price,
        outdir=config.outdir,
        logdir=config.logdir,
        position_file=config.position_file,
    )

    decision = action_for_today(config, signal["TargetWeight"], last_close)

    write_log(f"Post-close daily check for {decision['Ticker']} on {decision['Date']}", config.logdir)
    write_log(f"Current weight: {decision['CurrentWeight']:.2%}", config.logdir)
    write_log(f"Target weight:  {decision['TargetWeight']:.2%}", config.logdir)
    write_log(f"Action:         {decision['Action']}", config.logdir)
    write_log(f"Close:          ${last_close:.2f}", config.logdir)
    write_log(f"Trade value:    ${float(decision['TradeValue']):,.2f}", config.logdir)
    write_log(f"Trade shares:   {float(decision['TradeShares']):,.2f}", config.logdir)

    config.outdir.mkdir(parents=True, exist_ok=True)
    signal_path = config.outdir / "daily_signal.csv"
    append_daily_signal(signal_path, config, decision, last_close, current_weight)
    update_position_csv(config.position_file, config.ticker, decision)
    write_log(f"Appended daily signal row: {signal_path}", config.logdir)
    write_log(f"Updated position file: {config.position_file}", config.logdir)

    if should_send_telegram_notification(decision):
        try:
            asyncio.run(tg.send_to_channel(
                strategy_signal=decision,
                portfolio_path=str(config.position_file or Path("positions.csv")),
            ))
            write_log(f"Telegram notification sent for {decision['Ticker']}", config.logdir)
        except Exception as exc:
            write_log(f"Telegram notification failed: {exc}", config.logdir)
    else:
        write_log(f"No position change for {decision['Ticker']}; skipping Telegram notification.", config.logdir)

    # Add a single separator only after the full run has completed.
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")


if __name__ == "__main__":
    main()
