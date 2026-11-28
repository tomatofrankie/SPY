#!/usr/bin/env python3
"""
Daily equity/ETF backtest with realistic guardrails.

Default instrument: SPY, because it is highly liquid, diversified, and has a
long clean daily history. The strategy is long/cash and uses only information
known at the prior close:

1. Trade only when close > 200-day SMA.
2. Require positive 63-day momentum.
3. Volatility-target the position using trailing 20-day realized volatility.
4. Apply transaction costs to daily turnover.

This is research code, not investment advice.
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


TRADING_DAYS = 252


@dataclass(frozen=True)
class BacktestConfig:
    ticker: str = "SPY"
    start: str = "2004-01-01"
    end: str | None = None
    initial_capital: float = 100_000.0
    sma_window: int = 200
    momentum_window: int = 63
    vol_window: int = 20
    target_vol: float = 0.12
    max_leverage: float = 1.0
    transaction_cost_bps: float = 1.0
    outdir: Path = Path("outputs")
    make_chart: bool = False
    tag: str = ""


def download_prices(config: BacktestConfig) -> pd.DataFrame:
    data = yf.download(
        config.ticker,
        start=config.start,
        end=config.end,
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


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    running_peak = equity.cummax()
    drawdown = equity / running_peak - 1.0
    trough = drawdown.idxmin()
    peak = equity.loc[:trough].idxmax()
    return float(drawdown.loc[trough]), peak, trough


def performance_stats(returns: pd.Series, equity: pd.Series) -> dict[str, float | str]:
    returns = returns.dropna()
    years = len(returns) / TRADING_DAYS
    total_return = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0
    ann_vol = returns.std() * np.sqrt(TRADING_DAYS)
    sharpe = returns.mean() / returns.std() * np.sqrt(TRADING_DAYS) if returns.std() else np.nan
    downside = returns[returns < 0].std() * np.sqrt(TRADING_DAYS)
    sortino = returns.mean() * TRADING_DAYS / downside if downside else np.nan
    mdd, peak, trough = max_drawdown(equity)
    calmar = cagr / abs(mdd) if mdd else np.nan

    return {
        "Start": str(equity.index[0].date()),
        "End": str(equity.index[-1].date()),
        "Total Return": total_return,
        "CAGR": cagr,
        "Annual Volatility": ann_vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "Max Drawdown": mdd,
        "Max DD Peak": str(peak.date()),
        "Max DD Trough": str(trough.date()),
        "Calmar": calmar,
    }


def run_backtest(config: BacktestConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    prices = download_prices(config)
    close = prices["Close"]
    daily_returns = close.pct_change()

    sma = close.rolling(config.sma_window).mean()
    momentum = close.pct_change(config.momentum_window)
    realized_vol = daily_returns.rolling(config.vol_window).std() * np.sqrt(TRADING_DAYS)

    trend_on = (close > sma) & (momentum > 0)
    raw_weight = config.target_vol / realized_vol
    weight_at_close = raw_weight.clip(lower=0.0, upper=config.max_leverage).where(trend_on, 0.0)

    # Signal is measured at today's close and earns tomorrow's close-to-close return.
    position = weight_at_close.shift(1).fillna(0.0)
    turnover = position.diff().abs().fillna(position.abs())
    cost = turnover * (config.transaction_cost_bps / 10_000.0)

    strategy_returns = position * daily_returns.fillna(0.0) - cost
    buy_hold_returns = daily_returns.fillna(0.0)

    result = prices.copy()
    result["SMA"] = sma
    result["Momentum"] = momentum
    result["RealizedVol"] = realized_vol
    result["TargetWeight"] = weight_at_close
    result["Position"] = position
    result["Turnover"] = turnover
    result["StrategyReturn"] = strategy_returns
    result["BuyHoldReturn"] = buy_hold_returns
    result["StrategyEquity"] = config.initial_capital * (1.0 + strategy_returns).cumprod()
    result["BuyHoldEquity"] = config.initial_capital * (1.0 + buy_hold_returns).cumprod()

    valid = result.dropna(subset=["SMA", "Momentum", "RealizedVol"]).copy()
    stats = pd.DataFrame(
        {
            "Strategy": performance_stats(valid["StrategyReturn"], valid["StrategyEquity"]),
            "BuyHold": performance_stats(valid["BuyHoldReturn"], valid["BuyHoldEquity"]),
        }
    )
    return valid, stats


def save_outputs(result: pd.DataFrame, stats: pd.DataFrame, config: BacktestConfig) -> None:
    config.outdir.mkdir(parents=True, exist_ok=True)
    slug = config.ticker.upper().replace("/", "_").replace("-", "_")
    if config.tag:
        safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in config.tag)
        slug = f"{slug}_{safe_tag}"

    result_path = config.outdir / f"{slug}_backtest_daily.csv"
    stats_path = config.outdir / f"{slug}_backtest_stats.csv"
    result.to_csv(result_path, index_label="Date")
    stats.to_csv(stats_path)

    if config.make_chart:
        os.environ.setdefault("MPLCONFIGDIR", str((config.outdir / "matplotlib-cache").resolve()))
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        chart_path = config.outdir / f"{slug}_equity_curve.png"
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
        axes[0].plot(result.index, result["StrategyEquity"], label="Strategy", linewidth=1.8)
        axes[0].plot(result.index, result["BuyHoldEquity"], label="Buy & Hold", linewidth=1.3, alpha=0.75)
        axes[0].set_title(f"{config.ticker.upper()} Strategy vs Buy & Hold")
        axes[0].set_ylabel("Equity ($)")
        axes[0].grid(True, alpha=0.25)
        axes[0].legend()

        drawdown = result["StrategyEquity"] / result["StrategyEquity"].cummax() - 1.0
        axes[1].fill_between(result.index, drawdown, 0, color="#b23a48", alpha=0.35)
        axes[1].set_ylabel("Drawdown")
        axes[1].grid(True, alpha=0.25)

        axes[2].plot(result.index, result["Position"], color="#26547c", linewidth=1.2)
        axes[2].set_ylabel("Position")
        axes[2].set_xlabel("Date")
        axes[2].grid(True, alpha=0.25)

        fig.tight_layout()
        fig.savefig(chart_path, dpi=160)
        plt.close(fig)
        print(f"Saved chart:          {chart_path}")

    print(f"Saved daily backtest: {result_path}")
    print(f"Saved stats:          {stats_path}")


def parse_args() -> BacktestConfig:
    parser = argparse.ArgumentParser(description="Backtest a daily equity trend/momentum strategy.")
    parser.add_argument("--ticker", default="SPY", help="Ticker to backtest, e.g. SPY, QQQ, NVDA, AAPL.")
    parser.add_argument("--start", default="2004-01-01", help="Start date, YYYY-MM-DD.")
    parser.add_argument("--end", default=None, help="End date, YYYY-MM-DD. Defaults to latest available.")
    parser.add_argument("--sma-window", type=int, default=200, help="Trend moving average window.")
    parser.add_argument("--momentum-window", type=int, default=52, help="Momentum lookback window.")
    parser.add_argument("--vol-window", type=int, default=20, help="Realized volatility lookback window.")
    parser.add_argument("--target-vol", type=float, default=0.24, help="Annualized volatility target, e.g. 0.12.")
    parser.add_argument("--max-leverage", type=float, default=2.0, help="Maximum gross exposure.")
    parser.add_argument("--cost-bps", type=float, default=1.0, help="One-way transaction cost in basis points.")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Directory for CSV and chart outputs.")
    parser.add_argument("--tag", default="", help="Optional suffix for output filenames.")
    parser.add_argument("--chart", default=True, action="store_true", help="Also generate a PNG chart with Matplotlib.")
    args = parser.parse_args()

    return BacktestConfig(
        ticker=args.ticker.upper(),
        start=args.start,
        end=args.end,
        sma_window=args.sma_window,
        momentum_window=args.momentum_window,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        transaction_cost_bps=args.cost_bps,
        outdir=args.outdir,
        make_chart=args.chart,
        tag=args.tag,
    )


def main() -> None:
    config = parse_args()
    result, stats = run_backtest(config)
    print(stats.map(lambda x: f"{x:.2%}" if isinstance(x, float) and abs(x) < 2 else x))
    save_outputs(result, stats, config)


if __name__ == "__main__":
    main()
