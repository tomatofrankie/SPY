# Post-Close Daily Action Check (Unified Dual-Regime + CVERI)

#!/usr/bin/env python3"""
# Post-close daily action check (16:05 ET) for the Unified Dual-Regime
# (Asymmetric 200D/50D Vol-Targeted Trend + 5-Factor CVERI Capitulation Rebound
# + 15-Day Post-CVERI Bridge) strategy.

# Run this after the market close (typically around 16:05 ET) to decide what
# position action to take and send Telegram notifications via tg.send_to_channel."""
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
    vix_ticker: str = "^VIX"
    start: str = "2004-01-01"
    # 1. Asymmetric 200D/50D Trend + Inverse-Volatility Core
    bear_sma_window: int = 200
    bull_sma_window: int = 50
    sma_buffer_pct: float = 0.005
    vol_window: int = 20
    target_vol: float = 0.24
    max_leverage: float = 1.25
    rebalance_deadband: float = 0.05
    # 2. 5-Factor CVERI & Systemic Crash Circuit-Breaker
    z_window: int = 20
    rsi_window: int = 3
    vol_ma_window: int = 20
    vix_ma_window: int = 10
    cveri_threshold: float = 70.0
    min_down_streak: int = 4
    max_vix_ceiling: float = 45.0
    # 3. Tactical Hold, Post-CVERI Bridge & ATR Stop-Loss
    max_rebound_hold_days: int = 5
    bridge_duration_days: int = 15
    bridge_weight: float = 0.85
    bull_cveri_floor_weight: float = 1.25
    bear_cveri_rebound_weight: float = 0.98
    atr_window: int = 14
    atr_stop_mult: float = 2.5
    mean_reversion_z: float = 0.0
    limit_buffer_pct: float = 0.0005
    # 4. Portfolio & File Paths
    current_weight: float = 0.0
    portfolio_value: float = 10_000.0
    entry_price: float = 0.0
    outdir: Path = MAIN_DIR / "outputs"
    logdir: Path = MAIN_DIR / "log"
    position_file: Path | None = MAIN_DIR / "positions.csv"

def monthly_log_path(logdir: Path) -> Path:
    logdir.mkdir(parents=True, exist_ok=True)
    month = datetime.now().strftime("%Y-%m")
    return logdir / f"daily_check_{month}.log"

def write_log(message: str, logdir: Path) -> None:
    path = monthly_log_path(logdir)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"[{timestamp}] {message}\n")

def _extract_ohlcv(data: pd.DataFrame, label: str) -> pd.DataFrame:
    if data.empty:
        raise RuntimeError(f"No price data downloaded for {label}.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [col for col in needed if col not in data.columns]
    if missing:
        raise RuntimeError(f"Downloaded data for {label} is missing columns: {missing}")
    return data.loc[:, needed].dropna()

def download_prices_and_vix(config: DailyCheckConfig) -> pd.DataFrame:
    eq_raw = yf.download(
        config.ticker,
        start=config.start,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    prices = _extract_ohlcv(eq_raw, config.ticker)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)

    vix_raw = yf.download(
        config.vix_ticker,
        start=config.start,
        auto_adjust=False,
        progress=False,
        threads=False,
    )
    if vix_raw.empty:
        raise RuntimeError(f"No volatility data downloaded for {config.vix_ticker}.")
    if isinstance(vix_raw.columns, pd.MultiIndex):
        vix_raw.columns = vix_raw.columns.get_level_values(0)

    vix_close = vix_raw["Close"].rename("VIX")
    vix_close.index = pd.to_datetime(vix_close.index).tz_localize(None)

    merged = prices.join(vix_close, how="left")
    merged["VIX"] = merged["VIX"].ffill().fillna(18.0)
    return merged

def _compute_rsi(series: pd.Series, period: int) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)

def _compute_atr(df: pd.DataFrame, period: int) -> pd.Series:
    prev_close = df["Close"].shift(1)
    tr = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean().bfill()

def compute_signal(config: DailyCheckConfig, prices: pd.DataFrame) -> pd.DataFrame:
    df = prices.copy()
    close = df["Close"]
    daily_ret = close.pct_change().fillna(0.0)

    # 1. Trend SMAs & 20D Annualized Realized Volatility
    sma200 = close.rolling(config.bear_sma_window).mean()
    sma50 = close.rolling(config.bull_sma_window).mean()
    realized_vol = daily_ret.rolling(config.vol_window).std(ddof=1) * np.sqrt(TRADING_DAYS)

    raw_vol_wt = (config.target_vol / realized_vol.replace(0.0, np.nan)).fillna(0.0)
    vol_target_wt = raw_vol_wt.clip(lower=0.0, upper=config.max_leverage)

    # 2. 5-Factor CVERI Components (0 - 100)
    is_down = (close < close.shift(1)).to_numpy()
    streak_arr = np.zeros(len(df), dtype=int)
    for i in range(1, len(df)):
        streak_arr[i] = streak_arr[i - 1] + 1 if is_down[i] else 0
    comp_streak = np.clip((streak_arr / 7.0) * 25.0, 0.0, 25.0)

    z_mean = close.rolling(config.z_window).mean()
    z_std = close.rolling(config.z_window).std(ddof=1).replace(0.0, np.nan)
    z_score = ((close - z_mean) / z_std).fillna(0.0)
    comp_z = np.clip((-z_score / 2.5) * 25.0, 0.0, 25.0)

    rsi3 = _compute_rsi(close, config.rsi_window)
    comp_rsi = np.clip(((40.0 - rsi3) / 30.0) * 20.0, 0.0, 20.0)

    vol_clean = df["Volume"].where(df["Volume"] > 0, np.nan)
    vol_avg = vol_clean.rolling(config.vol_ma_window, min_periods=5).mean()
    rel_vol = (vol_clean / vol_avg).fillna(1.0)
    down_rel_vol = np.where(is_down, rel_vol, 1.0)
    comp_vol = np.clip(((down_rel_vol - 1.0) / 0.6) * 15.0, 0.0, 15.0)

    vix = df["VIX"]
    vix_ma = vix.rolling(config.vix_ma_window, min_periods=3).mean().bfill()
    vix_ratio = (vix / vix_ma.replace(0.0, np.nan)).fillna(1.0)
    vix_lvl_pts = np.clip(((vix - 20.0) / 15.0) * 7.5, 0.0, 7.5)
    vix_spk_pts = np.clip(((vix_ratio - 1.05) / 0.35) * 7.5, 0.0, 7.5)
    comp_vix = vix_lvl_pts + vix_spk_pts

    cveri_score = comp_streak + comp_z + comp_rsi + comp_vol + comp_vix
    cveri_signal = (
        (cveri_score >= config.cveri_threshold)
        & (streak_arr >= config.min_down_streak)
        & (vix <= config.max_vix_ceiling)
    )

    atr14 = _compute_atr(df, config.atr_window)

    # 3. Deterministic State Machine Reconstruction (Matches Pine Script 1-to-1)
    n = len(df)
    close_arr = close.to_numpy()
    low_arr = df["Low"].to_numpy()
    sma200_arr = sma200.to_numpy()
    sma50_arr = sma50.to_numpy()
    vol_wt_arr = vol_target_wt.to_numpy()
    z_arr = z_score.to_numpy()
    vix_arr = vix.to_numpy()
    atr_arr = atr14.to_numpy()
    sig_arr = cveri_signal.to_numpy()

    bull_regime = True
    tac_active = False
    tac_days_held = 0
    tac_is_bear = False
    tac_stop_px = np.nan
    bridge_rem = 0
    active_regime = "OFF-TREND CASH"
    target_weight = 0.0

    out_regime = [""] * n
    out_weight = np.zeros(n, dtype=float)
    out_stop = np.full(n, np.nan, dtype=float)
    out_reason = [""] * n

    for i in range(n):
        c = close_arr[i]
        lo = low_arr[i]
        s200 = sma200_arr[i]
        s50 = sma50_arr[i]
        v_wt = vol_wt_arr[i]
        z = z_arr[i]
        vx = vix_arr[i]
        atr = atr_arr[i]

        # Update Asymmetric 200D/50D Trend Gate
        if not np.isnan(s200) and not np.isnan(s50):
            if bull_regime:
                if c < s200 * (1.0 - config.sma_buffer_pct):
                    bull_regime = False
            else:
                if c > s50 * (1.0 + config.sma_buffer_pct):
                    bull_regime = True

        prev_regime = active_regime
        prev_weight = target_weight
        stop_triggered = False
        new_rebound = False
        exit_note = ""

        # A. Evaluate Tactical CVERI Exits
        if tac_active:
            tac_days_held += 1
            if tac_is_bear and (lo <= tac_stop_px):
                stop_triggered = True
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = 0
                exit_note = "Bear ATR Catastrophe Stop-Loss hit"
            elif (tac_days_held >= 1) and (z >= config.mean_reversion_z):
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = config.bridge_duration_days if vx <= config.max_vix_ceiling else 0
                exit_note = "Mean-reversion target reached (Z-Score >= 0)"
            elif tac_days_held >= config.max_rebound_hold_days:
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = config.bridge_duration_days if vx <= config.max_vix_ceiling else 0
                exit_note = f"{config.max_rebound_hold_days}-day tactical rebound hold completed"

        # B. Evaluate Tactical CVERI Entries
        if (not tac_active) and (not stop_triggered) and sig_arr[i]:
            tac_active = True
            tac_days_held = 0
            tac_is_bear = not bull_regime
            tac_stop_px = c - (config.atr_stop_mult * atr)
            bridge_rem = 0
            new_rebound = True

        # C. Resolve Active Regime & Target Portfolio Exposure
        if stop_triggered:
            active_regime = "OFF-TREND CASH (STOP)"
            target_weight = 0.0
        elif tac_active:
            if bull_regime:
                active_regime = "TREND + CVERI BOOST"
                target_weight = min(config.max_leverage, max(v_wt, config.bull_cveri_floor_weight))
            else:
                active_regime = "BEAR + CVERI REBOUND"
                target_weight = min(config.max_leverage, config.bear_cveri_rebound_weight)
        elif bull_regime:
            bridge_rem = 0
            active_regime = "VOL-TARGETED TREND"
            if (prev_regime == "VOL-TARGETED TREND") and (abs(v_wt - prev_weight) < config.rebalance_deadband):
                target_weight = prev_weight
            else:
                target_weight = v_wt
        elif (bridge_rem > 0) and (vx <= config.max_vix_ceiling):
            active_regime = "POST-CVERI BRIDGE"
            target_weight = min(config.max_leverage, config.bridge_weight)
            bridge_rem -= 1
        else:
            bridge_rem = 0
            active_regime = "OFF-TREND CASH"
            target_weight = 0.0

        # Active protective stop-loss level:
        # - During BEAR + CVERI REBOUND: resting 2.5 * ATR(14) catastrophe stop price
        # - During VOL-TARGETED TREND: structural bear-exit threshold (200D SMA * (1 - 0.5%))
        # - During POST-CVERI BRIDGE: 2.5 * ATR(14) trailing protective stop floor
        if tac_active and tac_is_bear and not np.isnan(tac_stop_px):
            active_stop_px = float(tac_stop_px)
        elif active_regime == "VOL-TARGETED TREND" and not np.isnan(s200):
            active_stop_px = float(s200 * (1.0 - config.sma_buffer_pct))
        elif active_regime == "POST-CVERI BRIDGE" and not np.isnan(atr):
            active_stop_px = float(c - (config.atr_stop_mult * atr))
        else:
            active_stop_px = np.nan

        # Build human-readable reason for today's state
        if new_rebound:
            reason = (
                f"CVERI capitulation triggered (Score {cveri_score.iloc[i]:.1f}, "
                f"{streak_arr[i]} down days, VIX {vx:.1f})"
            )
        elif exit_note:
            reason = f"{exit_note} -> transitioning to {active_regime}"
        elif active_regime != prev_regime:
            reason = f"Regime shifted from {prev_regime} to {active_regime}"
        elif abs(target_weight - prev_weight) >= 1e-6:
            reason = f"20D Realized Vol shifted to {realized_vol.iloc[i]:.1%}, adjusting target weight"
        else:
            reason = f"Remaining in {active_regime} at {target_weight:.1%} exposure"

        out_regime[i] = active_regime
        out_weight[i] = round(float(target_weight), 6)
        out_stop[i] = active_stop_px
        out_reason[i] = reason

    df["SMA200"] = sma200
    df["SMA50"] = sma50
    df["ATR14"] = atr14
    df["RealizedVol"] = realized_vol
    df["DownStreak"] = streak_arr
    df["ZScore"] = z_score
    df["RSI3"] = rsi3
    df["CVERIScore"] = cveri_score
    df["CVERISignal"] = sig_arr
    df["ActiveRegime"] = out_regime
    df["TargetWeight"] = out_weight
    df["CatastropheStop"] = out_stop
    df["Reason"] = out_reason
    df["Position"] = df["TargetWeight"].shift(1).fillna(0.0)
    return df

def _write_default_position_csv(
    position_file: Path,
    ticker: str,
    portfolio_value: float = 10_000.0,
    current_weight: float = 0.0,
) -> pd.DataFrame:
    default_df = pd.DataFrame(
        [{
            "Ticker": ticker.upper(),
            "CurrentWeight": float(current_weight),
            "PortfolioValue": float(portfolio_value),
            "EntryPrice": 0.0,
            "StopLoss": 0.0,
            "TargetWeight": 0.0,
            "Action": "HOLD",
            "TradeValue": 0.0,
            "TradeShares": 0.0,
            "Date": datetime.now().strftime("%Y-%m-%d"),
            "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }]
    )
    default_df.to_csv(position_file, index=False)
    return default_df

def ensure_position_csv(
    position_file: Path,
    ticker: str,
    portfolio_value: float = 10_000.0,
    current_weight: float = 0.0,
) -> None:
    if position_file is None:
        return

    position_file.parent.mkdir(parents=True, exist_ok=True)
    if not position_file.exists() or position_file.stat().st_size == 0:
        _write_default_position_csv(position_file, ticker, portfolio_value, current_weight)
        return

    try:
        existing = pd.read_csv(position_file)
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        _write_default_position_csv(position_file, ticker, portfolio_value, current_weight)
        return

    if existing.empty:
        _write_default_position_csv(position_file, ticker, portfolio_value, current_weight)

def load_current_weight_from_csv(
    position_file: Path | None,
    ticker: str,
    portfolio_value: float,
    last_price: float,
    fallback_weight: float = 0.0,
) -> tuple[float, float, float]:
    if position_file is None:
        return fallback_weight, portfolio_value, 0.0

    ensure_position_csv(position_file, ticker, portfolio_value, fallback_weight)

    try:
        df = pd.read_csv(position_file)
    except pd.errors.EmptyDataError:
        df = _write_default_position_csv(position_file, ticker, portfolio_value, fallback_weight)

    if df.empty:
        df = _write_default_position_csv(position_file, ticker, portfolio_value, fallback_weight)

    normalized = df.rename(columns={c: str(c).strip() for c in df.columns})
    normalized.columns = [str(c).strip() for c in normalized.columns]

    stored_portfolio_value = portfolio_value
    for value_name in ["PortfolioValue", "AccountValue", "Portfolio", "TotalValue", "NetLiquidationValue"]:
        if value_name in normalized.columns:
            vals = pd.to_numeric(normalized[value_name], errors="coerce")
            if vals.notna().any() and float(vals.dropna().iloc[-1]) > 0:
                stored_portfolio_value = float(vals.dropna().iloc[-1])
                break

    stored_entry_price = 0.0
    for price_name in ["EntryPrice", "AvgEntryPrice", "CostBasis", "PositionEntryPrice"]:
        if price_name in normalized.columns:
            vals = pd.to_numeric(normalized[price_name], errors="coerce")
            if vals.notna().any():
                stored_entry_price = float(vals.dropna().iloc[-1])
                break

    for col in ["Ticker", "Symbol", "Asset", "Instrument"]:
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

    numeric = pd.to_numeric(normalized.iloc[:, 0], errors="coerce")
    if numeric.notna().any():
        return float(numeric.dropna().iloc[-1]), stored_portfolio_value, stored_entry_price

    return fallback_weight, stored_portfolio_value, stored_entry_price

def action_for_today(config: DailyCheckConfig, signal_df: pd.DataFrame, last_price: float) -> dict[str, float | str]:
    latest = signal_df.iloc[-1]
    target_weight = float(latest["TargetWeight"])
    current_weight = float(config.current_weight)
    delta_weight = target_weight - current_weight
    active_regime = str(latest["ActiveRegime"])
    cveri_score = float(latest["CVERIScore"])
    vix_val = float(latest["VIX"])
    realized_vol = float(latest["RealizedVol"]) if pd.notna(latest["RealizedVol"]) else 0.0
    stop_price = round(float(latest["CatastropheStop"]), 2) if (target_weight > 0.0 and pd.notna(latest["CatastropheStop"])) else 0.0
    stop_distance_pct = round(((stop_price / last_price) - 1.0) * 100.0, 2) if (stop_price > 0.0 and last_price > 0.0) else 0.0
    reason_txt = str(latest["Reason"])

    stop_summary = (
        f"${stop_price:.2f} ({stop_distance_pct:+.2f}%)"
        if stop_price > 0.0
        else "None (100% Cash)"
    )

    # Avoid tiny micro-trades if actual live CurrentWeight is already within deadband of TargetWeight
    # (except when moving to 0% cash or initiating from 0%)
    is_meaningful_change = (
        (target_weight <= 0.0 and current_weight > 1e-6)
        or (current_weight <= 1e-6 and target_weight > 0.0)
        or (abs(delta_weight) >= config.rebalance_deadband - 1e-9)
    )

    if not is_meaningful_change or abs(delta_weight) < 1e-6:
        action = "HOLD"
        trade_value = 0.0
        shares = 0.0
        ext_limit = last_price
        entry_price = float(config.entry_price) if config.entry_price > 0 else (last_price if target_weight > 0 else 0.0)
        instruction = (
            f"HOLD {target_weight:.1%} ({active_regime}); no order needed today. "
            f"Stop Loss: {stop_summary}"
        )
    elif delta_weight > 0:
        action = "BUY"
        trade_value = delta_weight * config.portfolio_value
        shares = trade_value / last_price
        ext_limit = last_price * (1.0 + config.limit_buffer_pct)
        entry_price = last_price
        instruction = (
            f"BUY {shares:,.2f} shares (${trade_value:,.2f}) via EXT Limit <= ${ext_limit:.2f} "
            f"to reach {target_weight:.1%} exposure | Stop Loss: {stop_summary}"
        )
    else:
        action = "SELL"
        trade_value = abs(delta_weight) * config.portfolio_value
        shares = trade_value / last_price
        ext_limit = last_price * (1.0 - config.limit_buffer_pct)
        entry_price = 0.0 if target_weight <= 0.0 else (float(config.entry_price) if config.entry_price > 0 else last_price)
        instruction = (
            f"SELL {shares:,.2f} shares (${trade_value:,.2f}) via EXT Limit >= ${ext_limit:.2f} "
            f"to reduce exposure to {target_weight:.1%} | Stop Loss: {stop_summary}"
        )

    return {
        "Date": str(signal_df.index[-1].date()),
        "Ticker": config.ticker.upper(),
        "Close": last_price,
        "CurrentWeight": current_weight,
        "PortfolioValue": float(config.portfolio_value),
        "EntryPrice": float(entry_price),
        "StopLoss": stop_price,
        "StopLossPct": stop_distance_pct,
        "StopLossSummary": stop_summary,
        "TargetWeight": target_weight,
        "Action": action,
        "DeltaWeight": delta_weight,
        "TradeValue": trade_value,
        "TradeShares": shares,
        "Regime": active_regime,
        "CVERIScore": round(cveri_score, 1),
        "VIX": round(vix_val, 2),
        "RealizedVol20D": round(realized_vol, 4),
        "ExtLimitPrice": round(ext_limit, 2),
        "CatastropheStop": stop_price,
        "Instruction": instruction,
        "Reason": reason_txt,
    }

def should_send_telegram_notification(decision: dict[str, float | str]) -> bool:
    action = str(decision.get("Action", "HOLD")).upper()
    return action in {"BUY", "SELL"}

def update_position_csv(position_file: Path, ticker: str, decision: dict[str, float | str]) -> None:
    position_file.parent.mkdir(parents=True, exist_ok=True)

    if position_file.exists() and position_file.stat().st_size > 0:
        try:
            df = pd.read_csv(position_file)
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            df = pd.DataFrame()
    else:
        df = pd.DataFrame()

    required_columns = [
        "Ticker",
        "CurrentWeight",
        "PortfolioValue",
        "EntryPrice",
        "StopLoss",
        "TargetWeight",
        "Action",
        "TradeValue",
        "TradeShares",
        "Date",
        "LastUpdated",
    ]
    if df.empty:
        df = pd.DataFrame(columns=required_columns)

    normalized = df.rename(columns={c: str(c).strip() for c in df.columns})
    normalized.columns = [str(c).strip() for c in normalized.columns]

    # Preserve any extra custom columns the user may have in positions.csv
    all_columns = list(normalized.columns)
    for col in required_columns:
        if col not in all_columns:
            normalized[col] = np.nan
            all_columns.append(col)

    numeric_cols = [
        "CurrentWeight",
        "PortfolioValue",
        "EntryPrice",
        "StopLoss",
        "TargetWeight",
        "TradeValue",
        "TradeShares",
    ]
    for col in numeric_cols:
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce").astype(float)

    for col in ["Action", "Date", "LastUpdated"]:
        normalized[col] = normalized[col].astype(object)

    # Keep CurrentWeight synced to TargetWeight when BUY/SELL executed; otherwise preserve CurrentWeight
    new_current_weight = (
        float(decision["TargetWeight"])
        if str(decision["Action"]).upper() in {"BUY", "SELL"}
        else float(decision["CurrentWeight"])
    )

    row_mask = normalized["Ticker"].astype(str).str.upper().eq(ticker.upper())
    row = {
        "Ticker": ticker.upper(),
        "CurrentWeight": new_current_weight,
        "PortfolioValue": float(decision["PortfolioValue"]),
        "EntryPrice": float(decision["EntryPrice"]),
        "StopLoss": float(decision["StopLoss"]),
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

    normalized = normalized[all_columns]
    normalized.to_csv(position_file, index=False)

def append_daily_signal(
    output_path: Path,
    config: DailyCheckConfig,
    decision: dict[str, float | str],
    last_close: float,
    current_weight: float,
) -> None:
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
        "StopLoss": float(decision["StopLoss"]),
        "StopLossPct": float(decision["StopLossPct"]),
        "TradeValue": float(decision["TradeValue"]),
        "TradeShares": float(decision["TradeShares"]),
        "Regime": decision["Regime"],
        "CVERIScore": decision["CVERIScore"],
        "VIX": decision["VIX"],
        "ExtLimitPrice": decision["ExtLimitPrice"],
        "CatastropheStop": decision["CatastropheStop"],
        "Reason": decision["Reason"],
        "LastUpdated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    if output_path.exists() and output_path.stat().st_size > 0:
        try:
            existing = pd.read_csv(output_path)
            append_df = pd.DataFrame([row])
            combined = pd.concat([existing, append_df], ignore_index=True)
            combined.to_csv(output_path, index=False)
            return
        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            pass

    pd.DataFrame([row]).to_csv(output_path, index=False)

def parse_args() -> DailyCheckConfig:
    parser = argparse.ArgumentParser(
        description="Daily 16:05 ET post-close signal check for Unified Dual-Regime + CVERI strategy."
    )
    parser.add_argument("--ticker", default="SPY", help="Ticker to monitor, e.g. SPY, QQQ.")
    parser.add_argument("--vix-ticker", default="^VIX", help="Volatility index ticker, default ^VIX.")
    parser.add_argument("--start", default="2004-01-01", help="Start date for historical indicator warm-up.")
    parser.add_argument("--bear-sma-window", type=int, default=200, help="Bear exit SMA window.")
    parser.add_argument("--bull-sma-window", type=int, default=50, help="Fast bull re-entry SMA window.")
    parser.add_argument("--vol-window", type=int, default=20, help="Realized volatility lookback window.")
    parser.add_argument("--target-vol", type=float, default=0.24, help="Annualized volatility target.")
    parser.add_argument("--max-leverage", type=float, default=1.25, help="Maximum gross exposure.")
    parser.add_argument("--deadband", type=float, default=0.05, help="Rebalance weight deadband.")
    parser.add_argument("--cveri-threshold", type=float, default=70.0, help="CVERI entry threshold (0-100).")
    parser.add_argument("--current-weight", type=float, default=0.0, help="Fallback weight if no position CSV.")
    parser.add_argument("--portfolio-value", type=float, default=10_000.0, help="Portfolio value for trade sizing.")
    parser.add_argument("--outdir", type=Path, default=MAIN_DIR / "outputs", help="Directory for output CSV files.")
    parser.add_argument("--logdir", type=Path, default=MAIN_DIR / "log", help="Directory for monthly log files.")
    parser.add_argument("--position-file", type=Path, default=MAIN_DIR / "positions.csv", help="Path to positions.csv.")
    args = parser.parse_args()

    return DailyCheckConfig(
        ticker=args.ticker.upper(),
        vix_ticker=args.vix_ticker,
        start=args.start,
        bear_sma_window=args.bear_sma_window,
        bull_sma_window=args.bull_sma_window,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        rebalance_deadband=args.deadband,
        cveri_threshold=args.cveri_threshold,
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
        ensure_position_csv(config.position_file, config.ticker, config.portfolio_value, config.current_weight)

    prices = download_prices_and_vix(config)
    signal_df = compute_signal(config, prices)
    last_close = float(signal_df["Close"].iloc[-1])

    current_weight, stored_portfolio_value, stored_entry_price = load_current_weight_from_csv(
        config.position_file, config.ticker, config.portfolio_value, last_close, config.current_weight
    )
    effective_portfolio_value = stored_portfolio_value if stored_portfolio_value > 0 else config.portfolio_value

    config = DailyCheckConfig(
        ticker=config.ticker,
        vix_ticker=config.vix_ticker,
        start=config.start,
        bear_sma_window=config.bear_sma_window,
        bull_sma_window=config.bull_sma_window,
        sma_buffer_pct=config.sma_buffer_pct,
        vol_window=config.vol_window,
        target_vol=config.target_vol,
        max_leverage=config.max_leverage,
        rebalance_deadband=config.rebalance_deadband,
        cveri_threshold=config.cveri_threshold,
        current_weight=current_weight,
        portfolio_value=effective_portfolio_value,
        entry_price=stored_entry_price,
        outdir=config.outdir,
        logdir=config.logdir,
        position_file=config.position_file,
    )

    decision = action_for_today(config, signal_df, last_close)

    write_log(f"Post-close daily check for {decision['Ticker']} on {decision['Date']}", config.logdir)
    write_log(f"Active regime:  {decision['Regime']}", config.logdir)
    write_log(
        f"Indicators:     CVERI={decision['CVERIScore']} | VIX={decision['VIX']} | "
        f"20D Vol={float(decision['RealizedVol20D']):.1%}",
        config.logdir,
    )
    write_log(f"Current weight: {decision['CurrentWeight']:.2%}", config.logdir)
    write_log(f"Target weight:  {decision['TargetWeight']:.2%}", config.logdir)
    write_log(f"Action:         {decision['Action']}", config.logdir)
    write_log(f"Close:          ${last_close:.2f} (EXT Limit: ${float(decision['ExtLimitPrice']):.2f})", config.logdir)
    write_log(f"Stop loss:      {decision['StopLossSummary']}", config.logdir)
    write_log(f"Trade value:    ${float(decision['TradeValue']):,.2f}", config.logdir)
    write_log(f"Trade shares:   {float(decision['TradeShares']):,.2f}", config.logdir)
    write_log(f"Instruction:    {decision['Instruction']}", config.logdir)
    write_log(f"Reason:         {decision['Reason']}", config.logdir)

    config.outdir.mkdir(parents=True, exist_ok=True)
    signal_path = config.outdir / "daily_signal.csv"
    append_daily_signal(signal_path, config, decision, last_close, current_weight)
    if config.position_file is not None:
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

    with log_path.open("a", encoding="utf-8") as handle:
        handle.write("\n")

if __name__ == "__main__":
    main()


