# Post-Close Daily Action Check (daily_check.py)

from __future__ import annotations
import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
import time
from typing import Any
import numpy as np
import pandas as pd
import yfinance as yf
import tg


@dataclass
class DailyCheckConfig:
    ticker: str = "SPY"
    vix_ticker: str = "^VIX"
    lookback_start: str = "2004-01-01"
    # 1. Asymmetric Trend + Continuous Inverse-Volatility Core (Matches Pine Script / wrun-ts)
    bear_exit_sma_window: int = 200
    bull_reentry_sma_window: int = 50
    sma_buffer_pct: float = 0.005          # 0.5% hysteresis buffer around 200D/50D SMAs
    vol_window: int = 20
    target_vol: float = 0.24
    max_leverage: float = 1.25
    rebalance_deadband: float = 0.05       # 5.0% weight deadband to prevent daily micro-churn
    # 2. 5-Factor CVERI Capitulation & Volatility Exhaustion Engine
    z_window: int = 20
    rsi_window: int = 3
    rel_vol_window: int = 20
    vix_ma_window: int = 10
    cveri_entry_threshold: float = 70.0
    min_down_streak: int = 4
    max_vix_circuit_breaker: float = 45.0  # Systemic crash ceiling (suspends CVERI & Bridge)
    # 3. Tactical Hold, Post-CVERI Bridge & Catastrophe Stop-Loss
    max_rebound_hold_days: int = 5
    post_cveri_bridge_days: int = 15
    post_cveri_bridge_weight: float = 0.85
    bull_cveri_floor_weight: float = 1.25
    bear_cveri_rebound_weight: float = 0.98
    atr_window: int = 14
    bear_atr_stop_mult: float = 2.5
    profit_target_z: float = 0.0
    # 4. Execution & Persistence
    limit_buffer_pct: float = 0.0005       # 0.05% (5 bps) extended-hours limit buffer at 16:05 ET
    default_portfolio_value: float = 10000.0
    position_csv: str = "positions.csv"
    output_dir: str = "outputs"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Post-close daily action check for Unified Dual-Regime Trend + CVERI Strategy."
    )
    parser.add_argument("--ticker", type=str, default="SPY", help="Ticker symbol (default: SPY)")
    parser.add_argument("--vix-ticker", type=str, default="^VIX", help="Volatility index ticker (default: ^VIX)")
    parser.add_argument("--bear-sma-window", type=int, default=200, help="Bear exit SMA window (default: 200)")
    parser.add_argument("--bull-sma-window", type=int, default=50, help="Fast bull re-entry SMA window (default: 50)")
    parser.add_argument("--vol-window", type=int, default=20, help="Volatility window in days (default: 20)")
    parser.add_argument("--target-vol", type=float, default=0.24, help="Target annualized volatility (default: 0.24)")
    parser.add_argument("--max-leverage", type=float, default=1.25, help="Max leverage cap (default: 1.25)")
    parser.add_argument("--cveri-threshold", type=float, default=70.0, help="CVERI entry threshold (default: 70.0)")
    parser.add_argument(
        "--current-weight",
        type=float,
        default=None,
        help="Optional override for current weight in [0, max_leverage]. If omitted, read from positions.csv",
    )
    parser.add_argument(
        "--portfolio-value",
        type=float,
        default=None,
        help="Optional override for portfolio value in USD. If omitted, read from positions.csv",
    )
    parser.add_argument(
        "--position-csv",
        type=str,
        default="positions.csv",
        help="CSV path storing current weight and portfolio value (default: positions.csv)",
    )
    parser.add_argument("--output-dir", type=str, default="outputs", help="Directory for output files")
    parser.add_argument("--log-dir", type=str, default="log", help="Directory for monthly run logs (default: log)")
    return parser.parse_args()

def _extract_ohlcv(raw: pd.DataFrame, ticker: str) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if ticker in df.columns.get_level_values(0):
            df = df[ticker].copy()
        elif ticker in df.columns.get_level_values(-1):
            df = df.xs(ticker, axis=1, level=-1).copy()
        else:
            df.columns = df.columns.get_level_values(0)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df[~df.index.duplicated(keep="last")].sort_index()

def _expected_latest_trading_day(now_et: datetime) -> pd.Timestamp:
    """Most recent US trading day whose close should exist by now (ET).

    Weekday after the 16:00 ET close -> today; otherwise the previous
    weekday. US holidays are not modelled here: callers allow one
    business day of slack for those.
    """
    day = now_et.date()
    if now_et.weekday() >= 5 or now_et.hour < 16:
        day -= timedelta(days=1)
        while day.weekday() >= 5:
            day -= timedelta(days=1)
    return pd.Timestamp(day)


def _stale_data_reason(eq_df: pd.DataFrame, vix_df: pd.DataFrame, ticker: str, vix_ticker: str) -> str | None:
    """Return why the downloaded data is stale, or None if it is fresh.

    Guards against Yahoo serving a bar with Close=null (seen 2026-12-11):
    _extract_ohlcv drops that bar, so the previous day silently becomes
    "latest" and the script signals on old data. Comparing the equity
    and VIX latest dates catches that without a holiday calendar, since
    both series share the same trading days.
    """
    eq_latest = eq_df.index.max().normalize()
    vix_latest = vix_df.index.max().normalize()
    if eq_latest < vix_latest:
        return (
            f"{ticker} latest bar {eq_latest.date()} lags {vix_ticker} "
            f"latest bar {vix_latest.date()}"
        )
    expected = _expected_latest_trading_day(datetime.now(ZoneInfo("America/New_York")))
    # One business day of slack covers US holidays (expected day has no bar).
    if np.busday_count(eq_latest.date(), expected.date()) > 1:
        return f"{ticker} latest bar {eq_latest.date()} is well behind expected {expected.date()}"
    return None


def fetch_market_data(ticker: str, vix_ticker: str, start: str) -> pd.DataFrame:
    eq_df = pd.DataFrame()
    vix_df = pd.DataFrame()
    stale_reason: str | None = None

    for attempt in range(1, 5):
        try:
            raw_eq = yf.download(
                ticker,
                start=start,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            eq_df = _extract_ohlcv(raw_eq, ticker)

            raw_vix = yf.download(
                vix_ticker,
                start=start,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=False,
            )
            vix_df = _extract_ohlcv(raw_vix, vix_ticker)

            if not eq_df.empty and not vix_df.empty:
                stale_reason = _stale_data_reason(eq_df, vix_df, ticker, vix_ticker)
                if stale_reason is None:
                    break
                print(f"[DATA] Stale download (attempt {attempt}/4): {stale_reason}; retrying...")
        except Exception:
            if attempt == 4:
                raise
        if attempt < 4:
            # Yahoo usually backfills a null-close bar within minutes;
            # wait longer between stale-data retries than for plain errors.
            time.sleep(20 * attempt if stale_reason else attempt)

    if eq_df.empty:
        raise ValueError(f"No historical price data downloaded for {ticker}")
    if vix_df.empty:
        raise ValueError(f"No historical volatility data downloaded for {vix_ticker}")
    if stale_reason is not None:
        # Fail loudly rather than signal on old data, send a Telegram
        # HOLD, and overwrite positions.csv with an older date.
        raise ValueError(
            f"Stale market data after 4 attempts: {stale_reason}. "
            "Refusing to generate a signal; re-run once Yahoo backfills the bar."
        )

    merged = eq_df.join(vix_df[["Close"]].rename(columns={"Close": "VIX"}), how="left")
    merged["VIX"] = merged["VIX"].ffill().fillna(18.0)
    return merged

def compute_wilder_rsi(close: pd.Series, period: int = 3) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)

def compute_signal(market_df: pd.DataFrame, config: DailyCheckConfig) -> pd.DataFrame:
    df = market_df.copy()
    close = df["Close"].astype(float)
    high = df["High"].astype(float) if "High" in df.columns else close
    low = df["Low"].astype(float) if "Low" in df.columns else close
    vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
    vix = df["VIX"].astype(float)

    # 1. Trend & Inverse-Volatility Core
    df["SMA_200"] = close.rolling(window=config.bear_exit_sma_window, min_periods=config.bear_exit_sma_window).mean()
    df["SMA_50"] = close.rolling(window=config.bull_reentry_sma_window, min_periods=config.bull_reentry_sma_window).mean()
    df["DailyReturn"] = close.pct_change()
    df["RealizedVol"] = df["DailyReturn"].rolling(window=config.vol_window, min_periods=config.vol_window).std() * np.sqrt(252.0)

    raw_vol_weight = (config.target_vol / df["RealizedVol"]).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df["VolTargetWeight"] = raw_vol_weight.clip(lower=0.0, upper=config.max_leverage)

    # 2. 5-Factor CVERI Capitulation & Volatility Exhaustion Score (0-100)
    is_down = close < close.shift(1)
    streak_groups = (~is_down).cumsum()
    df["DownStreak"] = is_down.groupby(streak_groups).cumsum().astype(int)
    comp_streak = ((df["DownStreak"] / 7.0) * 25.0).clip(0.0, 25.0)

    roll_mean = close.rolling(config.z_window, min_periods=config.z_window).mean()
    roll_std = close.rolling(config.z_window, min_periods=config.z_window).std()
    df["ZScore"] = ((close - roll_mean) / roll_std.replace(0.0, np.nan)).fillna(0.0)
    comp_z = ((-df["ZScore"] / 2.5) * 25.0).clip(0.0, 25.0)

    df["RSI3"] = compute_wilder_rsi(close, period=config.rsi_window)
    comp_rsi = (((40.0 - df["RSI3"]) / 30.0) * 20.0).clip(0.0, 20.0)

    vol_clean = vol.replace(0.0, np.nan)
    vol_avg = vol_clean.rolling(config.rel_vol_window, min_periods=5).mean()
    rel_vol = (vol_clean / vol_avg).fillna(1.0)
    down_rel_vol = np.where(is_down, rel_vol, 1.0)
    comp_vol = (((down_rel_vol - 1.0) / 0.6) * 15.0).clip(0.0, 15.0)

    vix_ma = vix.rolling(config.vix_ma_window, min_periods=3).mean()
    vix_ratio = (vix / vix_ma.replace(0.0, np.nan)).fillna(1.0)
    vix_lvl_pts = (((vix - 20.0) / 15.0) * 7.5).clip(0.0, 7.5)
    vix_spk_pts = (((vix_ratio - 1.05) / 0.35) * 7.5).clip(0.0, 7.5)
    comp_vix = vix_lvl_pts + vix_spk_pts

    df["CVERIScore"] = (comp_streak + comp_z + comp_rsi + comp_vol + comp_vix).fillna(0.0)
    df["CVERISignal"] = (
        (df["CVERIScore"] >= config.cveri_entry_threshold)
        & (df["DownStreak"] >= config.min_down_streak)
        & (vix <= config.max_vix_circuit_breaker)
    ).astype(int)

    # ATR(14) for the Bear Catastrophe Stop-Loss only.
    # NOTE: POST-CVERI BRIDGE intentionally has NO price stop (backtested design:
    # 0.85x weight + 15-day time limit + VIX circuit breaker). Do not display a
    # daily-recalculated close-2.5*ATR level there: it moves down with price,
    # is never checked, and a ratcheting version backtested worse (2026-12-11).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["ATR14"] = tr.ewm(alpha=1.0 / config.atr_window, min_periods=config.atr_window, adjust=False).mean()

    # 3. Causal State Machine (Identical to Pine Script & wrun-ts)
    n = len(df)
    bull_regime_arr = np.zeros(n, dtype=bool)
    active_regime_arr = np.empty(n, dtype=object)
    target_weight_arr = np.zeros(n, dtype=float)
    stop_price_arr = np.full(n, np.nan, dtype=float)
    bridge_day_arr = np.zeros(n, dtype=int)
    bridge_rem_arr = np.zeros(n, dtype=int)
    reason_arr = np.empty(n, dtype=object)

    bull_regime = True
    tac_active = False
    tac_days_held = 0
    tac_is_bear = False
    tac_stop_px = np.nan
    bridge_rem = 0
    active_regime = "OFF-TREND CASH"
    target_weight = 0.0

    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    sma200_vals = df["SMA_200"].to_numpy()
    sma50_vals = df["SMA_50"].to_numpy()
    vol_wt_vals = df["VolTargetWeight"].to_numpy()
    z_vals = df["ZScore"].to_numpy()
    vix_vals = vix.to_numpy()
    cveri_vals = df["CVERIScore"].to_numpy()
    cveri_sig_vals = df["CVERISignal"].to_numpy()
    streak_vals = df["DownStreak"].to_numpy()
    atr_vals = df["ATR14"].to_numpy()
    rvol_vals = df["RealizedVol"].to_numpy()

    for i in range(n):
        c = close_vals[i]
        lo = low_vals[i]
        s200 = sma200_vals[i]
        s50 = sma50_vals[i]
        v_wt = vol_wt_vals[i]
        z = z_vals[i]
        vx = vix_vals[i]
        c_score = cveri_vals[i]
        c_sig = cveri_sig_vals[i]
        stk = streak_vals[i]
        atr_v = atr_vals[i]
        rv_v = rvol_vals[i]

        prev_regime = active_regime
        prev_weight = target_weight
        stop_triggered = False
        new_rebound = False
        exit_note = ""

        # Asymmetric 200D Exit / 50D Fast Re-Entry Gate
        if bull_regime:
            if not np.isnan(s200) and c < s200 * (1.0 - config.sma_buffer_pct):
                bull_regime = False
        else:
            if not np.isnan(s50) and c > s50 * (1.0 + config.sma_buffer_pct):
                bull_regime = True

        # Active CVERI Exit Management
        if tac_active:
            tac_days_held += 1
            if tac_is_bear and not np.isnan(tac_stop_px) and lo <= tac_stop_px:
                stop_triggered = True
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = 0
                exit_note = "Bear ATR Catastrophe Stop-Loss hit"
            elif tac_days_held >= 1 and z >= config.profit_target_z:
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = config.post_cveri_bridge_days if vx <= config.max_vix_circuit_breaker else 0
                exit_note = "Mean-reversion target reached (Z-Score >= 0)"
            elif tac_days_held >= config.max_rebound_hold_days:
                tac_active = False
                tac_stop_px = np.nan
                bridge_rem = config.post_cveri_bridge_days if vx <= config.max_vix_circuit_breaker else 0
                exit_note = f"{config.max_rebound_hold_days}-day maximum rebound hold completed"

        # New CVERI Capitulation Trigger
        if not tac_active and not stop_triggered and c_sig == 1:
            tac_active = True
            tac_days_held = 0
            tac_is_bear = not bull_regime
            tac_stop_px = c - config.bear_atr_stop_mult * atr_v if not np.isnan(atr_v) else np.nan
            bridge_rem = 0
            new_rebound = True

        # Determine Active Regime, Target Weight & Protective Stop Level
        active_stop = np.nan
        if stop_triggered:
            active_regime = "OFF-TREND CASH (STOP)"
            target_weight = 0.0
        elif tac_active:
            if bull_regime:
                active_regime = "TREND + CVERI BOOST"
                target_weight = min(config.max_leverage, max(v_wt, config.bull_cveri_floor_weight))
                if not np.isnan(s200):
                    active_stop = s200 * (1.0 - config.sma_buffer_pct)
            else:
                active_regime = "BEAR + CVERI REBOUND"
                target_weight = min(config.max_leverage, config.bear_cveri_rebound_weight)
                active_stop = tac_stop_px
        elif bull_regime:
            bridge_rem = 0
            active_regime = "VOL-TARGETED TREND"
            if prev_regime == "VOL-TARGETED TREND" and abs(v_wt - prev_weight) < config.rebalance_deadband:
                target_weight = prev_weight
            else:
                target_weight = v_wt
            if not np.isnan(s200):
                active_stop = s200 * (1.0 - config.sma_buffer_pct)
        elif bridge_rem > 0 and vx <= config.max_vix_circuit_breaker:
            active_regime = "POST-CVERI BRIDGE"
            target_weight = min(config.max_leverage, config.post_cveri_bridge_weight)
            # No price stop in the bridge by design (see ATR note above).
            # Risk control is the 0.85x weight and the 15-day time exit.
            active_stop = np.nan
            bridge_day_arr[i] = config.post_cveri_bridge_days - bridge_rem + 1
            bridge_rem -= 1
            bridge_rem_arr[i] = bridge_rem
        else:
            bridge_rem = 0
            active_regime = "OFF-TREND CASH"
            target_weight = 0.0

        # Human-readable diagnostic explanation
        if new_rebound:
            stop_txt = f" | Catastrophe Stop: ${active_stop:.2f}" if not np.isnan(active_stop) else ""
            reason = (
                f"CVERI capitulation triggered (Score {c_score:.1f}, "
                f"{stk} down days, VIX {vx:.2f}){stop_txt}"
            )
        elif exit_note:
            reason = f"{exit_note} -> transitioning to {active_regime}"
        elif active_regime != prev_regime:
            reason = f"Regime shifted from {prev_regime} to {active_regime}"
        elif abs(target_weight - prev_weight) >= config.rebalance_deadband:
            rv_pct = rv_v * 100.0 if not np.isnan(rv_v) else 0.0
            reason = f"20D Realized Vol shifted to {rv_pct:.1f}%, adjusting target weight"
        elif active_regime == "POST-CVERI BRIDGE":
            reason = (
                f"Remaining in POST-CVERI BRIDGE at {target_weight * 100.0:.1f}% exposure "
                f"(bridge day {bridge_day_arr[i]}/{config.post_cveri_bridge_days}, "
                f"{bridge_rem_arr[i]} days left after today; no price stop by design, "
                f"time exit at bridge end)"
            )
        else:
            reason = f"Remaining in {active_regime} at {target_weight * 100.0:.1f}% exposure"

        bull_regime_arr[i] = bull_regime
        active_regime_arr[i] = active_regime
        target_weight_arr[i] = round(float(target_weight), 4)
        stop_price_arr[i] = round(float(active_stop), 2) if not np.isnan(active_stop) else np.nan
        reason_arr[i] = reason

    df["BullRegime"] = bull_regime_arr
    df["ActiveRegime"] = active_regime_arr
    df["TargetWeight"] = target_weight_arr
    df["StopLoss"] = stop_price_arr
    df["BridgeDay"] = bridge_day_arr
    df["BridgeDaysRemaining"] = bridge_rem_arr
    df["Reason"] = reason_arr
    return df

def ensure_position_csv(
    position_path: str,
    ticker: str,
    portfolio_value: float | None = None,
    current_weight: float | None = None,
) -> Path:
    position_file = Path(position_path)
    position_file.parent.mkdir(parents=True, exist_ok=True)
    init_pv = float(portfolio_value) if portfolio_value is not None else 10000.0
    init_wt = float(current_weight) if current_weight is not None else 0.0

    needs_init = not position_file.exists() or position_file.stat().st_size == 0
    if not needs_init:
        try:
            existing = pd.read_csv(position_file)
            if existing.empty:
                needs_init = True
        except Exception:
            needs_init = True

    if needs_init:
        template = pd.DataFrame(
            [
                {
                    "Ticker": ticker,
                    "CurrentWeight": init_wt,
                    "PortfolioValue": init_pv,
                    "EntryPrice": np.nan,
                    "TargetWeight": init_wt,
                    "Action": "HOLD",
                    "TradeValue": 0.0,
                    "TradeShares": 0.0,
                    "StopLoss": np.nan,
                    "Date": "",
                    "LastUpdated": "",
                }
            ]
        )
        template.to_csv(position_file, index=False)
    return position_file

def load_current_weight_from_csv(position_path: str, ticker: str, max_leverage: float) -> tuple[float, float, float | None]:
    position_file = Path(position_path)
    if not position_file.exists():
        raise FileNotFoundError(f"Position CSV not found: {position_file}")

    df_pos = pd.read_csv(position_file)
    if df_pos.empty:
        raise ValueError(f"Position CSV is empty: {position_file}")

    if "Ticker" in df_pos.columns:
        matched = df_pos[df_pos["Ticker"].astype(str).str.upper() == ticker.upper()]
        row = matched.iloc[-1] if not matched.empty else df_pos.iloc[-1]
    else:
        row = df_pos.iloc[-1]

    if "CurrentWeight" not in df_pos.columns:
        raise ValueError(f"'CurrentWeight' column missing in {position_file}")

    current_weight = float(row["CurrentWeight"])
    if not (0.0 <= current_weight <= max_leverage):
        raise ValueError(
            f"CurrentWeight in {position_file} must be in [0, {max_leverage}], got {current_weight}"
        )

    portfolio_value = float(row["PortfolioValue"]) if "PortfolioValue" in df_pos.columns and pd.notna(row["PortfolioValue"]) else 10000.0
    if portfolio_value <= 0:
        raise ValueError(f"PortfolioValue in {position_file} must be > 0, got {portfolio_value}")

    entry_price = float(row["EntryPrice"]) if "EntryPrice" in df_pos.columns and pd.notna(row["EntryPrice"]) else None
    return current_weight, portfolio_value, entry_price

def update_position_csv(
    position_path: str,
    decision: dict[str, Any],
) -> None:
    position_file = Path(position_path)
    df_pos = pd.read_csv(position_file)

    ticker = str(decision["Ticker"])
    new_weight = float(decision["TargetWeight"]) if decision["Action"] in {"BUY", "SELL"} else float(decision["CurrentWeight"])
    new_entry_price = decision["EntryPrice"] if pd.notna(decision["EntryPrice"]) else np.nan
    stop_val = decision["StopLoss"] if pd.notna(decision["StopLoss"]) else np.nan

    if "Ticker" in df_pos.columns:
        mask = df_pos["Ticker"].astype(str).str.upper() == ticker.upper()
    else:
        mask = pd.Series([False] * len(df_pos))

    if mask.any():
        idx = df_pos[mask].index[-1]
        df_pos.loc[idx, "CurrentWeight"] = new_weight
        df_pos.loc[idx, "PortfolioValue"] = float(decision["PortfolioValue"])
        if "EntryPrice" in df_pos.columns:
            df_pos.loc[idx, "EntryPrice"] = new_entry_price
        if "TargetWeight" in df_pos.columns:
            df_pos.loc[idx, "TargetWeight"] = float(decision["TargetWeight"])
        if "Action" in df_pos.columns:
            df_pos.loc[idx, "Action"] = str(decision["Action"])
        if "TradeValue" in df_pos.columns:
            df_pos.loc[idx, "TradeValue"] = float(decision["TradeValue"])
        if "TradeShares" in df_pos.columns:
            df_pos.loc[idx, "TradeShares"] = float(decision["TradeShares"])
        if "StopLoss" in df_pos.columns:
            df_pos.loc[idx, "StopLoss"] = stop_val
        if "Date" in df_pos.columns:
            df_pos.loc[idx, "Date"] = str(decision["Date"])
        if "LastUpdated" in df_pos.columns:
            df_pos.loc[idx, "LastUpdated"] = str(decision["LastUpdated"])
    else:
        new_row = {
            "Ticker": ticker,
            "CurrentWeight": new_weight,
            "PortfolioValue": float(decision["PortfolioValue"]),
            "EntryPrice": new_entry_price,
            "TargetWeight": float(decision["TargetWeight"]),
            "Action": str(decision["Action"]),
            "TradeValue": float(decision["TradeValue"]),
            "TradeShares": float(decision["TradeShares"]),
            "StopLoss": stop_val,
            "Date": str(decision["Date"]),
            "LastUpdated": str(decision["LastUpdated"]),
        }
        df_pos = pd.concat([df_pos, pd.DataFrame([new_row])], ignore_index=True)

    df_pos.to_csv(position_file, index=False)

def action_for_today(
    latest: pd.Series,
    latest_date: pd.Timestamp,
    ticker: str,
    current_weight: float,
    portfolio_value: float,
    stored_entry_price: float | None,
    config: DailyCheckConfig,
) -> dict[str, Any]:
    target_weight = float(latest["TargetWeight"])
    close_price = float(latest["Close"])
    active_regime = str(latest["ActiveRegime"])
    cveri_score = float(latest["CVERIScore"])
    vix_val = float(latest["VIX"])
    reason_txt = str(latest["Reason"])
    stop_loss = float(latest["StopLoss"]) if pd.notna(latest["StopLoss"]) else np.nan
    bridge_day = int(latest["BridgeDay"]) if "BridgeDay" in latest and pd.notna(latest["BridgeDay"]) else 0
    bridge_days_remaining = (
        int(latest["BridgeDaysRemaining"])
        if "BridgeDaysRemaining" in latest and pd.notna(latest["BridgeDaysRemaining"])
        else 0
    )

    delta = target_weight - current_weight

    # Trigger trade if moving to 0% cash, entering from 0%, or crossing the 5% rebalance deadband
    if target_weight <= 0.0 and current_weight > 0.0:
        action = "SELL"
    elif target_weight > 0.0 and current_weight <= 0.0:
        action = "BUY"
    elif delta >= config.rebalance_deadband - 1e-9:
        action = "BUY"
    elif delta <= -(config.rebalance_deadband - 1e-9):
        action = "SELL"
    else:
        action = "HOLD"

    if action == "HOLD":
        effective_target = current_weight
        delta = 0.0
    else:
        effective_target = target_weight

    trade_value = abs(delta) * portfolio_value
    trade_shares = trade_value / close_price if close_price > 0 else 0.0
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if effective_target <= 0.0:
        entry_price = np.nan
        stop_loss = np.nan
    elif current_weight <= 0.0 and action == "BUY":
        entry_price = close_price
    elif stored_entry_price is not None:
        entry_price = stored_entry_price
    else:
        entry_price = close_price

    # Extended-Hours Limit Order Threshold (16:05 ET)
    if action == "BUY":
        ext_limit_price = round(close_price * (1.0 + config.limit_buffer_pct), 2)
        instruction = (
            f"BUY {trade_shares:.2f} shs (${trade_value:,.2f}) via EXT Limit <= ${ext_limit_price:.2f} "
            f"-> {effective_target * 100.0:.1f}% exposure"
        )
    elif action == "SELL":
        ext_limit_price = round(close_price * (1.0 - config.limit_buffer_pct), 2)
        if effective_target <= 0.0:
            instruction = f"SELL ALL {trade_shares:.2f} shs (${trade_value:,.2f}) via EXT Limit >= ${ext_limit_price:.2f} -> 100% Cash"
        else:
            instruction = (
                f"TRIM {trade_shares:.2f} shs (${trade_value:,.2f}) via EXT Limit >= ${ext_limit_price:.2f} "
                f"-> {effective_target * 100.0:.1f}% exposure"
            )
    else:
        ext_limit_price = round(close_price, 2)
        instruction = f"HOLD existing {effective_target * 100.0:.1f}% exposure (No order needed)"

    # Format Stop-Loss Summary for Telegram & Logs.
    # Only BEAR + CVERI REBOUND has a real (fixed, intraday-checked) stop.
    # Trend regimes show the 200D SMA close-based exit threshold.
    # POST-CVERI BRIDGE has no price stop by design: say so, with the day count.
    if pd.notna(stop_loss) and effective_target > 0.0 and close_price > 0:
        stop_loss_pct = ((stop_loss - close_price) / close_price) * 100.0
        stop_summary = f"${stop_loss:.2f} ({stop_loss_pct:+.2f}%)"
        if active_regime in {"VOL-TARGETED TREND", "TREND + CVERI BOOST"}:
            stop_summary += " (200D SMA close exit)"
        if action in {"BUY", "SELL"}:
            instruction += f" | Stop Loss: {stop_summary}"
    elif active_regime == "POST-CVERI BRIDGE" and effective_target > 0.0:
        stop_loss = np.nan
        stop_loss_pct = np.nan
        stop_summary = (
            f"None (bridge day {bridge_day}/{config.post_cveri_bridge_days}, "
            f"{bridge_days_remaining} days left; no price stop by design)"
        )
    else:
        stop_loss_pct = np.nan
        stop_summary = "None (100% Cash)" if effective_target <= 0.0 else "None"

    return {
        "Date": latest_date.strftime("%Y-%m-%d"),
        "Ticker": ticker,
        "Close": round(close_price, 4),
        "ExtLimitPrice": ext_limit_price,
        "StopLoss": round(stop_loss, 2) if pd.notna(stop_loss) else np.nan,
        "StopLossPct": round(stop_loss_pct, 2) if pd.notna(stop_loss_pct) else np.nan,
        "StopLossSummary": stop_summary,
        "BridgeDay": bridge_day if active_regime == "POST-CVERI BRIDGE" else 0,
        "BridgeDaysRemaining": bridge_days_remaining if active_regime == "POST-CVERI BRIDGE" else 0,
        "EntryPrice": round(entry_price, 4) if pd.notna(entry_price) else np.nan,
        "SMA_200": round(float(latest["SMA_200"]), 4) if pd.notna(latest["SMA_200"]) else np.nan,
        "SMA_50": round(float(latest["SMA_50"]), 4) if pd.notna(latest["SMA_50"]) else np.nan,
        "RealizedVol": round(float(latest["RealizedVol"]), 6) if pd.notna(latest["RealizedVol"]) else np.nan,
        "VIX": round(vix_val, 2),
        "CVERIScore": round(cveri_score, 2),
        "DownStreak": int(latest["DownStreak"]),
        "BullRegime": int(bool(latest["BullRegime"])),
        "Regime": active_regime,
        "CurrentWeight": round(current_weight, 4),
        "TargetWeight": round(effective_target, 4),
        "DeltaWeight": round(delta, 4),
        "PortfolioValue": round(portfolio_value, 2),
        "TradeValue": round(trade_value, 2),
        "TradeShares": round(trade_shares, 4),
        "Action": action,
        "Instruction": instruction,
        "Reason": reason_txt,
        "LastUpdated": now_utc,
    }

def append_daily_signal(decision: dict[str, Any], output_dir: str) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    signal_file = out_dir / "daily_signal.csv"

    row_df = pd.DataFrame([decision])
    if signal_file.exists() and signal_file.stat().st_size > 0:
        try:
            existing = pd.read_csv(signal_file)
            if not existing.empty and "Date" in existing.columns and "Ticker" in existing.columns:
                existing = existing[
                    ~(
                        (existing["Date"].astype(str) == str(decision["Date"]))
                        & (existing["Ticker"].astype(str).str.upper() == str(decision["Ticker"]).upper())
                    )
                ]
            combined = pd.concat([existing, row_df], ignore_index=True)
        except Exception:
            combined = row_df
    else:
        combined = row_df

    combined.to_csv(signal_file, index=False)
    return signal_file

def append_monthly_log(decision: dict[str, Any], log_dir: str) -> Path:
    base_dir = Path(log_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    month_tag = str(decision["Date"])[:7] if decision.get("Date") else datetime.now(timezone.utc).strftime("%Y-%m")
    log_file = base_dir / f"daily_check_{month_tag}.log"

    line = (
        f"[{decision['LastUpdated']}] Date={decision['Date']} Ticker={decision['Ticker']} "
        f"Regime=\"{decision['Regime']}\" Action={decision['Action']} "
        f"CurrentWeight={decision['CurrentWeight']:.4f} TargetWeight={decision['TargetWeight']:.4f} "
        f"Delta={decision['DeltaWeight']:+.4f} Close={decision['Close']:.4f} "
        f"ExtLimit={decision['ExtLimitPrice']:.2f} StopLoss=\"{decision['StopLossSummary']}\" "
        f"CVERI={decision['CVERIScore']:.1f} VIX={decision['VIX']:.2f} "
        f"TradeValue={decision['TradeValue']:.2f} TradeShares={decision['TradeShares']:.4f}\n"
    )
    with log_file.open("a", encoding="utf-8") as f:
        f.write(line)
    return log_file

def should_send_telegram_notification(decision: dict[str, Any]) -> bool:
    # Always send daily notification: full details on BUY/SELL, short heartbeat on HOLD (handled in tg.py)
    return True

def main() -> None:
    args = parse_args()
    config = DailyCheckConfig(
        ticker=args.ticker,
        vix_ticker=args.vix_ticker,
        bear_exit_sma_window=args.bear_sma_window,
        bull_reentry_sma_window=args.bull_sma_window,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        cveri_entry_threshold=args.cveri_threshold,
        default_portfolio_value=args.portfolio_value if args.portfolio_value is not None else 10000.0,
        position_csv=args.position_csv,
        output_dir=args.output_dir,
    )

    ensure_position_csv(
        position_path=config.position_csv,
        ticker=config.ticker,
        portfolio_value=args.portfolio_value,
        current_weight=args.current_weight,
    )
    csv_weight, csv_portfolio_value, stored_entry_price = load_current_weight_from_csv(
        position_path=config.position_csv,
        ticker=config.ticker,
        max_leverage=config.max_leverage,
    )

    current_weight = args.current_weight if args.current_weight is not None else csv_weight
    portfolio_value = args.portfolio_value if args.portfolio_value is not None else csv_portfolio_value
    if not (0.0 <= current_weight <= config.max_leverage):
        raise ValueError(f"current_weight must be in [0, {config.max_leverage}], got {current_weight}")
    if portfolio_value <= 0:
        raise ValueError(f"portfolio_value must be > 0, got {portfolio_value}")

    market_df = fetch_market_data(
        ticker=config.ticker,
        vix_ticker=config.vix_ticker,
        start=config.lookback_start,
    )
    enriched = compute_signal(market_df, config)
    latest = enriched.iloc[-1]
    latest_date = enriched.index[-1]

    decision = action_for_today(
        latest=latest,
        latest_date=latest_date,
        ticker=config.ticker,
        current_weight=current_weight,
        portfolio_value=portfolio_value,
        stored_entry_price=stored_entry_price,
        config=config,
    )
    update_position_csv(position_path=config.position_csv, decision=decision)
    signal_file = append_daily_signal(decision, config.output_dir)
    log_file = append_monthly_log(decision, args.log_dir)

    print("=== Post-Close Daily Action Check (Unified Dual-Regime + CVERI) ===")
    for k, v in decision.items():
        print(f"{k}: {v}")
    print(f"Updated position file: {Path(config.position_csv).resolve()}")
    print(f"Saved signal log: {signal_file.resolve()}")
    print(f"Saved monthly log: {log_file.resolve()}")

    if should_send_telegram_notification(decision):
        asyncio.run(tg.send_to_channel(strategy_signal=decision))
    else:
        print(f"No position change for {decision['Ticker']}; skipping Telegram notification.")

if __name__ == "__main__":
    main()


