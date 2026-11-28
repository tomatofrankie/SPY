# Combined Vol-Targeted Trend + CVERI Rebound Backtester

#!/usr/bin/env python3
"""
================================================================================
UNIFIED VOL-TARGETED TREND + CVERI CAPITULATION REBOUND BACKTESTER
================================================================================
Combines your daily Trend + Momentum + Inverse-Volatility Sizing engine with
our 5-Factor CVERI Capitulation Rebound Overlay & 15-Day Post-CVERI Bridge:
  1. Your Daily Trend + Momentum + Vol-Targeted Core:
       - Trend Gate: (Close > 200-day SMA) & (52-day Momentum > 0)
       - Continuous Volatility Sizing: raw_weight = (target_vol / realized_vol)
         clipped to [0.0, max_leverage] (default: target_vol=0.24, max_leverage=2.0)
  2. 5-Factor CVERI Capitulation Rebound Overlay + 15-Day Post-CVERI Bridge:
       - Detects extreme multi-day liquidity washouts (Down Streak, 20D Z-Score,
         RSI(3), Downside Relative Volume, and CBOE VIX Shock).
       - Steps into bear/momentum-off capitulation bottoms (0.98x) and boosts
         bull pullbacks (max(vol_weight, 1.25x)) at 16:05 ET confirmation,
         followed by a 15-day Post-CVERI Bridge (0.85x) to ride V-recoveries.
  3. Side-by-Side 4-Strategy Benchmark, CSV Trade Ledger & Optional PNG Chart:
       - Compares (A) Combined (Your Vol-Trend + CVERI), (B) Your Original
         Vol-Trend Strategy, (C) Standalone CVERI, and (D) Pure Buy & Hold
         across both 2004-2026 (22Y) and 2016-2026 (10Y).
================================================================================"""
from __future__ import annotations
import argparse
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import urllib.parse
import urllib.request
import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class CombinedConfig:
    equity_ticker: str = "^GSPC"
    vix_ticker: str = "^VIX"
    start_date: str = "2004-01-01"
    end_date: str = "2026-11-24"
    initial_capital: float = 100_000.0
    # Your Daily Trend + Momentum + Inverse-Volatility Parameters
    sma_window: int = 200
    momentum_window: int = 52
    vol_window: int = 20
    target_vol: float = 0.24
    max_leverage: float = 1.5
    rebalance_deadband: float = 0.05  # Deadband to prevent tiny daily micro-turnover
    # 5-Factor CVERI Capitulation Parameters
    z_window: int = 20
    rsi_period: int = 3
    rel_vol_window: int = 20
    vix_ma_window: int = 10
    entry_threshold: float = 70.0
    min_down_streak: int = 4
    max_vix_for_rebound: float = 45.0  # Systemic crash circuit-breaker (avoids 2008 GFC meltdown)
    # Tactical Hold, Bridge & Risk Management
    max_hold_days: int = 5
    post_cveri_bridge_days: int = 15
    post_cveri_bridge_weight: float = 0.85
    bull_cveri_floor_weight: float = 1.25
    bear_cveri_weight: float = 0.98
    atr_period: int = 14
    bear_atr_stop_mult: float = 2.5
    profit_target_z: float = 0.0
    # Execution & Friction (16:05 ET Post-Close Confirmation)
    execution_mode: str = "moc_1605"  # "moc_1605" or "next_open"
    transaction_cost_bps: float = 1.0  # Matches your 1.0 bps default (or increase for after-hours)
    risk_free_rate: float = 0.04
    outdir: Path = Path("outputs")
    make_chart: bool = True
    tag: str = ""
    cache_csv: str = "real_spx_vix_2004_2026_1d.csv"


@dataclass
class TradeRecord:
    trade_id: int
    strategy: str
    trade_type: str
    regime: str
    entry_date: str
    exit_date: str
    hold_days: int
    entry_price: float
    exit_price: float
    target_weight: float
    shares: float
    entry_notional: float
    exit_notional: float
    net_pnl_dollars: float
    net_pnl_pct: float
    entry_vix: float
    entry_cveri: float
    exit_reason: str
    equity_after_exit: float

def _fetch_yahoo_chart_json(symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
    """Zero-dependency fallback fetcher using Yahoo Finance's public v8 JSON chart API."""
    p1 = int(pd.Timestamp(start_date, tz="UTC").timestamp())
    p2 = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(days=2)).timestamp())
    encoded = urllib.parse.quote(symbol, safe="")
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{encoded}"
        f"?period1={p1}&period2={p2}&interval=1d&includeAdjustedClose=true"
    )
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    result = payload["chart"]["result"][0]
    timestamps = result["timestamp"]
    quote = result["indicators"]["quote"][0]
    df = pd.DataFrame(
        {
            "Open": quote["open"],
            "High": quote["high"],
            "Low": quote["low"],
            "Close": quote["close"],
            "Volume": quote["volume"],
        },
        index=pd.to_datetime(timestamps, unit="s", utc=True).tz_convert("America/New_York").tz_localize(None).normalize(),
    )
    return df.dropna(subset=["Open", "High", "Low", "Close"])

def load_real_market_data(config: CombinedConfig, force_refresh: bool = False) -> pd.DataFrame:
    """Loads real daily OHLCV for ^GSPC (or SPY) and ^VIX from local cache or Yahoo Finance."""
    config.outdir.mkdir(parents=True, exist_ok=True)
    safe_sym = config.equity_ticker.replace("^", "").replace("/", "_")
    cache_path = config.outdir / f"real_{safe_sym}_vix_2004_2026_1d.csv"

    if cache_path.exists() and not force_refresh:
        df = pd.read_csv(cache_path, index_col="Date", parse_dates=True)
        print(f"[DATA] Loaded {len(df):,} real 1d bars from cache: {cache_path}")
        return df

    print(f"[DATA] Downloading real daily market data ({config.equity_ticker}, {config.vix_ticker})...")
    try:
        import yfinance as yf

        eq = yf.download(
            config.equity_ticker,
            start=config.start_date,
            end=config.end_date,
            interval="1d",
            auto_adjust=True,
            progress=False,
            threads=False,
        )
        vx = yf.download(
            config.vix_ticker,
            start=config.start_date,
            end=config.end_date,
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        if isinstance(eq.columns, pd.MultiIndex):
            eq.columns = eq.columns.get_level_values(0)
        if isinstance(vx.columns, pd.MultiIndex):
            vx.columns = vx.columns.get_level_values(0)
        if eq.empty or vx.empty:
            raise ValueError("Empty DataFrame returned by yfinance.")
    except Exception as exc:
        print(f"[DATA] yfinance fallback triggered ({exc}); using Yahoo v8 JSON endpoint...")
        eq = _fetch_yahoo_chart_json(config.equity_ticker, config.start_date, config.end_date)
        vx = _fetch_yahoo_chart_json(config.vix_ticker, config.start_date, config.end_date)

    eq.index = pd.to_datetime(eq.index).tz_localize(None).normalize()
    vx.index = pd.to_datetime(vx.index).tz_localize(None).normalize()

    merged = eq[["Open", "High", "Low", "Close", "Volume"]].copy()
    merged["VIX"] = vx["Close"].reindex(merged.index).ffill()
    merged = merged.dropna(subset=["Open", "High", "Low", "Close", "VIX"]).sort_index()
    merged = merged[~merged.index.duplicated(keep="last")]

    merged.to_csv(cache_path, index_label="Date")
    print(
        f"[DATA] Saved {len(merged):,} real trading days "
        f"({merged.index[0].strftime('%Y-%m-%d')} to {merged.index[-1].strftime('%Y-%m-%d')}) -> {cache_path}"
    )
    return merged

def compute_indicators(df: pd.DataFrame, config: CombinedConfig) -> pd.DataFrame:
    """Computes Your Trend+Momentum+InverseVol Core and the 5-Factor CVERI Score."""
    out = df.copy()
    close = out["Close"]
    daily_returns = close.pct_change()

    # 1. Your Daily Trend + Momentum + Inverse-Volatility Core
    out["SMA"] = close.rolling(config.sma_window).mean()
    out["Momentum"] = close.pct_change(config.momentum_window)
    out["RealizedVol"] = daily_returns.rolling(config.vol_window).std() * np.sqrt(TRADING_DAYS)

    out["Trend_On"] = ((close > out["SMA"]) & (out["Momentum"] > 0)).astype(int)
    raw_weight = config.target_vol / out["RealizedVol"].replace(0.0, np.nan)
    out["Vol_Target_Weight"] = raw_weight.clip(lower=0.0, upper=config.max_leverage).fillna(0.0)

    # 2. 5-Factor CVERI Capitulation Score (0 - 100)
    c_arr = close.to_numpy()
    streak = np.zeros(len(out), dtype=int)
    for i in range(1, len(out)):
        streak[i] = streak[i - 1] + 1 if c_arr[i] < c_arr[i - 1] else 0
    out["Down_Streak"] = streak
    comp_streak = np.clip((out["Down_Streak"] / 7.0) * 25.0, 0.0, 25.0)

    r_mean = close.rolling(config.z_window).mean()
    r_std = close.rolling(config.z_window).std().replace(0.0, np.nan)
    out["Z_Score"] = ((close - r_mean) / r_std).fillna(0.0)
    comp_z = np.clip((-out["Z_Score"] / 2.5) * 25.0, 0.0, 25.0)

    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / config.rsi_period, min_periods=config.rsi_period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / config.rsi_period, min_periods=config.rsi_period, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    out["RSI_3"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)
    comp_rsi = np.clip(((40.0 - out["RSI_3"]) / 30.0) * 20.0, 0.0, 20.0)

    vol_clean = out["Volume"].replace(0.0, np.nan)
    vol_ma = vol_clean.rolling(config.rel_vol_window, min_periods=5).mean()
    rel_vol = (vol_clean / vol_ma).fillna(1.0)
    down_rel_vol = np.where(close < close.shift(1), rel_vol, 1.0)
    comp_vol = np.clip(((down_rel_vol - 1.0) / 0.6) * 15.0, 0.0, 15.0)

    vix_ma = out["VIX"].rolling(config.vix_ma_window).mean().replace(0.0, np.nan)
    vix_ratio = (out["VIX"] / vix_ma).fillna(1.0)
    vix_lvl_pts = np.clip(((out["VIX"] - 20.0) / 15.0) * 7.5, 0.0, 7.5)
    vix_spk_pts = np.clip(((vix_ratio - 1.05) / 0.35) * 7.5, 0.0, 7.5)
    comp_vix = vix_lvl_pts + vix_spk_pts

    out["CVERI_Score"] = (comp_streak + comp_z + comp_rsi + comp_vol + comp_vix).fillna(0.0)
    # Apply Systemic Crash Circuit-Breaker (VIX <= max_vix_for_rebound)
    out["CVERI_Signal"] = (
        (out["CVERI_Score"] >= config.entry_threshold)
        & (out["Down_Streak"] >= config.min_down_streak)
        & (out["VIX"] <= config.max_vix_for_rebound)
    ).astype(int)

    # 3. ATR(14) for Bear-Market Catastrophe Stop
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.rolling(config.atr_period).mean()
    return out

def compute_metrics(equity: pd.Series, rf_annual: float = 0.04) -> dict[str, str]:
    """Computes annualized institutional performance metrics."""
    daily_ret = equity.pct_change().dropna()
    years = len(daily_ret) / TRADING_DAYS
    total_ret = equity.iloc[-1] / equity.iloc[0] - 1.0
    cagr = (equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else 0.0
    ann_vol = daily_ret.std() * np.sqrt(TRADING_DAYS)

    rf_daily = (1.0 + rf_annual) ** (1.0 / TRADING_DAYS) - 1.0
    excess = daily_ret - rf_daily
    sharpe = (excess.mean() / excess.std()) * np.sqrt(TRADING_DAYS) if excess.std() > 0 else 0.0

    downside = excess[excess < 0.0]
    down_std = np.sqrt((downside**2).mean()) * np.sqrt(TRADING_DAYS) if len(downside) > 0 else 0.0
    sortino = (cagr - rf_annual) / down_std if down_std > 0 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    trough = drawdown.idxmin()
    max_dd = float(drawdown.loc[trough])
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    return {
        "Final Equity": f"${equity.iloc[-1]:,.2f}",
        "Total Return": f"{total_ret:.2%}",
        "CAGR": f"{cagr:.2%}",
        "Ann. Vol": f"{ann_vol:.2%}",
        "Sharpe": f"{sharpe:.2f}",
        "Sortino": f"{sortino:.2f}",
        "Max Drawdown": f"{max_dd:.2%}",
        "Calmar": f"{calmar:.2f}",
    }

def run_unified_backtest(
    df: pd.DataFrame, config: CombinedConfig, export_outputs: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, list[TradeRecord]]:
    """
    Runs 4 strategies side-by-side:
      1. Combined (Your Vol-Trend + CVERI) : (Close > 200D SMA & 52D Mom > 0) * VolTarget + CVERI Rebounds + 15D Bridge
      2. Original Vol-Trend (Your Script) : Exact (Close > 200D SMA & 52D Mom > 0) * clip(target_vol/realized_vol, 0, max_lev)
      3. Standalone CVERI                 : Pure Tactical Capitulation Rebounds + T-Bills
      4. Pure Buy & Hold                  : 100% Long Benchmark
    """
    data = df.dropna(subset=["SMA", "Momentum", "RealizedVol", "ATR_14"]).copy()
    n = len(data)
    dates = data.index
    opens = data["Open"].to_numpy()
    lows = data["Low"].to_numpy()
    closes = data["Close"].to_numpy()
    vix_arr = data["VIX"].to_numpy()
    z_arr = data["Z_Score"].to_numpy()
    atr_arr = data["ATR_14"].to_numpy()
    trend_arr = data["Trend_On"].to_numpy()
    vol_wt_arr = data["Vol_Target_Weight"].to_numpy()
    cveri_arr = data["CVERI_Score"].to_numpy()
    sig_arr = data["CVERI_Signal"].to_numpy()

    one_way_cost = config.transaction_cost_bps / 10_000.0
    rf_daily = (1.0 + config.risk_free_rate) ** (1.0 / TRADING_DAYS) - 1.0

    # ----------------------------------------------------------------------
    # 1. COMBINED STRATEGY STATE (YOUR VOL-TREND + CVERI OVERLAY)
    # ----------------------------------------------------------------------
    comb_equity = np.zeros(n)
    comb_equity[0] = config.initial_capital
    comb_shares = 0.0
    comb_cash = config.initial_capital
    active_regime = "INIT"
    current_weight = 0.0

    tac_active = False
    tac_days_held = 0
    tac_is_bear = False
    tac_stop_px = np.nan
    bridge_rem = 0

    trades: list[TradeRecord] = []
    trade_id = 0
    open_leg: dict | None = None
    regime_history: list[str] = []
    weight_history: list[float] = []

    def close_open_leg(exit_dt: pd.Timestamp, raw_exit_px: float, reason: str, port_eq: float) -> None:
        nonlocal open_leg, trade_id
        if open_leg is None:
            return
        net_exit_px = raw_exit_px * (1.0 - one_way_cost)
        exit_notional = open_leg["shares"] * net_exit_px
        pnl_dollars = exit_notional - open_leg["entry_notional"]
        pnl_pct = (pnl_dollars / open_leg["entry_notional"]) * 100.0 if open_leg["entry_notional"] > 0 else 0.0
        hold_d = max(1, int(np.busday_count(open_leg["entry_dt"].strftime("%Y-%m-%d"), exit_dt.strftime("%Y-%m-%d"))))
        trade_id += 1
        trades.append(
            TradeRecord(
                trade_id=trade_id,
                strategy="Combined (Vol-Trend + CVERI)",
                trade_type=open_leg["trade_type"],
                regime=open_leg["regime"],
                entry_date=open_leg["entry_dt"].strftime("%Y-%m-%d"),
                exit_date=exit_dt.strftime("%Y-%m-%d"),
                hold_days=hold_d,
                entry_price=round(open_leg["entry_px"], 4),
                exit_price=round(net_exit_px, 4),
                target_weight=round(open_leg["weight"], 4),
                shares=round(open_leg["shares"], 6),
                entry_notional=round(open_leg["entry_notional"], 2),
                exit_notional=round(exit_notional, 2),
                net_pnl_dollars=round(pnl_dollars, 2),
                net_pnl_pct=round(pnl_pct, 4),
                entry_vix=round(open_leg["entry_vix"], 2),
                entry_cveri=round(open_leg["entry_cveri"], 2),
                exit_reason=reason,
                equity_after_exit=round(port_eq, 2),
            )
        )
        open_leg = None

    # Standalone CVERI state
    sa_equity = np.zeros(n)
    sa_equity[0] = config.initial_capital
    sa_shares = 0.0
    sa_cash = config.initial_capital
    sa_active = False
    sa_days = 0
    sa_stop = np.nan

    for i in range(n):
        dt = dates[i]
        exec_px = closes[i] if config.execution_mode == "moc_1605" else (opens[i] if i > 0 else closes[i])

        if i > 0:
            if comb_cash > 0:
                comb_cash *= 1.0 + rf_daily
            if sa_cash > 0:
                sa_cash *= 1.0 + rf_daily

        # A. Tactical CVERI Exits
        stop_triggered = False
        tac_exit_reason = ""
        if tac_active:
            tac_days_held += 1
            if tac_is_bear and lows[i] <= tac_stop_px:
                stop_triggered = True
                tac_exit_reason = "Bear ATR Stop-Loss"
                tac_active = False
                bridge_rem = 0
            elif tac_days_held >= 1 and z_arr[i] >= config.profit_target_z:
                tac_exit_reason = "Mean-Reversion Target"
                tac_active = False
                bridge_rem = config.post_cveri_bridge_days if vix_arr[i] <= config.max_vix_for_rebound else 0
            elif tac_days_held >= config.max_hold_days:
                tac_exit_reason = f"Time Exit ({config.max_hold_days}D)"
                tac_active = False
                bridge_rem = config.post_cveri_bridge_days if vix_arr[i] <= config.max_vix_for_rebound else 0

        # B. Tactical CVERI Entries
        new_cveri_entry = False
        if not tac_active and not stop_triggered and sig_arr[i] == 1:
            tac_active = True
            tac_days_held = 0
            tac_is_bear = trend_arr[i] == 0
            tac_stop_px = exec_px - config.bear_atr_stop_mult * atr_arr[i]
            bridge_rem = 0
            new_cveri_entry = True

        # C. Resolve Active Regime & Target Weight
        if stop_triggered:
            next_regime = "OFF-TREND CASH (STOP-OUT)"
            next_weight = 0.0
        elif tac_active:
            if trend_arr[i] == 1:
                next_regime = "TREND + CVERI BOOST"
                next_weight = min(config.max_leverage, max(vol_wt_arr[i], config.bull_cveri_floor_weight))
            else:
                next_regime = "BEAR + CVERI REBOUND"
                next_weight = min(config.max_leverage, config.bear_cveri_weight)
        elif trend_arr[i] == 1:
            bridge_rem = 0
            next_regime = "VOL-TARGETED TREND CORE"
            if active_regime == "VOL-TARGETED TREND CORE" and abs(vol_wt_arr[i] - current_weight) < config.rebalance_deadband:
                next_weight = current_weight
            else:
                next_weight = vol_wt_arr[i]
        elif bridge_rem > 0 and vix_arr[i] <= config.max_vix_for_rebound:
            next_regime = "POST-CVERI BRIDGE"
            next_weight = min(config.max_leverage, config.post_cveri_bridge_weight)
            bridge_rem -= 1
        else:
            bridge_rem = 0
            next_regime = "OFF-TREND CASH (T-BILLS)"
            next_weight = 0.0

        mtm_px = tac_stop_px if stop_triggered else exec_px
        port_eq = comb_cash + comb_shares * mtm_px

        keep_unified_rebound = (
            tac_active
            and not new_cveri_entry
            and open_leg is not None
            and open_leg["trade_type"] == "Tactical CVERI Rebound"
        )
        regime_changed = (next_regime != active_regime) or new_cveri_entry or (i == n - 1)
        weight_shifted = abs(next_weight - current_weight) >= config.rebalance_deadband

        if (regime_changed or weight_shifted) and not keep_unified_rebound:
            if open_leg is not None:
                reason = tac_exit_reason if tac_exit_reason else ("End of Sample" if i == n - 1 else f"Shift -> {next_regime}")
                close_open_leg(dt, mtm_px, reason, port_eq)

            if comb_shares > 0:
                comb_cash += comb_shares * mtm_px * (1.0 - one_way_cost)
                comb_shares = 0.0

            port_eq = comb_cash
            if next_weight > 0.0 and i < n - 1:
                gross_notional = port_eq * next_weight
                fill_px = exec_px * (1.0 + one_way_cost)
                comb_shares = gross_notional / fill_px
                comb_cash = port_eq - gross_notional
                t_type = "Tactical CVERI Rebound" if tac_active else "Vol-Trend / Bridge Core"
                open_leg = {
                    "trade_type": t_type,
                    "regime": next_regime,
                    "entry_dt": dt,
                    "entry_px": fill_px,
                    "weight": next_weight,
                    "shares": comb_shares,
                    "entry_notional": gross_notional,
                    "entry_vix": vix_arr[i],
                    "entry_cveri": cveri_arr[i],
                }
        elif keep_unified_rebound and abs(next_weight - current_weight) > 1e-4:
            target_notional = port_eq * next_weight
            delta_notional = target_notional - (comb_shares * exec_px)
            if delta_notional > 0:
                comb_shares += delta_notional / (exec_px * (1.0 + one_way_cost))
                comb_cash -= delta_notional
            elif delta_notional < 0:
                shares_sold = abs(delta_notional) / exec_px
                comb_shares -= shares_sold
                comb_cash += shares_sold * exec_px * (1.0 - one_way_cost)

        active_regime = next_regime
        current_weight = next_weight
        comb_equity[i] = comb_cash + comb_shares * closes[i]
        regime_history.append(active_regime)
        weight_history.append(current_weight)

        # Standalone CVERI update
        if sa_active:
            sa_days += 1
            if lows[i] <= sa_stop:
                sa_cash += sa_shares * sa_stop * (1.0 - one_way_cost)
                sa_shares = 0.0
                sa_active = False
            elif z_arr[i] >= config.profit_target_z or sa_days >= config.max_hold_days:
                sa_cash += sa_shares * exec_px * (1.0 - one_way_cost)
                sa_shares = 0.0
                sa_active = False

        if not sa_active and sig_arr[i] == 1:
            sa_active = True
            sa_days = 0
            sa_stop = exec_px - config.bear_atr_stop_mult * atr_arr[i]
            gross = sa_cash * min(config.max_leverage, config.bear_cveri_weight)
            sa_shares = gross / (exec_px * (1.0 + one_way_cost))
            sa_cash -= gross

        sa_equity[i] = sa_cash + sa_shares * closes[i]

    # ----------------------------------------------------------------------
    # 2. YOUR ORIGINAL VOL-TREND STRATEGY (FIXED: STRICT ZERO LOOK-AHEAD SHIFT(1))
    # ----------------------------------------------------------------------
    # Signal is measured at day t's close (16:05 ET) and earns day t+1's close-to-close return.
    daily_ret = data["Close"].pct_change().fillna(0.0)
    orig_weight_close = data["Vol_Target_Weight"].where(data["Trend_On"] == 1, 0.0)
    orig_pos = orig_weight_close.shift(1).fillna(0.0)
    orig_turnover = orig_pos.diff().abs().fillna(orig_pos.abs())
    orig_cost = orig_turnover * one_way_cost
    orig_ret = orig_pos * daily_ret - orig_cost
    data["Original_VolTrend_Equity"] = config.initial_capital * (1.0 + orig_ret).cumprod()

    # ----------------------------------------------------------------------
    # 3. BENCHMARK: PURE BUY & HOLD
    # ----------------------------------------------------------------------
    data["Combined_Equity"] = comb_equity
    data["Standalone_CVERI_Equity"] = sa_equity
    data["BuyHold_Equity"] = config.initial_capital * (1.0 + daily_ret).cumprod()
    data["Active_Regime"] = regime_history
    data["Position"] = weight_history

    summary = pd.DataFrame(
        {
            "Combined (Vol-Trend + CVERI)": compute_metrics(data["Combined_Equity"], config.risk_free_rate),
            "Your Original Vol-Trend": compute_metrics(data["Original_VolTrend_Equity"], config.risk_free_rate),
            "Standalone CVERI": compute_metrics(data["Standalone_CVERI_Equity"], config.risk_free_rate),
            "Pure Buy & Hold": compute_metrics(data["BuyHold_Equity"], config.risk_free_rate),
        }
    ).T

    if export_outputs:
        slug = config.equity_ticker.upper().replace("^", "").replace("/", "_").replace("-", "_")
        if config.tag:
            safe_tag = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in config.tag)
            slug = f"{slug}_{safe_tag}"

        trades_path = config.outdir / f"{slug}_combined_trade_history.csv"
        daily_path = config.outdir / f"{slug}_combined_backtest_daily.csv"
        stats_path = config.outdir / f"{slug}_combined_backtest_stats.csv"

        if trades:
            pd.DataFrame([asdict(t) for t in trades]).to_csv(trades_path, index=False)
        data.to_csv(daily_path, index_label="Date")
        summary.to_csv(stats_path)
        print(f"[EXPORT] Saved {len(trades)} trades -> {trades_path}")
        print(f"[EXPORT] Saved daily log -> {daily_path}")

        if config.make_chart:
            os.environ.setdefault("MPLCONFIGDIR", str((config.outdir / "matplotlib-cache").resolve()))
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            chart_path = config.outdir / f"{slug}_combined_equity_curve.png"
            fig, axes = plt.subplots(3, 1, figsize=(13, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1, 1]})
            axes[0].plot(data.index, data["Combined_Equity"], label="Combined (Vol-Trend + CVERI)", linewidth=1.9, color="#00A878")
            axes[0].plot(data.index, data["Original_VolTrend_Equity"], label="Your Original Vol-Trend", linewidth=1.4, color="#26547C", alpha=0.85)
            axes[0].plot(data.index, data["BuyHold_Equity"], label="Pure Buy & Hold", linewidth=1.2, color="#8D99AE", linestyle="--")
            axes[0].set_title(f"{config.equity_ticker.upper()} Combined (Vol-Trend + CVERI) vs Original Vol-Trend & Buy & Hold")
            axes[0].set_ylabel("Equity ($)")
            axes[0].grid(True, alpha=0.25)
            axes[0].legend()

            dd_comb = data["Combined_Equity"] / data["Combined_Equity"].cummax() - 1.0
            dd_orig = data["Original_VolTrend_Equity"] / data["Original_VolTrend_Equity"].cummax() - 1.0
            axes[1].fill_between(data.index, dd_comb, 0, color="#00A878", alpha=0.35, label="Combined DD")
            axes[1].plot(data.index, dd_orig, color="#B23A48", linewidth=0.9, alpha=0.75, label="Original DD")
            axes[1].set_ylabel("Drawdown")
            axes[1].grid(True, alpha=0.25)
            axes[1].legend(loc="lower left")

            axes[2].plot(data.index, data["Position"], color="#26547C", linewidth=1.1)
            axes[2].set_ylabel("Exposure (x)")
            axes[2].set_xlabel("Date")
            axes[2].grid(True, alpha=0.25)

            fig.tight_layout()
            fig.savefig(chart_path, dpi=160)
            plt.close(fig)
            print(f"[EXPORT] Saved 3-panel chart -> {chart_path}")

    return data, summary, trades

def parse_args() -> CombinedConfig:
    parser = argparse.ArgumentParser(description="Backtest Combined Vol-Targeted Trend + CVERI Rebound Strategy.")
    parser.add_argument("--ticker", default="^GSPC", help="Ticker to backtest, e.g. ^GSPC, SPY, QQQ.")
    parser.add_argument("--vix", default="^VIX", help="Volatility index ticker (default: ^VIX).")
    parser.add_argument("--start", default="2004-01-01", help="Start date, YYYY-MM-DD.")
    parser.add_argument("--end", default="2026-11-24", help="End date, YYYY-MM-DD.")
    parser.add_argument("--sma-window", type=int, default=200, help="Trend moving average window (default: 200).")
    parser.add_argument("--momentum-window", type=int, default=52, help="Momentum lookback window (default: 52).")
    parser.add_argument("--vol-window", type=int, default=20, help="Realized volatility lookback window (default: 20).")
    parser.add_argument("--target-vol", type=float, default=0.24, help="Annualized volatility target (default: 0.24).")
    parser.add_argument("--max-leverage", type=float, default=1.5, help="Maximum gross exposure (default: 1.5).")
    parser.add_argument("--cost-bps", type=float, default=1.0, help="One-way transaction cost in bps (default: 1.0).")
    parser.add_argument("--exec-mode", choices=["moc_1605", "next_open"], default="moc_1605")
    parser.add_argument("--outdir", type=Path, default=Path("outputs"), help="Output directory.")
    parser.add_argument("--tag", default="", help="Optional suffix for output filenames.")
    parser.add_argument("--no-chart", action="store_true", help="Disable PNG chart generation.")
    args = parser.parse_args()

    return CombinedConfig(
        equity_ticker=args.ticker.upper(),
        vix_ticker=args.vix.upper(),
        start_date=args.start,
        end_date=args.end,
        sma_window=args.sma_window,
        momentum_window=args.momentum_window,
        vol_window=args.vol_window,
        target_vol=args.target_vol,
        max_leverage=args.max_leverage,
        transaction_cost_bps=args.cost_bps,
        execution_mode=args.exec_mode,
        outdir=args.outdir,
        make_chart=not args.no_chart,
        tag=args.tag,
    )

def main() -> None:
    config = parse_args()
    raw_df = load_real_market_data(config)
    ind_df = compute_indicators(raw_df, config)

    # 1. Full Sample (2004 - 2026)
    full_res, full_summary, full_trades = run_unified_backtest(ind_df, config, export_outputs=True)

    print("\n" + "=" * 112)
    print(f"22-YEAR UNIFIED BACKTEST ({config.equity_ticker} + {config.vix_ticker}): {full_res.index[0].strftime('%Y-%m-%d')} to {full_res.index[-1].strftime('%Y-%m-%d')}")
    print(f"Params: SMA={config.sma_window} | Mom={config.momentum_window} | TargetVol={config.target_vol:.2f} | MaxLev={config.max_leverage:.1f}x | Cost={config.transaction_cost_bps}bps")
    print("=" * 112)
    print("[1] 4-STRATEGY PERFORMANCE COMPARISON (2004 - 2026 FULL SAMPLE | ZERO LOOK-AHEAD)")
    print("-" * 112)
    print(full_summary.to_string())

    # 2. Recent 10-Year Sub-Period (2016-11-23 to 2026-11-23)
    sub_10y = ind_df.loc["2016-01-01":].copy()
    res_10y, summary_10y, _ = run_unified_backtest(sub_10y, config, export_outputs=False)
    res_10y = res_10y.loc["2016-11-23":]

    print("\n" + "-" * 112)
    print(f"[2] 10-YEAR SUB-PERIOD COMPARISON: {res_10y.index[0].strftime('%Y-%m-%d')} to {res_10y.index[-1].strftime('%Y-%m-%d')}")
    print("-" * 112)
    print(summary_10y.to_string())

    # 3. Tactical CVERI Rebound Signals Audit
    cveri_trades = [t for t in full_trades if t.trade_type == "Tactical CVERI Rebound"]
    wins = sum(1 for t in cveri_trades if t.net_pnl_pct > 0)
    win_rate = (wins / len(cveri_trades) * 100.0) if cveri_trades else 0.0
    avg_ret = float(np.mean([t.net_pnl_pct for t in cveri_trades])) if cveri_trades else 0.0

    print("\n" + "-" * 112)
    print(f"[3] TACTICAL CVERI REBOUND SIGNALS (22-YEAR TOTAL: {len(cveri_trades)} | WIN RATE: {win_rate:.2f}% | AVG: {avg_ret:+.2f}%)")
    print("-" * 112)
    for t in cveri_trades[-12:]:
        print(
            f"Entry: {t.entry_date} @ {t.entry_price:8.2f} | Exit: {t.exit_date} @ {t.exit_price:8.2f} | "
            f"PnL: {t.net_pnl_pct:+6.2f}% | CVERI: {t.entry_cveri:5.1f} | {t.regime} -> {t.exit_reason}"
        )

    # 4. Live 16:05 ET Execution Action Readout
    latest = full_res.iloc[-1]
    latest_dt = full_res.index[-1].strftime("%Y-%m-%d")
    print("\n" + "-" * 112)
    print(f"[4] LIVE 16:05 ET EXECUTION SUMMARY (AS OF {latest_dt} CLOSE)")
    print("-" * 112)
    print(f"Index Close / {config.sma_window}D SMA / {config.momentum_window}D Mom : {latest['Close']:,.2f} / {latest['SMA']:,.2f} / {latest['Momentum']:+.2%}")
    print(f"Realized {config.vol_window}D Vol / CBOE VIX       : {latest['RealizedVol']:.2%} / {latest['VIX']:.2f}")
    print(f"CVERI Score / Signal              : {latest['CVERI_Score']:.2f} / {int(latest['CVERI_Signal'])}")
    print(f"Active Regime & Target Exposure   : {latest['Active_Regime']} -> {latest['Position']*100:.1f}% Equity Exposure")
    print("=" * 112)

if __name__ == "__main__":
    main()


