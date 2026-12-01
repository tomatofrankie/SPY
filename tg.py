# Telegram Strategy Notifier (tg.py)

import asyncio
from datetime import datetime
import os
import pandas as pd
import telegram

try:
    from dotenv import load_dotenv
    load_dotenv()  # Loads .env locally in VS Code; safely skipped on GitHub Actions
except ImportError:
    pass

try:
    import config
except ImportError:
    config = None

API_KEY = os.environ.get("API_KEY") or getattr(config, "API_KEY", None)
print(API_KEY,type(API_KEY)
CHANNEL_ID = os.environ.get("CHANNEL_ID") or getattr(config, "CHANNEL_ID", None)

def _portfolio_holdings(portfolio_path="portfolio.csv"):
    holdings = []
    if os.path.exists(portfolio_path):
        try:
            df_port = pd.read_csv(portfolio_path)
            if not df_port.empty:
                holdings = df_port.to_dict("records")
        except Exception as e:
            print(f"⚠️ Could not read portfolio: {e}")
    return holdings

def _strategy_message(strategy_signal, portfolio_path="portfolio.csv"):
    if strategy_signal is None:
        return "⚪ Strategy Daily Check: no signal available."

    action = str(strategy_signal.get("Action", "HOLD")).upper()
    ticker = str(strategy_signal.get("Ticker", "N/A"))
    close = float(strategy_signal.get("Close", 0.0))
    current_weight = float(strategy_signal.get("CurrentWeight", 0.0))
    target_weight = float(strategy_signal.get("TargetWeight", 0.0))
    delta = float(strategy_signal.get("DeltaWeight", 0.0))
    trade_value = float(strategy_signal.get("TradeValue", 0.0))
    trade_shares = float(strategy_signal.get("TradeShares", 0.0))
    date_label = str(strategy_signal.get("Date", datetime.now().strftime("%Y-%m-%d")))

    regime = str(strategy_signal.get("Regime", "N/A"))
    cveri_score = float(strategy_signal.get("CVERIScore", 0.0))
    vix = float(strategy_signal.get("VIX", 0.0))
    ext_limit = float(strategy_signal.get("ExtLimitPrice", close))
    stop_summary = str(strategy_signal.get("StopLossSummary", "None"))
    reason = str(strategy_signal.get("Reason", ""))

    # Short daily heartbeat message when no rebalance/trade is needed
    if action not in ("BUY", "SELL"):
        return (
            f"⚪ {date_label} | {ticker}: HOLD ({current_weight:.0%} -> {target_weight:.0%})\n"
            f"Close: ${close:.2f} | Regime: {regime}\n"
            f"Stop Loss: {stop_summary}"
        )

    action_emoji = "🟢" if action == "BUY" else "🔴"

    message = (
        f"{date_label}\n"
        f"{action_emoji} Strategy Daily Check\n"
        f"Ticker: {ticker}\n"
        f"Action: {action}\n"
        f"Regime: {regime}\n"
        f"Current Weight: {current_weight:.2%}\n"
        f"Target Weight: {target_weight:.2%}\n"
        f"Delta: {delta:+.2%}\n"
        f"Close: ${close:.2f} (EXT Limit: ${ext_limit:.2f})\n"
        f"Stop Loss: {stop_summary}\n"
        f"Trade Value: ${trade_value:,.2f}\n"
        f"Trade Shares: {trade_shares:,.2f}\n"
        f"CVERI / VIX: {cveri_score:.1f} / {vix:.2f}\n"
    )
    if reason:
        message += f"Reason: {reason}\n"

    return message

async def send_to_channel(portfolio_path="portfolio.csv", strategy_signal=None):
    """
    Send a daily strategy check notification to Telegram:
    - Full execution & stop-loss details on BUY / SELL days.
    - Short 3-line status summary on HOLD days.
    """
    bot = telegram.Bot(token=API_KEY)

    if strategy_signal is not None:
        message = _strategy_message(strategy_signal, portfolio_path)
        await bot.send_message(chat_id=CHANNEL_ID, text=message)
        print("✅ Strategy notification sent successfully.")
        return "File Sent"


