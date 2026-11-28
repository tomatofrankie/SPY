# Telegram Strategy Notifier (tg.py)

import telegram
import asyncio
from datetime import datetime
import pandas as pd
import config
import os

def _portfolio_holdings(portfolio_path='portfolio.csv'):
    holdings = []
    if os.path.exists(portfolio_path):
        try:
            df_port = pd.read_csv(portfolio_path)
            if not df_port.empty:
                holdings = df_port.to_dict('records')
        except Exception as e:
            print(f"⚠️ Could not read portfolio: {e}")
    return holdings

def _strategy_message(strategy_signal, portfolio_path='portfolio.csv'):
    if strategy_signal is None:
        return "Strategy Daily Check: no signal available."

    action = str(strategy_signal.get('Action', 'HOLD')).upper()
    ticker = str(strategy_signal.get('Ticker', 'N/A'))
    close = float(strategy_signal.get('Close', 0.0))
    current_weight = float(strategy_signal.get('CurrentWeight', 0.0))
    target_weight = float(strategy_signal.get('TargetWeight', 0.0))
    delta = float(strategy_signal.get('DeltaWeight', 0.0))
    trade_value = float(strategy_signal.get('TradeValue', 0.0))
    trade_shares = float(strategy_signal.get('TradeShares', 0.0))
    date_label = str(strategy_signal.get('Date', datetime.now().strftime('%Y-%m-%d')))

    # Extended fields from Unified Dual-Regime + CVERI daily check script
    regime = str(strategy_signal.get('Regime', 'N/A'))
    cveri_score = float(strategy_signal.get('CVERIScore', 0.0))
    vix_val = float(strategy_signal.get('VIX', 0.0))
    ext_limit = float(strategy_signal.get('ExtLimitPrice', close))
    stop_loss = float(strategy_signal.get('StopLoss', 0.0))
    stop_loss_pct = float(strategy_signal.get('StopLossPct', 0.0))
    stop_loss_summary = str(
        strategy_signal.get(
            'StopLossSummary',
            f"${stop_loss:.2f} ({stop_loss_pct:+.2f}%)" if stop_loss > 0 else "None (100% Cash)"
        )
    )
    reason = str(strategy_signal.get('Reason', ''))

    if action == 'BUY':
        action_emoji = '🟢'
    elif action == 'SELL':
        action_emoji = '🔴'
    else:
        return False

    message = (
        f"{date_label}\n"
        f"{action_emoji} Strategy Daily Check\n"
        f"Ticker: {ticker}\n"
        f"Regime: {regime}\n"
        f"Action: {action}\n"
        f"Current Weight: {current_weight:.2%}\n"
        f"Target Weight: {target_weight:.2%}\n"
        f"Delta: {delta:+.2%}\n"
        f"Close: ${close:.2f} (Limit: ${ext_limit:.2f})\n"
        f"Stop Loss: {stop_loss_summary}\n"
        f"Trade Value: ${trade_value:,.2f}\n"
        f"Trade Shares: {trade_shares:,.2f}\n"
        f"CVERI / VIX: {cveri_score:.1f} / {vix_val:.2f}\n"
    )
    if reason:
        message += f"Reason: {reason}\n"
    return message

async def send_to_channel(portfolio_path='portfolio.csv', strategy_signal=None):
    """
    Send either a strategy-specific daily check summary or the older generic watchlist format.
    """
    bot = telegram.Bot(token=config.API_KEY)

    if strategy_signal is not None:
        message = _strategy_message(strategy_signal, portfolio_path)
        if message == False:
            print("⚠️ No valid action to send. Skipping notification.")
            return
        await bot.send_message(chat_id=config.CHANNEL_ID, text=message)
        print("✅ Strategy notification sent successfully.")
        return


