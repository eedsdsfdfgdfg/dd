"""
Бот реального времени — та же стратегия, что и бэктест.
Управление через Telegram.
API ключи и токен TG из .env.
"""

import os
import sys
import time
import json
import threading
import traceback
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import pandas as pd
import numpy as np
from datetime import datetime

try:
    from binance.um_futures import UMFutures
    from binance.websocket.um_futures.websocket_client import UMFuturesWebsocketClient
except ImportError:
    print("Установи: pip install binance-futures-connector")
    sys.exit(1)

try:
    from telegram import Update
    from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes
    from telegram.request import HTTPXRequest
    from telegram.error import NetworkError, TimedOut
except ImportError:
    print("Установи: pip install python-telegram-bot")
    sys.exit(1)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


SYMBOL = "BTCUSDT"
INTERVAL = "5m"
MA_PERIOD = 50
MA_TREND = 200
SWING_LOOKBACK = 20
RISK_PCT = 0.02
PROFIT_PCT = 0.06
MAX_POSITION_PCT = 1.0
RECV_WINDOW = 60000


class BotState:
    def __init__(self):
        self.trading_enabled = True
        self.bot_stop_requested = False
        self.in_position = False
        self.position_qty = 0.0
        self.entry_price = 0.0
        self.entry_stop = 0.0
        self.last_trade_msg = ""
        self.lock = threading.Lock()
        self.client: UMFutures | None = None
        self.symbol_info: dict | None = None
        self.ws_ref: list = []
        self.trading_started = False
        self.last_kline_time: float = 0.0
        self.alert_chat_id: str | None = None


state = BotState()

WS_RECONNECT_WAIT = 5  # секунд перед переподключением
WS_STALE_TIMEOUT = 150  # 2.5 мин без данных = переподключение


def _stop_ws() -> None:
    """Останавливает WebSocket и очищает ссылку."""
    with state.lock:
        refs = list(state.ws_ref)
        state.ws_ref.clear()
    for ws in refs:
        try:
            ws.stop()
        except Exception:
            pass


def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(window=period).mean()


def get_klines(client: UMFutures, limit: int = 300) -> pd.DataFrame:
    r = client.klines(SYMBOL, INTERVAL, limit=limit)
    df = pd.DataFrame(r, columns=[
        "Open_time", "Open", "High", "Low", "Close", "Volume",
        "Close_time", "Quote_volume", "Trades", "Taker_buy_base",
        "Taker_buy_quote", "Ignore",
    ])
    df["Open_time"] = pd.to_datetime(df["Open_time"], unit="ms")
    df = df.set_index("Open_time")
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = df[col].astype(float)
    return df[["Open", "High", "Low", "Close", "Volume"]]


def check_entry_signal(df: pd.DataFrame) -> tuple[bool, float | None]:
    df = df.copy()
    df["MA"] = sma(df["Close"], MA_PERIOD)
    df["MA_trend"] = sma(df["Close"], MA_TREND)
    df["Swing_low"] = df["Low"].rolling(window=SWING_LOOKBACK, min_periods=SWING_LOOKBACK).min().shift(1)
    df = df.dropna(subset=["MA", "MA_trend", "Swing_low"])
    if len(df) < 2:
        return False, None
    row, prev = df.iloc[-1], df.iloc[-2]
    crossover = row["Close"] > row["MA"] and prev["Close"] <= prev["MA"]
    uptrend = row["Close"] > row["MA_trend"]
    swing_ok = row["Swing_low"] < row["Close"] and (row["Close"] - row["Swing_low"]) / row["Close"] > 0.001
    if crossover and uptrend and swing_ok:
        return True, float(row["Swing_low"])
    return False, None


def check_exit_signal(df: pd.DataFrame) -> bool:
    df = df.copy()
    df["MA"] = sma(df["Close"], MA_PERIOD)
    df = df.dropna(subset=["MA"])
    if len(df) < 2:
        return False
    row, prev = df.iloc[-1], df.iloc[-2]
    return row["Close"] < row["MA"] and prev["Close"] >= prev["MA"]


def get_quantity_info(client: UMFutures, price: float, swing_low: float) -> tuple[float, float]:
    acc = client.balance(recvWindow=RECV_WINDOW)
    usdt = next((b for b in acc if b["asset"] == "USDT"), None)
    equity = float(usdt["balance"]) if usdt else 0
    risk_amount = equity * RISK_PCT
    risk_per_unit = (price - swing_low) / price
    if risk_per_unit <= 0.001:
        return 0, 0
    pos_value_usd = min(risk_amount / risk_per_unit, equity * MAX_POSITION_PCT)
    qty_btc = pos_value_usd / price
    return qty_btc, equity


def round_qty(qty: float, symbol_info: dict) -> float:
    for f in symbol_info.get("filters", []):
        if f["filterType"] == "LOT_SIZE":
            step = float(f["stepSize"])
            q = int(qty / step) * step
            return round(q, 8)
    return round(qty, 5)


def get_status_text() -> str:
    if not state.client:
        return "API ключи не заданы. Отправь /setkeys"
    try:
        acc = state.client.balance(recvWindow=RECV_WINDOW)
        usdt = next((b for b in acc if b["asset"] == "USDT"), None)
        bal = float(usdt["balance"]) if usdt else 0
        avail = float(usdt["availableBalance"]) if usdt else 0
        pos = state.client.get_position_risk(symbol=SYMBOL, recvWindow=RECV_WINDOW)
        long_pos = next((p for p in pos if float(p.get("positionAmt", 0)) > 0), None)
    except Exception as e:
        return f"Ошибка: {e}"
    mode = "🟢 Торгует" if state.trading_enabled else "🔴 На паузе"
    lines = [
        f"{mode}",
        f"Баланс: ${bal:.2f}",
        f"Доступно: ${avail:.2f}",
        "",
        f"Позиция: {'Да' if state.in_position else 'Нет'}",
    ]
    if long_pos:
        amt = float(long_pos["positionAmt"])
        entry = float(long_pos["entryPrice"])
        pnl = float(long_pos.get("unrealizedProfit", 0))
        lines.append(f"  • {amt} BTC @ {entry:.2f}")
        lines.append(f"  • PnL: ${pnl:.2f}")
    if state.last_trade_msg:
        lines.append("")
        lines.append(f"Последнее: {state.last_trade_msg}")
    return "\n".join(lines)


def save_keys_to_env(api_key: str, api_secret: str) -> None:
    """Сохраняет API ключи в .env, чтобы не вводить после перезапуска."""
    env_path = Path(__file__).resolve().parent / ".env"
    lines: list[str] = []
    if env_path.exists():
        try:
            lines = env_path.read_text(encoding="utf-8").splitlines(keepends=True)
        except Exception:
            pass
    updated = {"BINANCE_API_KEY": api_key, "BINANCE_API_SECRET": api_secret}
    found = {k: False for k in updated}
    new_lines: list[str] = []
    for line in lines:
        matched = False
        for key, val in updated.items():
            if line.strip().startswith(key + "="):
                new_lines.append(f"{key}={val}\n")
                found[key] = True
                matched = True
                break
        if not matched:
            new_lines.append(line)
    for key, val in updated.items():
        if not found[key]:
            new_lines.append(f"{key}={val}\n")
    try:
        env_path.write_text("".join(new_lines), encoding="utf-8")
    except Exception as e:
        print(f"Не удалось сохранить ключи в .env: {e}")


def allowed_user(user_id: int) -> bool:
    ids_str = os.getenv("TELEGRAM_ALLOWED_IDS", "").strip()
    if not ids_str:
        return True
    return str(user_id) in [x.strip() for x in ids_str.split(",")]


async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_alert_chat(update.effective_chat.id)
    if not allowed_user(update.effective_user.id):
        await update.message.reply_text("Нет доступа.")
        return
    with state.lock:
        state.trading_enabled = True
    txt = "🤖 Бот запущен.\n\n" + get_status_text()
    txt += "\n\n/setkeys — ввести API ключи\n/status — проверить\n/stop — остановить"
    await update.message.reply_text(txt)


async def cmd_status(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_alert_chat(update.effective_chat.id)
    if not allowed_user(update.effective_user.id):
        return
    await update.message.reply_text("✅ Бот работает\n\n" + get_status_text())


async def cmd_setkeys(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_alert_chat(update.effective_chat.id)
    if not allowed_user(update.effective_user.id):
        return
    context.user_data["awaiting"] = "key"
    await update.message.reply_text("Отправь API ключ (Key):")


async def handle_text(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_alert_chat(update.effective_chat.id)
    if not allowed_user(update.effective_user.id):
        return
    awaiting = context.user_data.get("awaiting")
    if not awaiting:
        return
    text = (update.message.text or "").strip()
    if not text:
        return
    if awaiting == "key":
        context.user_data["api_key"] = text
        context.user_data["awaiting"] = "secret"
        await update.message.reply_text("Отправь API секрет (Secret):")
        return
    if awaiting == "secret":
        context.user_data["api_secret"] = text
        context.user_data["awaiting"] = None
        api_key = context.user_data.pop("api_key", "")
        api_secret = context.user_data.pop("api_secret", "")
        try:
            client = UMFutures(key=api_key, secret=api_secret)
            client.balance(recvWindow=RECV_WINDOW)
            exchange_info = client.exchange_info()
            symbol_info = next((s for s in exchange_info["symbols"] if s["symbol"] == SYMBOL), None)
            if not symbol_info:
                await update.message.reply_text("Символ не найден.")
                return
            with state.lock:
                state.client = client
                state.symbol_info = symbol_info
            save_keys_to_env(api_key, api_secret)
            if not state.trading_started:
                state.trading_started = True
                t = threading.Thread(target=run_trading_loop, args=(client, symbol_info), daemon=True)
                t.start()
                time.sleep(1)
            await update.message.reply_text("✅ Ключи сохранены. Торговля запущена.\n\n" + get_status_text())
        except Exception as e:
            await update.message.reply_text(f"❌ Ошибка: {e}\nПроверь ключи и попробуй снова: /setkeys")


async def cmd_stop(update: Update, context: ContextTypes.DEFAULT_TYPE):
    _set_alert_chat(update.effective_chat.id)
    if not allowed_user(update.effective_user.id):
        return
    state.bot_stop_requested = True
    await update.message.reply_text("🛑 Остановка бота...")


async def handle_telegram_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Логирует сетевые ошибки Telegram без полного traceback."""
    err = context.error
    if isinstance(err, (NetworkError, TimedOut)):
        print(f"[{datetime.now()}] Сеть Telegram: {err.__class__.__name__}. Повтор через ~30 сек.")
    else:
        print(f"[{datetime.now()}] Telegram ошибка: {err}")


def run_trading(ws_ref: list, client: UMFutures, symbol_info: dict):
    df_lock = threading.Lock()
    klines_df: pd.DataFrame | None = None

    def on_kline(_, msg):
        nonlocal klines_df
        state.last_kline_time = time.time()
        if isinstance(msg, str):
            msg = json.loads(msg)
        if msg.get("e") != "kline":
            return
        k = msg.get("k", {})
        is_closed = k.get("x", False)
        t = int(k.get("t", 0))
        o, h, l, c = float(k["o"]), float(k["h"]), float(k["l"]), float(k["c"])
        v = float(k["v"])

        if is_closed:
            with df_lock:
                row = pd.DataFrame([[o, h, l, c, v]], columns=["Open", "High", "Low", "Close", "Volume"],
                                   index=[pd.Timestamp(t, unit="ms")])
                if klines_df is None:
                    klines_df = get_klines(client, 300)
                else:
                    klines_df = pd.concat([klines_df, row]).iloc[-300:]

            df = klines_df.copy()
            signal, swing_low = check_entry_signal(df)
            exit_sig = check_exit_signal(df)

            with state.lock:
                trading_ok = state.trading_enabled

            if not state.in_position and trading_ok and signal and swing_low is not None:
                price = float(c)
                qty_btc, equity = get_quantity_info(client, price, swing_low)
                if qty_btc <= 0 or equity < 10:
                    return
                qty = round_qty(qty_btc, symbol_info)
                if qty <= 0:
                    return
                try:
                    client.new_order(symbol=SYMBOL, side="BUY", type="MARKET", quantity=qty, recvWindow=RECV_WINDOW)
                    msg = f"ВХОД LONG {qty} BTC @ {price:.2f}, SL={swing_low:.2f}"
                    print(f"[{datetime.now()}] {msg}")
                    with state.lock:
                        state.in_position = True
                        state.position_qty = qty
                        state.entry_price = price
                        state.entry_stop = swing_low
                        state.last_trade_msg = msg
                    tp_price = price + 3 * (price - swing_low)
                    client.new_order(symbol=SYMBOL, side="SELL", type="STOP_MARKET", quantity=qty,
                                    stopPrice=round(swing_low, 2), reduceOnly="true", recvWindow=RECV_WINDOW)
                    client.new_order(symbol=SYMBOL, side="SELL", type="TAKE_PROFIT_MARKET", quantity=qty,
                                    stopPrice=round(tp_price, 2), reduceOnly="true", recvWindow=RECV_WINDOW)
                except Exception as e:
                    print(f"Ошибка входа: {e}")

            elif state.in_position and exit_sig:
                try:
                    open_orders = client.get_open_orders(symbol=SYMBOL, recvWindow=RECV_WINDOW) or []
                    for o in open_orders:
                        try:
                            client.cancel_order(symbol=SYMBOL, orderId=o["orderId"], recvWindow=RECV_WINDOW)
                        except Exception:
                            pass
                    pos = client.get_position_risk(symbol=SYMBOL, recvWindow=RECV_WINDOW)
                    amt = float(next((p["positionAmt"] for p in pos if float(p.get("positionAmt", 0)) > 0), 0))
                    if amt > 0:
                        client.new_order(symbol=SYMBOL, side="SELL", type="MARKET", quantity=abs(amt), reduceOnly="true", recvWindow=RECV_WINDOW)
                        msg = f"ВЫХОД ПО ТРЕНДУ {amt} BTC"
                        print(f"[{datetime.now()}] {msg}")
                        with state.lock:
                            state.in_position = False
                            state.position_qty = 0
                            state.last_trade_msg = msg
                except Exception as e:
                    print(f"Ошибка выхода: {e}")

        if state.in_position and is_closed:
            try:
                pos = client.get_position_risk(symbol=SYMBOL, recvWindow=RECV_WINDOW)
                amt = float(next((p["positionAmt"] for p in pos if float(p.get("positionAmt", 0)) > 0), 0))
                if amt <= 0:
                    with state.lock:
                        state.in_position = False
                        state.position_qty = 0
                        state.last_trade_msg = "Позиция закрыта (SL/TP)"
                    print(f"[{datetime.now()}] {state.last_trade_msg}")
            except Exception:
                pass

    klines_df = get_klines(client, 300)
    print(f"[{datetime.now()}] Торговля запущена. {SYMBOL} {INTERVAL}")

    _stop_ws()
    state.last_kline_time = time.time()
    ws = UMFuturesWebsocketClient(on_message=on_kline)
    ws.kline(symbol=SYMBOL.lower(), interval=INTERVAL, id=1)
    ws_ref.append(ws)

    while not state.bot_stop_requested:
        time.sleep(30)
        if (time.time() - state.last_kline_time) > WS_STALE_TIMEOUT:
            print(f"[{datetime.now()}] Нет данных {WS_STALE_TIMEOUT//60} мин. Переподключение...")
            return


def run_trading_loop(client, symbol_info: dict):
    """Запускает торговлю с авто-переподключением WebSocket."""
    while not state.bot_stop_requested:
        run_trading(state.ws_ref, client, symbol_info)
        if state.bot_stop_requested:
            break
        _stop_ws()
        print(f"[{datetime.now()}] WebSocket отключен. Переподключение через {WS_RECONNECT_WAIT} сек...")
        time.sleep(WS_RECONNECT_WAIT)


def _get_alert_chat_id() -> str | None:
    """ID чата для уведомления о падении."""
    chat_id = os.getenv("TELEGRAM_ALERT_CHAT_ID", "").strip()
    if chat_id:
        return chat_id
    ids_str = os.getenv("TELEGRAM_ALLOWED_IDS", "").strip()
    if ids_str:
        return ids_str.split(",")[0].strip()
    if state.alert_chat_id:
        return state.alert_chat_id
    return None


def _set_alert_chat(chat_id: int) -> None:
    """Сохраняет chat_id первого взаимодействующего для уведомлений о падении."""
    if not state.alert_chat_id:
        state.alert_chat_id = str(chat_id)


def send_crash_alert(text: str) -> None:
    """Отправляет сообщение в Telegram при падении бота (через API, без зависок от библиотеки)."""
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = _get_alert_chat_id()
    if not token or not chat_id:
        return
    import urllib.parse
    from urllib.request import build_opener, ProxyHandler

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": text}).encode()
    req = Request(url, data=data, method="POST")
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        proxy = os.getenv("TELEGRAM_PROXY", "").strip()
        opener = build_opener(ProxyHandler({"https": proxy, "http": proxy})) if proxy else None
        open_func = opener.open if opener else urlopen
        with open_func(req, timeout=10) as resp:
            resp.read()
    except (URLError, OSError, Exception):
        pass


def run_bot():
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not tg_token:
        print("Добавь TELEGRAM_BOT_TOKEN в .env")
        sys.exit(1)

    api_key = os.getenv("BINANCE_API_KEY", "").strip()
    api_secret = os.getenv("BINANCE_API_SECRET", "").strip()
    if api_key and api_secret:
        try:
            client = UMFutures(key=api_key, secret=api_secret)
            client.balance(recvWindow=RECV_WINDOW)
            exchange_info = client.exchange_info()
            symbol_info = next((s for s in exchange_info["symbols"] if s["symbol"] == SYMBOL), None)
            if symbol_info:
                state.client = client
                state.symbol_info = symbol_info
                state.trading_started = True
                threading.Thread(target=run_trading_loop, args=(client, symbol_info), daemon=True).start()
                time.sleep(1)
        except Exception as e:
            print(f"Ошибка Binance из .env: {e}")

    request = HTTPXRequest(connect_timeout=60, read_timeout=60, write_timeout=60)
    builder = Application.builder().token(tg_token).request(request)
    proxy = os.getenv("TELEGRAM_PROXY", "").strip()
    if proxy:
        builder = builder.proxy(proxy).get_updates_proxy(proxy)
    app = builder.build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("setkeys", cmd_setkeys))
    app.add_handler(CommandHandler("stop", cmd_stop))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text))
    app.add_error_handler(handle_telegram_error)

    def stop_and_exit():
        _stop_ws()
        sys.exit(0)

    def check_stop():
        while not state.bot_stop_requested:
            time.sleep(2)
        stop_and_exit()

    threading.Thread(target=check_stop, daemon=True).start()

    print(f"[{datetime.now()}] Telegram бот запущен. Напиши /start в Telegram.")
    if not state.client:
        print("API ключи не заданы. Введи их через /setkeys в Telegram.")
    if not os.getenv("TELEGRAM_PROXY"):
        print("Если Telegram недоступен: добавь TELEGRAM_PROXY=http://... в .env")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    try:
        run_bot()
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception as e:
        tb = "\n".join(traceback.format_exc().splitlines()[-8:])
        msg = f"⚠️ Бот упал\n\n{type(e).__name__}: {e}\n\n{tb}"
        send_crash_alert(msg)
        raise
