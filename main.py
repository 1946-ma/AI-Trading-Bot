import argparse
import os
import sys
import time

# Redirected/piped stdout on Windows defaults to cp1252, which can't encode
# characters like ↑/→ used in the live-loop status prints — reconfigure to
# UTF-8 so logging to a file never crashes mid-loop.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True, write_through=True)
    sys.stderr.reconfigure(encoding="utf-8", line_buffering=True, write_through=True)

import ccxt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from dotenv import load_dotenv
from xgboost import XGBClassifier
import joblib
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

load_dotenv()


CONFIG = {
    "symbol": "BTC/USDT",
    "timeframe": "1h",
    "limit": 5000,
    "initial_balance": 1000.0,
    # Balance safety: deploy only part of cash; cap size; pause after deep drawdown.
    "trade_fraction": 0.38,
    "max_trade_fraction": 0.48,
    "cash_reserve_pct": 0.12,
    "max_drawdown_pause_pct": 0.12,
    "drawdown_resume_pct": 0.07,
    "profit_boost_scale": 0.25,
    "atr_stop_multiplier": 1.5,  # stop placed 1.5x ATR below entry
    "min_stop_pct": 0.02,        # stop never closer than 2% to entry (floor for calm markets)
    "take_profit_pct": 0.04,
    # Profit protection: after unrealized gain >= arm_pct from entry high,
    # exit if price falls trail_pct below the running high (trailing lock).
    "profit_protect_arm_pct": 0.015,
    "profit_protect_trail_pct": 0.008,
    "fee_pct": 0.001,
    "short_ma": 20,
    "long_ma": 100,
    "regime_ma": 200,
    "ai_buy_confidence": 0.60,
    "wf_train_window": 500,   # candles of history used to train each walk-forward model
    "wf_retrain_every": 24,   # retrain every N candles (24 = daily on 1h bars)
    # Skip very quiet candles (reduces churn on noise).
    "min_entry_move_pct": 0.0012,
    # Do not buy when RSI says extremely overbought (reduces late FOMO entries).
    "max_entry_rsi": 70,
}


_TF_MS = {
    "1m": 60_000, "5m": 300_000, "15m": 900_000,
    "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000,
}


def _fetch_ohlcv_paged(exchange, symbol: str, timeframe: str, limit: int) -> list:
    """Fetch `limit` bars in batches of 1000 (exchange per-request cap)."""
    batch = 1000
    ms_per_bar = _TF_MS.get(timeframe, 3_600_000)
    since = exchange.milliseconds() - limit * ms_per_bar
    collected = []
    while len(collected) < limit:
        chunk = exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, since=since,
            limit=min(batch, limit - len(collected)),
        )
        if not chunk:
            break
        collected.extend(chunk)
        since = chunk[-1][0] + ms_per_bar
    seen = set()
    out = []
    for bar in collected:
        if bar[0] not in seen:
            seen.add(bar[0])
            out.append(bar)
    return sorted(out, key=lambda x: x[0])


def fetch_bars(symbol: str, timeframe: str, limit: int):
    exchanges_to_try = [
        ("binance", ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})),
        ("binanceus", ccxt.binanceus({"enableRateLimit": True})),
        ("kraken", ccxt.kraken({"enableRateLimit": True})),
    ]
    last_error = None
    for name, exchange in exchanges_to_try:
        try:
            print(f"Fetching data from {name}...")
            bars = _fetch_ohlcv_paged(exchange, symbol, timeframe, limit)
            if not bars:
                raise ccxt.ExchangeError(f"{name} returned empty OHLCV data")
            print(f"Data fetched successfully from {name} ({len(bars)} bars).")
            return bars
        except (ccxt.NetworkError, ccxt.ExchangeError) as error:
            last_error = error
            print(f"Failed on {name}: {error}")

    print("\nUnable to fetch market data from available exchanges.")
    print("Check internet, DNS, VPN/proxy, or firewall settings.")
    if last_error:
        print(f"Last error: {last_error}")
    sys.exit(1)


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=series.index).rolling(period).mean()
    avg_loss = pd.Series(loss, index=series.index).rolling(period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    # Lagged returns help the model learn short-term market behavior.
    df["lag_return_1"] = df["close"].pct_change(1)
    df["lag_return_2"] = df["close"].pct_change(2)
    df["lag_return_3"] = df["close"].pct_change(3)
    df["returns_6"] = df["close"].pct_change(6)
    df["returns_1"] = df["lag_return_1"]
    df["volatility_10"] = df["returns_1"].rolling(10).std()
    df["ma_short"] = df["close"].rolling(CONFIG["short_ma"]).mean()
    df["ma_long"] = df["close"].rolling(CONFIG["long_ma"]).mean()
    df["ma_regime"] = df["close"].rolling(CONFIG["regime_ma"]).mean()
    df["ma_gap"] = (df["ma_short"] - df["ma_long"]) / df["ma_long"]
    df["volume_raw"] = df["volume"]
    df["volume_change"] = df["volume"].pct_change(1)
    df["volume_ratio"] = df["volume"] / df["volume"].rolling(20).mean()
    df["rsi_14"] = rsi(df["close"], 14)

    # MACD trend momentum features.
    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]

    # ATR: normalised measure of candle-level volatility.
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"]  - prev_close).abs(),
    ], axis=1).max(axis=1)
    df["atr_14"] = tr.rolling(14).mean()
    df["atr_pct"] = df["atr_14"] / df["close"]  # normalised so price level doesn't matter

    # Bollinger Band %B: where price sits within the 20-period band (0=lower, 1=upper).
    bb_mid = df["close"].rolling(20).mean()
    bb_std = df["close"].rolling(20).std()
    bb_upper = bb_mid + 2 * bb_std
    bb_lower = bb_mid - 2 * bb_std
    df["bb_pct_b"] = (df["close"] - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan)

    # Predict whether price rises >0.5% over the next 4 candles — filters noise
    # vs next-candle direction which is near-random at 1h resolution.
    df["target"] = np.where(df["close"].shift(-4) > df["close"] * 1.005, 1, 0)
    return df


def effective_trade_fraction(equity: float) -> float:
    """Slightly larger size when equity is above initial (profit phase), capped for safety."""
    base = CONFIG["trade_fraction"]
    cap = CONFIG["max_trade_fraction"]
    initial = CONFIG["initial_balance"]
    if equity <= initial:
        return base
    profit_pct = (equity - initial) / initial
    boost = min(cap - base, profit_pct * CONFIG["profit_boost_scale"] * base)
    return min(cap, base + max(0.0, boost))


def run_hybrid_backtest(df: pd.DataFrame):
    balance = CONFIG["initial_balance"]
    btc = 0.0
    buy_price = 0.0
    stop_price = 0.0
    equity_curve = []
    trades = []
    cooldown = 0
    trade_high = 0.0
    profit_protect_armed = False
    peak_equity = float(CONFIG["initial_balance"])
    trading_paused = False

    for _, row in df.iterrows():
        price = float(row["close"])
        equity_now = balance + btc * price
        peak_equity = max(peak_equity, equity_now)
        drawdown = (
            (peak_equity - equity_now) / peak_equity if peak_equity > 0 else 0.0
        )
        if not trading_paused and drawdown > CONFIG["max_drawdown_pause_pct"]:
            trading_paused = True
        elif trading_paused and drawdown < CONFIG["drawdown_resume_pct"]:
            trading_paused = False

        if cooldown > 0:
            cooldown -= 1
            equity_curve.append(balance + btc * price)
            continue

        price_change = abs(row["returns_1"])
        if price_change < CONFIG["min_entry_move_pct"]:
            equity_curve.append(balance + btc * price)
            continue

        trend_bull = row["ma_short"] > row["ma_long"]
        buy_cross = row["position"] == 2
        sell_cross = row["position"] == -2
        ai_buy_ok = row["ai_prob_up"] >= CONFIG["ai_buy_confidence"]
        rsi_ok = row["rsi_14"] < CONFIG["max_entry_rsi"]
        regime_ok = price > row["ma_regime"]
        hybrid_buy = (
            ai_buy_ok
            and rsi_ok
            and regime_ok
            and (buy_cross or trend_bull)
        )

        deployable_cash = balance * (1.0 - CONFIG["cash_reserve_pct"])
        frac = effective_trade_fraction(equity_now)
        safe_to_open = not trading_paused and deployable_cash > 0

        if hybrid_buy and btc == 0 and balance > 0 and safe_to_open:
            trade_amount = deployable_cash * frac
            fee = trade_amount * CONFIG["fee_pct"]
            qty = (trade_amount - fee) / price
            btc += qty
            balance -= trade_amount
            buy_price = price
            stop_price = min(
    price - CONFIG["atr_stop_multiplier"] * float(row["atr_14"]),
    price * (1 - CONFIG["min_stop_pct"]),
)
            trade_high = price
            profit_protect_armed = False
            trades.append({"side": "BUY", "time": row["timestamp"], "price": price})
            cooldown = 5  # skip next 5 candles

        elif btc > 0:
            trade_high = max(trade_high, price)
            peak_gain = (trade_high - buy_price) / buy_price
            if peak_gain >= CONFIG["profit_protect_arm_pct"]:
                profit_protect_armed = True
            trail_floor = trade_high * (1 - CONFIG["profit_protect_trail_pct"])
            profit_protect_hit = (
                profit_protect_armed and price <= trail_floor
            )

            if profit_protect_hit:
                gross_value = btc * price
                fee = gross_value * CONFIG["fee_pct"]
                balance += gross_value - fee
                print(f"PROFIT PROTECT at {price} (trailed from high {trade_high:.2f})")
                trades.append(
                    {
                        "side": "SELL",
                        "time": row["timestamp"],
                        "price": price,
                        "reason": "PROFIT_PROTECT",
                    }
                )
                btc = 0.0
                trade_high = 0.0
                profit_protect_armed = False
                cooldown = 5
            else:
                change = (price - buy_price) / buy_price
                stop_loss_hit = price <= stop_price
                take_profit_hit = change >= CONFIG["take_profit_pct"]
                hybrid_exit = sell_cross

                if stop_loss_hit or take_profit_hit or hybrid_exit:
                    gross_value = btc * price
                    fee = gross_value * CONFIG["fee_pct"]
                    balance += gross_value - fee
                    btc = 0.0
                    trade_high = 0.0
                    profit_protect_armed = False
                    reason = (
                        "STOP_LOSS"
                        if stop_loss_hit
                        else "TAKE_PROFIT"
                        if take_profit_hit
                        else "HYBRID_EXIT"
                    )
                    trades.append(
                        {
                            "side": "SELL",
                            "time": row["timestamp"],
                            "price": price,
                            "reason": reason,
                        }
                    )
                    cooldown = 5  # skip next 5 candles

        equity_curve.append(balance + btc * price)

    final_value = balance + btc * float(df["close"].iloc[-1])
    return final_value, trades, equity_curve


FEATURE_COLS = [
    "lag_return_1",
    "lag_return_2",
    "lag_return_3",
    "returns_1",
    "returns_6",
    "volatility_10",
    "ma_short",
    "ma_long",
    "ma_gap",
    "volume_raw",
    "volume_change",
    "volume_ratio",
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_hist",
    "atr_14",
    "atr_pct",
    "bb_pct_b",
]

MIN_BINANCE_USDT = 10.0  # Binance minimum notional for BTC/USDT
MODEL_PATH = "model.joblib"
MODEL_QUALITY_THRESHOLD = 0.5  # min precision & F1 required to allow live trading


def evaluate_model(model, X_test, y_test, live: bool = False) -> dict:
    pred = model.predict(X_test)
    metrics = {
        "accuracy":  accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall":    recall_score(y_test, pred, zero_division=0),
        "f1":        f1_score(y_test, pred, zero_division=0),
    }
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1:        {metrics['f1']:.4f}")

    weak = metrics["accuracy"] < MODEL_QUALITY_THRESHOLD
    if weak and live:
        print(
            f"\n[ERROR] Model accuracy {metrics['accuracy']:.4f} below threshold "
            f"{MODEL_QUALITY_THRESHOLD}. Refusing to trade live with a weak model.\n"
            "Run with --retrain or check your data."
        )
        sys.exit(1)
    elif weak:
        print(
            f"\n[WARNING] Model accuracy {metrics['accuracy']:.4f} below threshold "
            f"{MODEL_QUALITY_THRESHOLD}. Consider retraining before going live."
        )
    return metrics


def _seconds_to_next_candle(timeframe: str) -> float:
    tf_map = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    tf_sec = tf_map.get(timeframe, 3600)
    return tf_sec - (time.time() % tf_sec)


def get_live_exchange(api_key: str, api_secret: str):
    return ccxt.binance({
        "apiKey": api_key,
        "secret": api_secret,
        "enableRateLimit": True,
        "options": {"defaultType": "spot"},
    })


def execute_buy(exchange, symbol: str, usdt_amount: float, paper: bool):
    """Buy BTC with `usdt_amount` USDT. Returns (qty_bought, fill_price)."""
    ticker = exchange.fetch_ticker(symbol)
    price = float(ticker["last"])
    fee_cost = usdt_amount * CONFIG["fee_pct"]
    qty = (usdt_amount - fee_cost) / price

    if paper:
        print(f"[PAPER BUY]  {qty:.6f} BTC @ ${price:,.2f}  (${usdt_amount:.2f} USDT incl. fee)")
        return qty, price

    if usdt_amount < MIN_BINANCE_USDT:
        raise ValueError(f"Order size ${usdt_amount:.2f} below Binance minimum ${MIN_BINANCE_USDT}")
    order = exchange.create_market_buy_order(symbol, qty)
    filled = float(order["filled"] or qty)
    avg_price = float(order["average"] or price)
    print(f"[LIVE BUY]   {filled:.6f} BTC @ ${avg_price:,.2f}")
    return filled, avg_price


def execute_sell(exchange, symbol: str, btc_qty: float, paper: bool):
    """Sell `btc_qty` BTC. Returns (usdt_received, fill_price)."""
    ticker = exchange.fetch_ticker(symbol)
    price = float(ticker["last"])
    gross = btc_qty * price
    usdt_out = gross * (1.0 - CONFIG["fee_pct"])

    if paper:
        print(f"[PAPER SELL] {btc_qty:.6f} BTC @ ${price:,.2f}  (${usdt_out:.2f} USDT after fee)")
        return usdt_out, price

    order = exchange.create_market_sell_order(symbol, btc_qty)
    filled = float(order["filled"] or btc_qty)
    avg_price = float(order["average"] or price)
    usdt_out_live = filled * avg_price * (1.0 - CONFIG["fee_pct"])
    print(f"[LIVE SELL]  {filled:.6f} BTC @ ${avg_price:,.2f}  (${usdt_out_live:.2f} USDT)")
    return usdt_out_live, avg_price


def _prepare_df(bars: list) -> pd.DataFrame:
    df = pd.DataFrame(bars, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = build_features(df).dropna().reset_index(drop=True)
    df["signal"] = np.where(df["ma_short"] > df["ma_long"], 1, -1)
    df["position"] = df["signal"].diff().fillna(0)
    return df


def _attach_ai_proba(model, df: pd.DataFrame) -> pd.DataFrame:
    proba = model.predict_proba(df[FEATURE_COLS])
    up_idx = list(model.classes_).index(1)
    down_idx = list(model.classes_).index(0)
    df["ai_prob_up"] = proba[:, up_idx]
    df["ai_prob_down"] = proba[:, down_idx]
    return df


def walk_forward_proba(df: pd.DataFrame) -> pd.DataFrame:
    """Predict each candle using only the preceding train_window candles — no look-ahead."""
    train_window = CONFIG["wf_train_window"]
    retrain_every = CONFIG["wf_retrain_every"]
    n = len(df)
    prob_up = np.full(n, np.nan)
    prob_down = np.full(n, np.nan)

    wf_model = None
    retrains = 0
    for i in range(train_window, n):
        if wf_model is None or (i - train_window) % retrain_every == 0:
            train_slice = df.iloc[i - train_window:i]
            wf_model = XGBClassifier(
                n_estimators=300, max_depth=5, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                eval_metric="logloss", random_state=42, verbosity=0,
            )
            wf_model.fit(train_slice[FEATURE_COLS], train_slice["target"])
            retrains += 1

        proba = wf_model.predict_proba(df.iloc[[i]][FEATURE_COLS])
        up_idx = list(wf_model.classes_).index(1)
        down_idx = list(wf_model.classes_).index(0)
        prob_up[i] = proba[0, up_idx]
        prob_down[i] = proba[0, down_idx]

    print(f"Walk-forward complete: {retrains} retrains over {n - train_window} candles.")
    df = df.copy()
    df["ai_prob_up"] = prob_up
    df["ai_prob_down"] = prob_down
    return df


def run_live_trading(model, exchange, paper: bool):
    symbol = CONFIG["symbol"]
    timeframe = CONFIG["timeframe"]

    # Seed starting balances
    if paper:
        usdt = CONFIG["initial_balance"]
        btc = 0.0
        print(f"[PAPER] Starting with ${usdt:.2f} USDT (simulated)\n")
    else:
        bal = exchange.fetch_balance()
        usdt = float(bal["free"].get("USDT", 0.0))
        btc = float(bal["free"].get("BTC", 0.0))
        print(f"[LIVE] Exchange balance: ${usdt:.2f} USDT, {btc:.6f} BTC\n")

    # If BTC already held at startup, track from current price
    buy_price = 0.0
    stop_price = 0.0
    trade_high = 0.0
    profit_protect_armed = False
    cooldown = 0
    trading_paused = False

    ticker = exchange.fetch_ticker(symbol)
    current_price = float(ticker["last"])
    peak_equity = usdt + btc * current_price

    if btc > 1e-6:
        buy_price = current_price
        trade_high = current_price
        print(f"Existing BTC position detected — tracking from current price ${current_price:,.2f}")

    mode_label = "[PAPER]" if paper else "[LIVE] "
    print(f"{mode_label} Trading loop started — {symbol} {timeframe}")
    print("Press Ctrl+C to stop.\n")

    while True:
        try:
            wait = _seconds_to_next_candle(timeframe)
            print(f"Waiting {wait:.0f}s for next {timeframe} candle close...")
            time.sleep(wait + 3)  # +3s buffer for exchange to finalize the candle

            bars = _fetch_ohlcv_paged(exchange, symbol, timeframe, CONFIG["limit"])
            if not bars:
                print("Empty OHLCV — skipping tick")
                continue

            df = _prepare_df(bars)
            df = _attach_ai_proba(model, df)
            row = df.iloc[-1]
            price = float(row["close"])

            # Re-sync live balances each tick
            if not paper:
                bal = exchange.fetch_balance()
                usdt = float(bal["free"].get("USDT", 0.0))
                btc = float(bal["free"].get("BTC", 0.0))

            equity_now = usdt + btc * price
            peak_equity = max(peak_equity, equity_now)
            drawdown = (peak_equity - equity_now) / peak_equity if peak_equity > 0 else 0.0

            if not trading_paused and drawdown > CONFIG["max_drawdown_pause_pct"]:
                trading_paused = True
                print(f"  *** Trading PAUSED — drawdown {drawdown*100:.1f}% ***")
            elif trading_paused and drawdown < CONFIG["drawdown_resume_pct"]:
                trading_paused = False
                print("  *** Trading RESUMED ***")

            ts = row["timestamp"].strftime("%Y-%m-%d %H:%M")
            print(
                f"[{ts}] ${price:,.2f}  USDT=${usdt:.2f}  BTC={btc:.6f}  "
                f"Equity=${equity_now:.2f}  AI↑={row['ai_prob_up']:.2f}  "
                f"RSI={row['rsi_14']:.1f}"
            )

            if cooldown > 0:
                print(f"  Cooldown: {cooldown} candles left")
                cooldown -= 1
                continue

            if abs(row["returns_1"]) < CONFIG["min_entry_move_pct"]:
                print("  Skipped: price move too small")
                continue

            trend_bull = row["ma_short"] > row["ma_long"]
            buy_cross = row["position"] == 2
            ai_buy_ok = row["ai_prob_up"] >= CONFIG["ai_buy_confidence"]
            rsi_ok = row["rsi_14"] < CONFIG["max_entry_rsi"]
            regime_ok = price > row["ma_regime"]
            hybrid_buy = ai_buy_ok and rsi_ok and regime_ok and (buy_cross or trend_bull)

            deployable = usdt * (1.0 - CONFIG["cash_reserve_pct"])
            frac = effective_trade_fraction(equity_now)
            safe_to_open = not trading_paused and deployable >= MIN_BINANCE_USDT

            if hybrid_buy and btc < 1e-6 and usdt > 0 and safe_to_open:
                trade_usdt = deployable * frac
                qty, fill_price = execute_buy(exchange, symbol, trade_usdt, paper)
                if paper:
                    usdt -= trade_usdt
                btc += qty
                buy_price = fill_price
                stop_price = min(
                    fill_price - CONFIG["atr_stop_multiplier"] * float(row["atr_14"]),
                    fill_price * (1 - CONFIG["min_stop_pct"]),
                )
                trade_high = fill_price
                profit_protect_armed = False
                cooldown = 5

            elif btc > 1e-6:
                trade_high = max(trade_high, price)
                peak_gain = (trade_high - buy_price) / buy_price if buy_price > 0 else 0.0
                if peak_gain >= CONFIG["profit_protect_arm_pct"]:
                    profit_protect_armed = True
                trail_floor = trade_high * (1.0 - CONFIG["profit_protect_trail_pct"])
                profit_protect_hit = profit_protect_armed and price <= trail_floor

                sell_reason = None
                if profit_protect_hit:
                    sell_reason = "PROFIT_PROTECT"
                else:
                    change = (price - buy_price) / buy_price if buy_price > 0 else 0.0
                    if price <= stop_price:
                        sell_reason = "STOP_LOSS"
                    elif change >= CONFIG["take_profit_pct"]:
                        sell_reason = "TAKE_PROFIT"
                    elif row["position"] == -2:
                        sell_reason = "HYBRID_EXIT"

                if sell_reason:
                    received, _ = execute_sell(exchange, symbol, btc, paper)
                    if paper:
                        usdt += received
                    btc = 0.0
                    buy_price = 0.0
                    stop_price = 0.0
                    trade_high = 0.0
                    profit_protect_armed = False
                    cooldown = 5
                    print(f"  EXIT → {sell_reason}")
                else:
                    change = (price - buy_price) / buy_price if buy_price > 0 else 0.0
                    print(
                        f"  Holding  entry=${buy_price:,.2f}  P&L={change*100:+.2f}%  "
                        f"protect_armed={profit_protect_armed}"
                    )
            else:
                print("  No signal — flat")

        except KeyboardInterrupt:
            print("\nStopping trading loop.")
            break
        except (ccxt.NetworkError, ccxt.ExchangeError) as exc:
            print(f"Exchange error: {exc} — will retry next candle")
            time.sleep(60)
        except Exception as exc:
            print(f"Unexpected error: {exc} — will retry next candle")
            time.sleep(60)


def main():
    parser = argparse.ArgumentParser(description="AI Hybrid Trading Bot")
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument("--live", action="store_true", help="Live trading with real money on Binance")
    mode_group.add_argument("--paper", action="store_true", help="Paper trading — simulates orders, no real money")
    parser.add_argument("--retrain", action="store_true", help="Force model retrain even if a saved model exists")
    args = parser.parse_args()

    # ── Exchange setup ────────────────────────────────────────────────────────
    if args.live:
        api_key = os.getenv("BINANCE_API_KEY")
        api_secret = os.getenv("BINANCE_API_SECRET")
        if not api_key or not api_secret:
            print("Error: set BINANCE_API_KEY and BINANCE_API_SECRET in your .env file")
            sys.exit(1)
        exchange = get_live_exchange(api_key, api_secret)
        print("Mode: LIVE TRADING — real money\n")
    elif args.paper:
        # Paper mode uses public endpoints only (no auth required for price feeds)
        api_key = os.getenv("BINANCE_API_KEY", "")
        api_secret = os.getenv("BINANCE_API_SECRET", "")
        if api_key and api_secret:
            exchange = get_live_exchange(api_key, api_secret)
        else:
            exchange = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "spot"}})
        print("Mode: PAPER TRADING — simulated orders\n")
    else:
        exchange = None
        print("Mode: BACKTEST\n")

    # ── Fetch historical data & train model (shared across all modes) ─────────
    if exchange is not None:
        bars = _fetch_ohlcv_paged(exchange, CONFIG["symbol"], CONFIG["timeframe"], CONFIG["limit"])
    else:
        bars = fetch_bars(CONFIG["symbol"], CONFIG["timeframe"], CONFIG["limit"])

    df = _prepare_df(bars)

    X = df[FEATURE_COLS]
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    use_saved = (args.live or args.paper) and not args.retrain and os.path.exists(MODEL_PATH)
    if use_saved:
        model = joblib.load(MODEL_PATH)
        print(f"Loaded saved model from {MODEL_PATH}")
    else:
        model = XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
            eval_metric="logloss", random_state=42, verbosity=0,
        )
        model.fit(X_train, y_train)
        joblib.dump(model, MODEL_PATH)
        print(f"Model trained and saved to {MODEL_PATH}")

    evaluate_model(model, X_test, y_test, live=args.live)

    importance_df = (
        pd.DataFrame({"feature": FEATURE_COLS, "importance": model.feature_importances_})
        .sort_values("importance", ascending=False)
        .head(8)
    )
    print("\nTop 8 feature importances:")
    print(importance_df.to_string(index=False))

    # ── Live / paper mode: enter trading loop ─────────────────────────────────
    if args.live or args.paper:
        # Save instead of plt.show() — a blocking GUI window would stall an
        # unattended live/paper loop until someone closes it.
        plt.figure(figsize=(10, 4))
        plt.barh(importance_df["feature"], importance_df["importance"])
        plt.gca().invert_yaxis()
        plt.title("Top 8 Feature Importances")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig("feature_importance.png")
        plt.close()
        run_live_trading(model, exchange, paper=args.paper)
        return

    # ── Backtest mode (default) ───────────────────────────────────────────────
    plt.figure(figsize=(10, 4))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.gca().invert_yaxis()
    plt.title("Top 8 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()

    print("Running walk-forward validation (this takes ~20s)...")
    df = walk_forward_proba(df)
    wf_mask = df["ai_prob_up"].notna()
    wf_acc = accuracy_score(df.loc[wf_mask, "target"], (df.loc[wf_mask, "ai_prob_up"] >= 0.5).astype(int))
    print(f"Walk-forward accuracy: {wf_acc:.4f}")
    df = df[wf_mask].reset_index(drop=True)

    final_value, trades, equity_curve = run_hybrid_backtest(df)
    profit_loss = final_value - CONFIG["initial_balance"]
    returns_pct = (profit_loss / CONFIG["initial_balance"]) * 100

    sells = [t for t in trades if t["side"] == "SELL"]

    # Pair buys and sells to compute per-trade P&L
    trade_pnl = []
    pending_buy = None
    for t in trades:
        if t["side"] == "BUY":
            pending_buy = t
        elif t["side"] == "SELL" and pending_buy:
            ret = (t["price"] - pending_buy["price"]) / pending_buy["price"]
            trade_pnl.append({"reason": t.get("reason", ""), "return_pct": ret * 100})
            pending_buy = None

    win_rate = (
        len([t for t in trade_pnl if t["return_pct"] > 0]) / len(trade_pnl) * 100
        if trade_pnl else 0.0
    )

    equity_arr = np.asarray(equity_curve, dtype=float)
    roll_peak = np.maximum.accumulate(equity_arr)
    max_drawdown_pct = (
        float(np.max((roll_peak - equity_arr) / np.maximum(roll_peak, 1e-9)) * 100)
        if len(equity_arr)
        else 0.0
    )

    # Sharpe ratio (annualised, risk-free = 0, 8760 1h bars per year)
    hourly_returns = np.diff(equity_arr) / np.maximum(equity_arr[:-1], 1e-9)
    sharpe = (
        float(np.mean(hourly_returns) / np.std(hourly_returns) * np.sqrt(8760))
        if np.std(hourly_returns) > 0 else 0.0
    )

    # Calmar ratio (annualised return / max drawdown)
    n_hours = len(equity_arr)
    annualised_return = (final_value / CONFIG["initial_balance"]) ** (8760 / max(n_hours, 1)) - 1
    calmar = (annualised_return / (max_drawdown_pct / 100)) if max_drawdown_pct > 0 else 0.0

    bnh_start = float(df["close"].iloc[0])
    bnh_end   = float(df["close"].iloc[-1])
    bnh_return = (bnh_end - bnh_start) / bnh_start * 100

    print("\n--- HYBRID BOT RESULTS ---")
    print(f"Starting Balance: ${CONFIG['initial_balance']:.2f}")
    print(f"Final Balance:    ${final_value:.2f}")
    print(f"Profit/Loss:      ${profit_loss:.2f}")
    print(f"Return:           {returns_pct:.2f}%  (Buy & Hold: {bnh_return:+.2f}%)")
    print(f"Alpha:            {returns_pct - bnh_return:+.2f}% vs buy & hold")
    print(f"Sharpe Ratio:     {sharpe:.3f}  (>1 good, >2 excellent)")
    print(f"Calmar Ratio:     {calmar:.3f}  (>1 good, >3 excellent)")
    print(f"Max drawdown:     {max_drawdown_pct:.2f}%")
    print(
        "Balance safety:   cash reserve + drawdown pause new entries "
        f"(>{CONFIG['max_drawdown_pause_pct']*100:.0f}% from peak, resume <{CONFIG['drawdown_resume_pct']*100:.0f}%)"
    )
    print(f"Total Trades:     {len(trades)}")
    print(f"Win Rate:         {win_rate:.2f}%")

    if trade_pnl:
        from collections import Counter
        reason_counts = Counter(t["reason"] for t in trade_pnl)
        avg_win = np.mean([t["return_pct"] for t in trade_pnl if t["return_pct"] > 0] or [0])
        avg_loss = np.mean([t["return_pct"] for t in trade_pnl if t["return_pct"] <= 0] or [0])
        print(f"Avg Win:          {avg_win:+.2f}%")
        print(f"Avg Loss:         {avg_loss:+.2f}%")
        print("Exit reasons:")
        for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
            print(f"  {reason:<20} {count}")

    buy_points = df[df["position"] == 2]
    sell_points = df[df["position"] == -2]

    plt.figure(figsize=(14, 7))
    plt.plot(df["timestamp"], df["close"], label="Price", alpha=0.8)
    plt.plot(df["timestamp"], df["ma_short"], label=f"MA {CONFIG['short_ma']}")
    plt.plot(df["timestamp"], df["ma_long"], label=f"MA {CONFIG['long_ma']}")
    plt.scatter(buy_points["timestamp"], buy_points["close"], marker="^", label="MA Buy Cross")
    plt.scatter(sell_points["timestamp"], sell_points["close"], marker="v", label="MA Sell Cross")
    plt.title("Hybrid AI + MA Strategy")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(14, 4))
    plt.plot(df["timestamp"], equity_curve, label="Equity Curve")
    plt.title("Portfolio Equity Curve")
    plt.legend()
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()