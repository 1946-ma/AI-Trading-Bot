import sys
import ccxt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


CONFIG = {
    "symbol": "BTC/USDT",
    "timeframe": "1h",
    "limit": 1500,
    "initial_balance": 1000.0,
    # Balance safety: deploy only part of cash; cap size; pause after deep drawdown.
    "trade_fraction": 0.38,
    "max_trade_fraction": 0.48,
    "cash_reserve_pct": 0.12,
    "max_drawdown_pause_pct": 0.12,
    "drawdown_resume_pct": 0.07,
    "profit_boost_scale": 0.25,
    "stop_loss_pct": 0.02,
    "take_profit_pct": 0.07,
    # Profit protection: after unrealized gain >= arm_pct from entry high,
    # exit if price falls trail_pct below the running high (trailing lock).
    "profit_protect_arm_pct": 0.015,
    "profit_protect_trail_pct": 0.008,
    "fee_pct": 0.001,
    "short_ma": 20,
    "long_ma": 100,
    "ai_buy_confidence": 0.70,
    # Skip very quiet candles (reduces churn on noise).
    "min_entry_move_pct": 0.0012,
    # Do not buy when RSI says extremely overbought (reduces late FOMO entries).
    "max_entry_rsi": 70,
}


def fetch_bars(symbol: str, timeframe: str, limit: int):
    exchanges_to_try = [
        ("binance", ccxt.binance({"enableRateLimit": True})),
        ("binanceus", ccxt.binanceus({"enableRateLimit": True})),
        ("kraken", ccxt.kraken({"enableRateLimit": True})),
    ]
    last_error = None
    for name, exchange in exchanges_to_try:
        try:
            print(f"Fetching data from {name}...")
            bars = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            if not bars:
                raise ccxt.ExchangeError(f"{name} returned empty OHLCV data")
            print(f"Data fetched successfully from {name}.")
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
    df["ma_gap"] = (df["ma_short"] - df["ma_long"]) / df["ma_long"]
    df["volume_raw"] = df["volume"]
    df["volume_change"] = df["volume"].pct_change(1)
    df["rsi_14"] = rsi(df["close"], 14)

    # MACD trend momentum features.
    ema_fast = df["close"].ewm(span=12, adjust=False).mean()
    ema_slow = df["close"].ewm(span=26, adjust=False).mean()
    df["macd_line"] = ema_fast - ema_slow
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd_line"] - df["macd_signal"]

    df["target"] = np.where(df["close"].shift(-1) > df["close"], 1, 0)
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
        hybrid_buy = (
            ai_buy_ok
            and rsi_ok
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
            elif row["ai_prob_down"] > 0.7 and btc > 0:
                gross_value = btc * price
                fee = gross_value * CONFIG["fee_pct"]
                balance += gross_value - fee
                print(f"AI EARLY EXIT at {price}")
                trades.append(
                    {
                        "side": "SELL",
                        "time": row["timestamp"],
                        "price": price,
                        "reason": "AI_EARLY_EXIT",
                    }
                )
                btc = 0.0
                trade_high = 0.0
                profit_protect_armed = False
                cooldown = 5  # skip next 5 candles
            else:
                change = (price - buy_price) / buy_price
                stop_loss_hit = change <= -CONFIG["stop_loss_pct"]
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


def main():
    bars = fetch_bars(CONFIG["symbol"], CONFIG["timeframe"], CONFIG["limit"])
    df = pd.DataFrame(
        bars, columns=["timestamp", "open", "high", "low", "close", "volume"]
    )
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = build_features(df).dropna().reset_index(drop=True)

    df["signal"] = np.where(df["ma_short"] > df["ma_long"], 1, -1)
    df["position"] = df["signal"].diff().fillna(0)

    feature_cols = [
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
        "rsi_14",
        "macd_line",
        "macd_signal",
        "macd_hist",
    ]
    X = df[feature_cols]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    model = RandomForestClassifier(
        n_estimators=300, max_depth=8, min_samples_leaf=5, random_state=42
    )
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    print(f"\nModel test accuracy: {test_acc:.4f}")
    importance_df = (
        pd.DataFrame(
            {"feature": feature_cols, "importance": model.feature_importances_}
        )
        .sort_values("importance", ascending=False)
        .head(8)
    )
    print("\nTop 8 feature importances:")
    print(importance_df.to_string(index=False))
    plt.figure(figsize=(10, 4))
    plt.barh(importance_df["feature"], importance_df["importance"])
    plt.gca().invert_yaxis()
    plt.title("Top 8 Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.show()

    proba = model.predict_proba(X)
    up_class_index = list(model.classes_).index(1)
    down_class_index = list(model.classes_).index(0)
    df["ai_prob_up"] = proba[:, up_class_index]
    df["ai_prob_down"] = proba[:, down_class_index]

    final_value, trades, equity_curve = run_hybrid_backtest(df)
    profit_loss = final_value - CONFIG["initial_balance"]
    returns_pct = (profit_loss / CONFIG["initial_balance"]) * 100

    sells = [t for t in trades if t["side"] == "SELL"]
    wins = [
        t
        for t in sells
        if t.get("reason") in ("TAKE_PROFIT", "HYBRID_EXIT", "PROFIT_PROTECT")
    ]
    win_rate = (len(wins) / len(sells) * 100) if sells else 0.0

    equity_arr = np.asarray(equity_curve, dtype=float)
    roll_peak = np.maximum.accumulate(equity_arr)
    max_drawdown_pct = (
        float(np.max((roll_peak - equity_arr) / np.maximum(roll_peak, 1e-9)) * 100)
        if len(equity_arr)
        else 0.0
    )

    print("\n--- HYBRID BOT RESULTS ---")
    print(f"Starting Balance: ${CONFIG['initial_balance']:.2f}")
    print(f"Final Balance:    ${final_value:.2f}")
    print(f"Profit/Loss:      ${profit_loss:.2f}")
    print(f"Return:           {returns_pct:.2f}%")
    print(f"Max drawdown:     {max_drawdown_pct:.2f}%")
    print(
        "Balance safety:   cash reserve + drawdown pause new entries "
        f"(>{CONFIG['max_drawdown_pause_pct']*100:.0f}% from peak, resume <{CONFIG['drawdown_resume_pct']*100:.0f}%)"
    )
    print(f"Total Trades:     {len(trades)}")
    print(f"Win Rate:         {win_rate:.2f}%")

    buy_points = df[df["position"] == 2]
    sell_points = df[df["position"] == -2]

    plt.figure(figsize=(14, 7))
    plt.plot(df["timestamp"], df["close"], label="Price", alpha=0.8)
    plt.plot(df["timestamp"], df["ma_short"], label=f"MA {CONFIG['short_ma']}")
    plt.plot(df["timestamp"], df["ma_long"], label=f"MA {CONFIG['long_ma']}")
    plt.scatter(
        buy_points["timestamp"], buy_points["close"], marker="^", label="MA Buy Cross"
    )
    plt.scatter(
        sell_points["timestamp"], sell_points["close"], marker="v", label="MA Sell Cross"
    )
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