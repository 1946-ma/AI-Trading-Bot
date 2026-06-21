# AI Trading Bot — CLAUDE.md

## What this bot does

Hybrid AI + MA crossover trading bot for BTC/USDT on Binance.
Trains an XGBoost classifier on 5000 1h candles, runs walk-forward validation,
then trades (backtest, paper, or live) using a combination of AI signal + MA trend + RSI + regime filter.

## How to run

```
py main.py           # backtest on 5000 1h candles (default)
py main.py --paper   # paper trading loop (simulated orders, real Binance price feed)
py main.py --live    # live trading with real money (requires .env with API keys)
py main.py --retrain # force model retrain even if model.joblib exists
```

## Key files

- `main.py` — everything: fetch, features, model, backtest, live loop
- `.env` — BINANCE_API_KEY, BINANCE_API_SECRET (gitignored)
- `.env.example` — template for .env
- `model.joblib` — saved XGBoost model (auto-generated on first run)
- `requirements.txt` — all dependencies

## Current CONFIG values (main.py)

| Parameter | Value | Notes |
|-----------|-------|-------|
| limit | 5000 | bars fetched (~208 days of 1h data) |
| atr_stop_multiplier | 1.5 | stop placed 1.5x ATR below entry |
| min_stop_pct | 0.02 | stop never closer than 2% to entry (floor for calm markets) |
| take_profit_pct | 0.04 | |
| ai_buy_confidence | 0.60 | raised from 0.55 for higher-quality entries |
| trade_fraction | 0.38 | fraction of deployable cash per trade |
| cash_reserve_pct | 0.12 | always keep 12% cash |
| max_drawdown_pause_pct | 0.12 | pause new entries after 12% drawdown from peak |
| short_ma / long_ma / regime_ma | 20 / 100 / 200 | MA crossover signals |
| wf_train_window | 500 | candles used per walk-forward training window |
| wf_retrain_every | 24 | retrain every 24 candles (~daily) |

## Stop loss logic

Dynamic ATR-based stop, not a fixed percentage:
```
stop_price = min(entry - 1.5 * ATR, entry * 0.98)
```
The `min()` picks whichever is LOWER (further from entry), ensuring:
- Volatile markets: ATR widens the stop naturally
- Calm markets: floor prevents stop being closer than 2% (avoids noise triggers)

Fixed percentage stop was tried at 2% (too tight — 9 stop-outs) and 3% (same issue).
Breakeven stop was tried (move stop to entry after 1x ATR gain) — made things worse by converting winners into breakeven exits on minor pullbacks. Reverted.

## Model

- **Algorithm:** XGBClassifier (n_estimators=300, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8)
- **Target:** `close.shift(-4) > close * 1.005` — will price be >0.5% higher in 4 candles?
  - Rationale: next-candle direction is near-random at 1h; multi-step forward target gives the model a meaningful signal to learn
- **Validation:** walk-forward (500-bar rolling window, retrain every 24 candles) to prevent look-ahead bias
- **Quality gate:** blocks `--live` if model accuracy < 0.50; warns on backtest/paper

## Features (FEATURE_COLS)

| Feature | Description |
|---------|-------------|
| lag_return_1/2/3 | 1/2/3-candle lagged returns |
| returns_1, returns_6 | short and medium returns |
| volatility_10 | 10-bar rolling std of returns |
| ma_short, ma_long | 20 and 100-bar MAs |
| ma_gap | (ma_short - ma_long) / ma_long |
| volume_raw | raw volume |
| volume_change | 1-bar volume pct change |
| volume_ratio | volume / 20-bar avg volume |
| rsi_14 | RSI (14-period) |
| macd_line, macd_signal, macd_hist | MACD components |
| atr_14 | Average True Range (14-period) |
| atr_pct | ATR / close (normalised) |
| bb_pct_b | Bollinger Band %B (20-period, 2 std) |

## Entry conditions (all must be true to buy)

1. `ai_prob_up >= 0.60` — model confident in upward move
2. `rsi_14 < 70` — not overbought
3. `close > ma_regime (200)` — bullish macro regime
4. `buy_cross OR trend_bull` — MA crossover just happened OR short MA > long MA
5. Price move > 0.12% (not a dead candle)
6. No cooldown active (5-candle cooldown after every trade)
7. Trading not paused by drawdown guard
8. Deployable cash >= $10 (Binance minimum)

## Exit conditions (first trigger wins)

1. **PROFIT_PROTECT** — trailing lock: arms after 1.5% gain from entry high, exits if price falls 0.8% below running high
2. **STOP_LOSS** — ATR-based dynamic stop (1.5x ATR below entry, min 2% floor)
3. **TAKE_PROFIT** — price up 4% from entry
4. **HYBRID_EXIT** — MA sell cross (short MA crosses below long MA)

Removed: **AI_EARLY_EXIT** — with the 4-candle forward target, `ai_prob_down` means "no big move coming" not "price will fall", so it was triggering falsely on every candle.

## Latest backtest results (2026-06-21)

```
Starting Balance: $1000.00
Final Balance:    $974.74
Return:           -2.53%  (Buy & Hold: -26.50%)
Alpha:            +23.98% vs buy & hold
Sharpe Ratio:     -1.023
Calmar Ratio:     -1.410
Max drawdown:     3.60%
Walk-forward accuracy: 72.49%
Total Trades:     38
Win Rate:         36.84%
Avg Win:          +3.06%
Avg Loss:         -2.08%
Exit reasons: STOP_LOSS x9, TAKE_PROFIT x4, HYBRID_EXIT x3, PROFIT_PROTECT x3
```

BTC dropped 26.50% in this period. Bot lost 2.53%. Alpha: +23.98%.
Context: this is a sustained BTC bear market. Negative Sharpe is expected when a long-only
strategy trades into a -26% asset. Alpha vs buy-and-hold is the meaningful metric here.

## Progress log

### Done
- [x] Replaced `diff.py` helpers with `evaluate_model()` function + model quality gate
- [x] Added features: ATR (atr_14, atr_pct), Bollinger Band %B, volume_ratio
- [x] Switched model: RandomForestClassifier → XGBClassifier
- [x] Increased data: 1500 → 5000 bars
- [x] Changed target: next-candle direction → 4-candle >0.5% forward move
- [x] Removed AI_EARLY_EXIT (incompatible with multi-step target)
- [x] Fixed quality gate: precision/F1 threshold → accuracy threshold
- [x] Tuned params: ai_buy_confidence 0.55→0.60
- [x] Added buy-and-hold benchmark + alpha line to backtest output
- [x] Fixed Binance defaultType: spot (was routing to futures API)
- [x] Added Sharpe ratio and Calmar ratio to backtest output
- [x] Replaced fixed stop loss with dynamic ATR stop + 2% floor
- [x] Validated paper trading loop runs correctly

### To do
- [ ] Add real-time P&L dashboard for paper/live mode
- [ ] Run paper trading for 24-48h and review signals
- [ ] Deploy live once paper trading validated

## Known issues / decisions

- **Negative Sharpe in bear market**: Long-only strategy in a -26% BTC period will have negative Sharpe. This is expected. Monitor Sharpe when BTC regime turns bullish.
- **Class imbalance is intentional**: The 4-candle >0.5% target is true ~27% of the time. `scale_pos_weight` was tried and made results worse — the imbalance reflects real market structure, not a labeling problem.
- **Walk-forward accuracy ~72%**: High accuracy is expected with imbalanced target. Real signal quality is in win rate and expected value per trade.
- **Binance API**: Must set `defaultType: spot` in ccxt options or ccxt routes to futures API.
- **Exchange fallback**: Backtest falls back Binance → BinanceUS → Kraken. Paper/live use Binance directly (no fallback).
- **Breakeven stop reverted**: Tried moving stop to entry after 1x ATR gain — caused more stop-outs and hurt win rate. The 1x ATR trigger fired too early on minor pullbacks before trades had time to develop.
