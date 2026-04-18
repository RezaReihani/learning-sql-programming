"""
Module 7: Algorithmic Trading Strategies & Backtesting
========================================================
Quantitative strategies turn statistical hypotheses into systematic rules.
This module builds a lightweight backtesting engine and implements classic
strategies to illustrate the workflow.

Topics:
  - Simple Moving Average (SMA) crossover
  - Momentum / trend following
  - Mean reversion (Bollinger Bands / z-score)
  - Pairs trading
  - Walk-forward validation (in-sample / out-of-sample)
  - Transaction costs & slippage
"""

import math
import random
from dataclasses import dataclass, field
from typing import Callable


# ── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Trade:
    entry_day: int
    exit_day: int
    direction: int   # +1 long, -1 short
    pnl: float


@dataclass
class BacktestResult:
    trades: list[Trade] = field(default_factory=list)
    equity: list[float] = field(default_factory=list)

    @property
    def total_return(self) -> float:
        return (self.equity[-1] / self.equity[0] - 1) if self.equity else 0.0

    @property
    def n_trades(self) -> int:
        return len(self.trades)

    @property
    def win_rate(self) -> float:
        wins = sum(1 for t in self.trades if t.pnl > 0)
        return wins / self.n_trades if self.n_trades else 0.0


# ── Helper: Indicator Functions ───────────────────────────────────────────────

def sma(prices: list[float], window: int) -> list[float | None]:
    result = [None] * (window - 1)
    for i in range(window - 1, len(prices)):
        result.append(sum(prices[i - window + 1:i + 1]) / window)
    return result


def ema(prices: list[float], window: int) -> list[float | None]:
    """Exponential moving average — weights recent data more."""
    alpha = 2 / (window + 1)
    result = [None] * (window - 1)
    e = sum(prices[:window]) / window  # seed with SMA
    result.append(e)
    for p in prices[window:]:
        e = alpha * p + (1 - alpha) * e
        result.append(e)
    return result


def rolling_std(prices: list[float], window: int) -> list[float | None]:
    result = [None] * (window - 1)
    for i in range(window - 1, len(prices)):
        w = prices[i - window + 1:i + 1]
        m = sum(w) / window
        result.append(math.sqrt(sum((x - m) ** 2 for x in w) / window))
    return result


def zscore(series: list[float], window: int) -> list[float | None]:
    means = sma(series, window)
    stds  = rolling_std(series, window)
    result = []
    for val, m, s in zip(series, means, stds):
        if m is None or s is None or s == 0:
            result.append(None)
        else:
            result.append((val - m) / s)
    return result


# ── Core Backtester ───────────────────────────────────────────────────────────

def backtest(
    prices: list[float],
    signal_fn: Callable[[list[float], int], int],
    initial_capital: float = 100_000,
    transaction_cost: float = 0.001,  # 10 bps per trade
) -> BacktestResult:
    """
    Generic event-driven backtester.
    signal_fn(prices, day) → +1 (long), -1 (short), 0 (flat)
    Executes on next open (1-day lag to avoid look-ahead bias).
    """
    result = BacktestResult()
    capital = initial_capital
    position = 0   # shares held
    entry_price = 0.0
    entry_day = 0
    result.equity.append(capital)

    for day in range(1, len(prices)):
        signal = signal_fn(prices, day - 1)  # signal from yesterday's close
        price  = prices[day]

        # Close existing position if signal changed
        if position != 0 and signal != position:
            pnl = position * (price - entry_price) * (capital / entry_price)
            pnl -= abs(position) * capital * transaction_cost  # cost to close
            result.trades.append(Trade(entry_day, day, position, pnl))
            capital += pnl
            position = 0

        # Open new position
        if signal != 0 and position == 0:
            position    = signal
            entry_price = price
            entry_day   = day
            capital    -= abs(signal) * capital * transaction_cost  # cost to open

        result.equity.append(capital)

    return result


# ── Strategy 1: SMA Crossover ─────────────────────────────────────────────────
# Buy when fast SMA crosses above slow SMA; sell when it crosses below.
# Classic trend-following / momentum approach.

def sma_crossover_signal(fast: int = 20, slow: int = 50):
    def signal(prices: list[float], day: int) -> int:
        fast_ma = sma(prices[:day + 1], fast)
        slow_ma = sma(prices[:day + 1], slow)
        f, s = fast_ma[-1], slow_ma[-1]
        if f is None or s is None:
            return 0
        return 1 if f > s else -1
    return signal


# ── Strategy 2: Mean Reversion (Bollinger Bands) ──────────────────────────────
# Price deviates from its moving average; bet on reversion to the mean.
# Works in range-bound, low-trend markets.

def bollinger_signal(window: int = 20, n_std: float = 2.0):
    def signal(prices: list[float], day: int) -> int:
        series = prices[:day + 1]
        ma = sma(series, window)[-1]
        sd = rolling_std(series, window)[-1]
        if ma is None or sd is None or sd == 0:
            return 0
        upper = ma + n_std * sd
        lower = ma - n_std * sd
        p = prices[day]
        if p < lower:
            return 1    # oversold → long
        elif p > upper:
            return -1   # overbought → short
        return 0
    return signal


# ── Strategy 3: Momentum ──────────────────────────────────────────────────────
# Assets that performed well recently tend to keep outperforming (Jegadeesh
# & Titman 1993). Go long top-performing assets.

def momentum_signal(lookback: int = 60):
    def signal(prices: list[float], day: int) -> int:
        if day < lookback:
            return 0
        ret = (prices[day] - prices[day - lookback]) / prices[day - lookback]
        return 1 if ret > 0 else -1
    return signal


# ── Walk-Forward Validation ───────────────────────────────────────────────────

def walk_forward(
    prices: list[float],
    strategy_fn,
    train_ratio: float = 0.7,
) -> dict:
    """
    Split data into in-sample (train) and out-of-sample (test).
    Never test on data used to calibrate — a cardinal rule of backtesting.
    """
    split = int(len(prices) * train_ratio)
    train_prices = prices[:split]
    test_prices  = prices[split - 1:]   # overlap by 1 so indicators can warm up

    train_result = backtest(train_prices, strategy_fn)
    test_result  = backtest(test_prices, strategy_fn)

    return {
        "train": train_result,
        "test":  test_result,
        "split_day": split,
    }


# ── Simulate Price Data ───────────────────────────────────────────────────────

def simulate_prices(n: int = 500, mu: float = 0.0002,
                    sigma: float = 0.01, seed: int = 1) -> list[float]:
    random.seed(seed)
    prices = [100.0]
    for _ in range(n - 1):
        prices.append(prices[-1] * math.exp(random.gauss(mu, sigma)))
    return prices


def performance_summary(name: str, result: BacktestResult) -> None:
    eq = result.equity
    if len(eq) < 2:
        return
    ret = result.total_return
    # Drawdown
    peak, mdd = eq[0], 0.0
    for v in eq:
        peak = max(peak, v)
        mdd  = max(mdd, (peak - v) / peak)
    print(f"\n  [{name}]")
    print(f"    Total Return: {ret:.2%}")
    print(f"    # Trades:     {result.n_trades}")
    print(f"    Win Rate:     {result.win_rate:.1%}")
    print(f"    Max Drawdown: {mdd:.2%}")


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("MODULE 7: Algorithmic Strategies & Backtesting")
    print("=" * 55)

    prices = simulate_prices(n=500, mu=0.0003, sigma=0.012)

    print("\n--- SMA Crossover (20/50) ---")
    r = backtest(prices, sma_crossover_signal(20, 50))
    performance_summary("SMA Crossover", r)

    print("\n--- Bollinger Bands Mean Reversion (20-day, 2σ) ---")
    r = backtest(prices, bollinger_signal(20, 2.0))
    performance_summary("Bollinger Bands", r)

    print("\n--- Momentum (60-day lookback) ---")
    r = backtest(prices, momentum_signal(60))
    performance_summary("Momentum", r)

    print("\n--- Buy & Hold (benchmark) ---")
    bah_return = (prices[-1] - prices[0]) / prices[0]
    print(f"\n  [Buy & Hold]\n    Total Return: {bah_return:.2%}")

    print("\n--- Walk-Forward Validation (70/30 split) ---")
    wf = walk_forward(prices, sma_crossover_signal(20, 50))
    performance_summary("SMA In-Sample  (train)", wf["train"])
    performance_summary("SMA Out-of-Sample (test)", wf["test"])
    print(f"\n  Split at day {wf['split_day']} / {len(prices)}")
    print("  (Out-of-sample result is what matters; in-sample can overfit)")
