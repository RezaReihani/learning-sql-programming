"""
Module 2: Statistics for Finance
==================================
Financial returns are random variables. This module covers the statistical
tools used to describe, model, and analyse them.

Topics:
  - Return calculations (simple vs log)
  - Descriptive statistics: mean, variance, skewness, kurtosis
  - Normal distribution & the fat-tail problem
  - Correlation & covariance
  - Linear regression (beta / alpha)
  - Central Limit Theorem intuition
"""

import math
import random
from typing import Sequence


# ── 1. Return Calculations ────────────────────────────────────────────────────

def simple_return(p0: float, p1: float) -> float:
    """R = (P1 - P0) / P0"""
    return (p1 - p0) / p0


def log_return(p0: float, p1: float) -> float:
    """r = ln(P1/P0)  — additive across time, preferred in quant finance."""
    return math.log(p1 / p0)


def prices_to_log_returns(prices: Sequence[float]) -> list[float]:
    return [log_return(prices[i], prices[i + 1]) for i in range(len(prices) - 1)]


def total_return_from_log(log_returns: Sequence[float]) -> float:
    """Compound a series of log returns back into a total simple return."""
    return math.exp(sum(log_returns)) - 1


# ── 2. Descriptive Statistics ─────────────────────────────────────────────────

def mean(data: Sequence[float]) -> float:
    return sum(data) / len(data)


def variance(data: Sequence[float], ddof: int = 1) -> float:
    """Sample variance (ddof=1) or population variance (ddof=0)."""
    m = mean(data)
    return sum((x - m) ** 2 for x in data) / (len(data) - ddof)


def std_dev(data: Sequence[float], ddof: int = 1) -> float:
    return math.sqrt(variance(data, ddof))


def annualise_vol(daily_vol: float, trading_days: int = 252) -> float:
    """Volatility scales with sqrt(time)."""
    return daily_vol * math.sqrt(trading_days)


def skewness(data: Sequence[float]) -> float:
    """Measure of asymmetry. Negative skew = fat left tail (bad for longs)."""
    m, s, n = mean(data), std_dev(data), len(data)
    return sum(((x - m) / s) ** 3 for x in data) * n / ((n - 1) * (n - 2))


def kurtosis(data: Sequence[float]) -> float:
    """Excess kurtosis. >0 means fatter tails than normal (leptokurtic)."""
    m, s, n = mean(data), std_dev(data), len(data)
    raw = sum(((x - m) / s) ** 4 for x in data) / n
    return raw - 3  # excess kurtosis relative to normal distribution


# ── 3. Normal Distribution Helpers ───────────────────────────────────────────

def _erf(x: float) -> float:
    """Approximation of the error function (Abramowitz & Stegun)."""
    t = 1 / (1 + 0.3275911 * abs(x))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 +
           t * (-1.453152027 + t * 1.061405429))))
    result = 1 - poly * math.exp(-x * x)
    return result if x >= 0 else -result


def norm_cdf(x: float) -> float:
    """CDF of the standard normal N(0,1)."""
    return 0.5 * (1 + _erf(x / math.sqrt(2)))


def norm_ppf(p: float) -> float:
    """Percent-point function (inverse CDF). Rational approximation."""
    if p <= 0 or p >= 1:
        raise ValueError("p must be in (0, 1)")
    # Beasley-Springer-Moro algorithm
    c = [2.515517, 0.802853, 0.010328]
    d = [1.432788, 0.189269, 0.001308]
    if p < 0.5:
        t = math.sqrt(-2 * math.log(p))
        sign = -1
    else:
        t = math.sqrt(-2 * math.log(1 - p))
        sign = 1
    num = c[0] + c[1] * t + c[2] * t ** 2
    den = 1 + d[0] * t + d[1] * t ** 2 + d[2] * t ** 3
    return sign * (t - num / den)


# ── 4. Covariance & Correlation ───────────────────────────────────────────────

def covariance(x: Sequence[float], y: Sequence[float], ddof: int = 1) -> float:
    mx, my = mean(x), mean(y)
    n = len(x)
    return sum((x[i] - mx) * (y[i] - my) for i in range(n)) / (n - ddof)


def correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Pearson r. Range [-1, 1]. 0 = uncorrelated."""
    return covariance(x, y) / (std_dev(x) * std_dev(y))


# ── 5. Linear Regression: Beta & Alpha ───────────────────────────────────────

def ols(x: Sequence[float], y: Sequence[float]) -> tuple[float, float]:
    """
    OLS regression: y = alpha + beta * x
    In finance: y = stock returns, x = market returns
    beta > 1 → more volatile than the market
    alpha > 0 → excess return above what beta predicts (skill / luck)
    """
    beta = covariance(x, y) / variance(x)
    alpha = mean(y) - beta * mean(x)
    return alpha, beta


def r_squared(x: Sequence[float], y: Sequence[float]) -> float:
    """R² measures how much variance in y is explained by x."""
    r = correlation(x, y)
    return r ** 2


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(42)

    print("=" * 55)
    print("MODULE 2: Statistics for Finance")
    print("=" * 55)

    # Simulate daily prices with a drift
    prices = [100.0]
    for _ in range(252):
        shock = random.gauss(0.0004, 0.01)  # ~10% annual vol
        prices.append(prices[-1] * math.exp(shock))

    returns = prices_to_log_returns(prices)

    print("\n--- Returns ---")
    print(f"Simulated 1 year of daily prices ({len(prices)} days)")
    print(f"Total return: {total_return_from_log(returns):.2%}")

    print("\n--- Descriptive Stats ---")
    m  = mean(returns)
    s  = std_dev(returns)
    sk = skewness(returns)
    ku = kurtosis(returns)
    print(f"Daily mean:       {m:.6f}  ({m * 252:.2%} annualised)")
    print(f"Daily vol:        {s:.6f}  ({annualise_vol(s):.2%} annualised)")
    print(f"Skewness:         {sk:.4f}  (negative = left-tail heavier)")
    print(f"Excess kurtosis:  {ku:.4f}  (>0 = fat tails)")

    print("\n--- Normal Distribution ---")
    z = norm_ppf(0.01)
    print(f"1% quantile of N(0,1):  {z:.4f}")
    print(f"P(Z < -1.645):          {norm_cdf(-1.645):.4f}  (≈ 5%)")

    print("\n--- Correlation & Beta ---")
    # market returns slightly correlated with stock
    mkt = [r + random.gauss(0, 0.005) for r in returns]
    corr = correlation(returns, mkt)
    print(f"Stock-market correlation: {corr:.4f}")
    alpha, beta = ols(mkt, returns)
    r2 = r_squared(mkt, returns)
    print(f"Alpha: {alpha:.6f}  Beta: {beta:.4f}  R²: {r2:.4f}")
    print(f"Beta {beta:.2f} means stock moves ~{beta:.0%} as much as the market")
