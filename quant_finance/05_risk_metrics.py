"""
Module 5: Risk Metrics
========================
"Risk" in finance means more than volatility. This module covers industry-
standard measures used by risk managers, regulators, and portfolio managers.

Topics:
  - Value at Risk (VaR): parametric, historical, Monte Carlo
  - Conditional VaR / Expected Shortfall (CVaR/ES)
  - Maximum Drawdown
  - Sharpe, Sortino, Calmar ratios
  - Beta & Tracking Error
"""

import math
import random


# ── Helpers ───────────────────────────────────────────────────────────────────

def mean(data):
    return sum(data) / len(data)


def std_dev(data, ddof=1):
    m = mean(data)
    return math.sqrt(sum((x - m) ** 2 for x in data) / (len(data) - ddof))


def _erf(x):
    t = 1 / (1 + 0.3275911 * abs(x))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
           + t * (-1.453152027 + t * 1.061405429))))
    result = 1 - poly * math.exp(-x * x)
    return result if x >= 0 else -result


def norm_ppf(p):
    if p <= 0 or p >= 1:
        raise ValueError("p must be in (0,1)")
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


# ── 1. Value at Risk (VaR) ────────────────────────────────────────────────────
# VaR at confidence level α = the loss you won't exceed with probability α.
# e.g. 95% daily VaR of $10k means: on 95% of days, you won't lose more than $10k.
# Regulatory standard (Basel): 99% 10-day VaR.

def var_parametric(portfolio_value: float, mu: float, sigma: float,
                   confidence: float = 0.95, horizon: int = 1) -> float:
    """
    Assumes returns are normally distributed.
    VaR = -(μ·h - z·σ·√h) · Portfolio Value
    """
    z = norm_ppf(1 - confidence)  # negative (left tail)
    daily_loss = -(mu * horizon + z * sigma * math.sqrt(horizon))
    return portfolio_value * daily_loss


def var_historical(returns: list[float], portfolio_value: float,
                   confidence: float = 0.95) -> float:
    """
    No distribution assumption — use empirical percentile of actual returns.
    More realistic but requires sufficient history.
    """
    sorted_r = sorted(returns)
    idx = int((1 - confidence) * len(sorted_r))
    return -sorted_r[idx] * portfolio_value


def var_monte_carlo(portfolio_value: float, mu: float, sigma: float,
                    confidence: float = 0.95, n_sims: int = 100_000,
                    horizon: int = 1) -> float:
    """
    Simulate return distribution; take empirical percentile.
    Flexible: can model fat tails, correlations, non-linearities.
    """
    sim_returns = sorted(
        random.gauss(mu * horizon, sigma * math.sqrt(horizon))
        for _ in range(n_sims)
    )
    idx = int((1 - confidence) * n_sims)
    return -sim_returns[idx] * portfolio_value


# ── 2. Conditional VaR (CVaR / Expected Shortfall) ───────────────────────────
# CVaR = average loss *given* that the loss exceeds VaR.
# Captures tail risk that VaR ignores. Preferred by academics and Basel III.

def cvar_historical(returns: list[float], portfolio_value: float,
                    confidence: float = 0.95) -> float:
    sorted_r = sorted(returns)
    cutoff_idx = int((1 - confidence) * len(sorted_r))
    tail_returns = sorted_r[:cutoff_idx + 1]
    return -mean(tail_returns) * portfolio_value


def cvar_parametric(portfolio_value: float, mu: float, sigma: float,
                    confidence: float = 0.95) -> float:
    """
    Closed-form under normality:
    CVaR = -(μ - σ · φ(z_α) / (1-α))
    where φ = normal PDF, z_α = α quantile.
    """
    z = norm_ppf(1 - confidence)
    pdf_z = math.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)
    es = -(mu - sigma * pdf_z / (1 - confidence))
    return portfolio_value * es


# ── 3. Drawdown Analysis ──────────────────────────────────────────────────────

def equity_curve(returns: list[float], initial: float = 1.0) -> list[float]:
    """Convert a return series to a cumulative equity (wealth) curve."""
    curve = [initial]
    for r in returns:
        curve.append(curve[-1] * (1 + r))
    return curve


def max_drawdown(equity: list[float]) -> float:
    """
    MDD = max peak-to-trough decline, expressed as a fraction.
    Key metric for trend-following strategies.
    """
    peak = equity[0]
    mdd = 0.0
    for v in equity:
        peak = max(peak, v)
        dd = (peak - v) / peak
        mdd = max(mdd, dd)
    return mdd


def drawdown_series(equity: list[float]) -> list[float]:
    """Drawdown at each point in time."""
    peak = equity[0]
    result = []
    for v in equity:
        peak = max(peak, v)
        result.append((peak - v) / peak)
    return result


# ── 4. Performance Ratios ─────────────────────────────────────────────────────

def annualise(daily_val: float, power: float, trading_days: int = 252) -> float:
    return daily_val * trading_days ** power


def sharpe(returns: list[float], rf_daily: float = 0.0) -> float:
    """(E[R] - Rf) / σ, annualised."""
    excess = [r - rf_daily for r in returns]
    return annualise(mean(excess), 0.5) / annualise(std_dev(excess), 0.5)


def sortino(returns: list[float], rf_daily: float = 0.0,
            target: float = 0.0) -> float:
    """
    Like Sharpe but denominator uses only downside deviation.
    Penalises harmful volatility (losses) not beneficial volatility (gains).
    """
    excess = [r - rf_daily for r in returns]
    downside = [min(r - target, 0) for r in returns]
    downside_vol = math.sqrt(sum(d ** 2 for d in downside) / len(downside))
    if downside_vol == 0:
        return float("inf")
    return annualise(mean(excess), 0.5) / annualise(downside_vol, 0.5)


def calmar(returns: list[float]) -> float:
    """
    CAGR / Max Drawdown. Common in hedge fund due diligence.
    Measures return per unit of worst observed loss.
    """
    total = math.prod(1 + r for r in returns)
    cagr = total ** (252 / len(returns)) - 1
    equity = equity_curve(returns)
    mdd = max_drawdown(equity)
    return cagr / mdd if mdd > 0 else float("inf")


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(7)

    print("=" * 55)
    print("MODULE 5: Risk Metrics")
    print("=" * 55)

    # Simulate a year of daily returns (slight positive drift, 15% annual vol)
    daily_mu    = 0.08 / 252
    daily_sigma = 0.15 / math.sqrt(252)
    returns = [random.gauss(daily_mu, daily_sigma) for _ in range(252)]
    PV = 1_000_000  # $1 million portfolio

    print("\n--- Value at Risk ---")
    var_p  = var_parametric(PV, daily_mu, daily_sigma, 0.95)
    var_h  = var_historical(returns, PV, 0.95)
    var_mc = var_monte_carlo(PV, daily_mu, daily_sigma, 0.95)
    print(f"Parametric VaR (95%, 1-day): ${var_p:,.0f}")
    print(f"Historical VaR (95%, 1-day): ${var_h:,.0f}")
    print(f"Monte Carlo   (95%, 1-day): ${var_mc:,.0f}")

    print("\n--- CVaR / Expected Shortfall ---")
    cvar_h = cvar_historical(returns, PV, 0.95)
    cvar_p = cvar_parametric(PV, daily_mu, daily_sigma, 0.95)
    print(f"Historical CVaR: ${cvar_h:,.0f}  (always > VaR)")
    print(f"Parametric CVaR: ${cvar_p:,.0f}")

    print("\n--- Drawdown ---")
    eq = equity_curve(returns)
    mdd = max_drawdown(eq)
    final = eq[-1]
    print(f"Portfolio grew from $1.00 to ${final:.4f}")
    print(f"Max Drawdown: {mdd:.2%}")

    print("\n--- Performance Ratios ---")
    rf_daily = 0.04 / 252
    s  = sharpe(returns, rf_daily)
    so = sortino(returns, rf_daily)
    ca = calmar(returns)
    print(f"Sharpe  ratio: {s:.3f}  (>1 = good, >2 = great)")
    print(f"Sortino ratio: {so:.3f}  (higher weight to upside vol)")
    print(f"Calmar  ratio: {ca:.3f}  (CAGR / max drawdown)")
