"""
Module 3: Modern Portfolio Theory (MPT)
=========================================
Harry Markowitz (1952) showed that combining assets reduces risk through
diversification — the only free lunch in finance.

Topics:
  - Portfolio return & variance (2-asset and N-asset)
  - Efficient Frontier
  - Sharpe Ratio & tangency portfolio
  - Capital Market Line
  - Minimum-Variance Portfolio
"""

import math
import random


# ── Helpers (pure Python, no numpy) ──────────────────────────────────────────

def dot(a: list, b: list) -> float:
    return sum(x * y for x, y in zip(a, b))


def mat_vec(M: list[list], v: list) -> list:
    return [dot(row, v) for row in M]


def vec_quad(v: list, M: list[list]) -> float:
    """v^T M v"""
    return dot(v, mat_vec(M, v))


# ── 1. Two-Asset Portfolio ────────────────────────────────────────────────────

def two_asset_return(w1: float, mu1: float, mu2: float) -> float:
    """Expected return of a portfolio with weight w1 in asset 1."""
    return w1 * mu1 + (1 - w1) * mu2


def two_asset_variance(w1: float, sig1: float, sig2: float, rho: float) -> float:
    """
    σ²_p = w1²σ1² + w2²σ2² + 2·w1·w2·σ1·σ2·ρ
    ρ = correlation between the two assets.
    When ρ < 1, portfolio vol < weighted average vol → diversification benefit.
    """
    w2 = 1 - w1
    return (w1 ** 2 * sig1 ** 2
            + w2 ** 2 * sig2 ** 2
            + 2 * w1 * w2 * sig1 * sig2 * rho)


def min_variance_weight(sig1: float, sig2: float, rho: float) -> float:
    """Analytical minimum-variance weight for a 2-asset portfolio."""
    num = sig2 ** 2 - rho * sig1 * sig2
    den = sig1 ** 2 + sig2 ** 2 - 2 * rho * sig1 * sig2
    return num / den


# ── 2. N-Asset Portfolio (matrix form) ───────────────────────────────────────

def portfolio_return(weights: list[float], means: list[float]) -> float:
    return dot(weights, means)


def portfolio_variance(weights: list[float], cov_matrix: list[list[float]]) -> float:
    """σ²_p = w^T Σ w"""
    return vec_quad(weights, cov_matrix)


def portfolio_std(weights: list[float], cov_matrix: list[list[float]]) -> float:
    return math.sqrt(portfolio_variance(weights, cov_matrix))


# ── 3. Sharpe Ratio ──────────────────────────────────────────────────────────

def sharpe_ratio(ret: float, rf: float, vol: float) -> float:
    """
    Sharpe = (E[R] - Rf) / σ
    Measures excess return per unit of total risk.
    Higher is better. Negative Sharpe → worse than risk-free asset.
    """
    return (ret - rf) / vol


# ── 4. Monte Carlo Efficient Frontier ────────────────────────────────────────

def random_weights(n: int) -> list[float]:
    w = [random.random() for _ in range(n)]
    total = sum(w)
    return [x / total for x in w]


def simulate_portfolios(
    means: list[float],
    cov: list[list[float]],
    rf: float,
    n_simulations: int = 5000,
) -> list[dict]:
    results = []
    for _ in range(n_simulations):
        w = random_weights(len(means))
        ret = portfolio_return(w, means)
        vol = portfolio_std(w, cov)
        sr  = sharpe_ratio(ret, rf, vol)
        results.append({"weights": w, "return": ret, "vol": vol, "sharpe": sr})
    return results


def find_max_sharpe(portfolios: list[dict]) -> dict:
    return max(portfolios, key=lambda p: p["sharpe"])


def find_min_variance(portfolios: list[dict]) -> dict:
    return min(portfolios, key=lambda p: p["vol"])


# ── 5. Capital Market Line ────────────────────────────────────────────────────

def cml_return(rf: float, sharpe: float, vol: float) -> float:
    """Point on the CML: E[R] = Rf + Sharpe * σ"""
    return rf + sharpe * vol


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    random.seed(0)

    print("=" * 55)
    print("MODULE 3: Modern Portfolio Theory")
    print("=" * 55)

    print("\n--- 2-Asset Diversification ---")
    mu1, mu2 = 0.12, 0.08
    sig1, sig2 = 0.20, 0.15
    for rho in [1.0, 0.5, 0.0, -0.5]:
        w = 0.6
        ret = two_asset_return(w, mu1, mu2)
        vol = math.sqrt(two_asset_variance(w, sig1, sig2, rho))
        print(f"  ρ={rho:+.1f} → return={ret:.2%}, vol={vol:.2%}")
    print("(Lower ρ → lower portfolio vol for same return)")

    print("\n--- Minimum-Variance Portfolio (2 assets, ρ=0.3) ---")
    rho = 0.3
    w_mv = min_variance_weight(sig1, sig2, rho)
    ret_mv = two_asset_return(w_mv, mu1, mu2)
    vol_mv = math.sqrt(two_asset_variance(w_mv, sig1, sig2, rho))
    print(f"  Optimal weight in Asset 1: {w_mv:.2%}")
    print(f"  Min-Var portfolio: return={ret_mv:.2%}, vol={vol_mv:.2%}")

    print("\n--- 3-Asset Monte Carlo Efficient Frontier ---")
    # Three hypothetical assets: equities, bonds, gold
    means = [0.10, 0.04, 0.06]
    cov = [
        [0.0400, 0.0020, 0.0050],
        [0.0020, 0.0025, 0.0010],
        [0.0050, 0.0010, 0.0225],
    ]
    rf = 0.02

    portfolios = simulate_portfolios(means, cov, rf, n_simulations=3000)
    best = find_max_sharpe(portfolios)
    minv = find_min_variance(portfolios)

    print(f"  Simulated {len(portfolios):,} random portfolios")
    print(f"\n  Max Sharpe portfolio:")
    print(f"    Return={best['return']:.2%}  Vol={best['vol']:.2%}  Sharpe={best['sharpe']:.3f}")
    names = ["Equities", "Bonds", "Gold"]
    print("    Weights: " + "  ".join(f"{n}={w:.1%}" for n, w in zip(names, best["weights"])))

    print(f"\n  Min Variance portfolio:")
    print(f"    Return={minv['return']:.2%}  Vol={minv['vol']:.2%}  Sharpe={minv['sharpe']:.3f}")
    print("    Weights: " + "  ".join(f"{n}={w:.1%}" for n, w in zip(names, minv["weights"])))

    print("\n--- Capital Market Line ---")
    tangent_sharpe = best["sharpe"]
    for target_vol in [0.05, 0.10, 0.15, 0.20]:
        cml = cml_return(rf, tangent_sharpe, target_vol)
        print(f"  CML at σ={target_vol:.0%} → E[R]={cml:.2%}")
