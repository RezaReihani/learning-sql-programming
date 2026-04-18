"""
Module 4: Options Pricing & the Greeks
=========================================
Options are derivative contracts that give the right (not obligation) to
buy (call) or sell (put) an asset at a fixed price (strike K) by expiry T.

Topics:
  - Put-Call Parity
  - Black-Scholes formula (European options)
  - The Greeks: Delta, Gamma, Theta, Vega, Rho
  - Implied Volatility (via bisection)
  - Binomial Tree pricing
"""

import math


# ── Normal distribution helpers ───────────────────────────────────────────────

def _erf(x: float) -> float:
    t = 1 / (1 + 0.3275911 * abs(x))
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
           + t * (-1.453152027 + t * 1.061405429))))
    result = 1 - poly * math.exp(-x * x)
    return result if x >= 0 else -result


def N(x: float) -> float:
    """Standard normal CDF."""
    return 0.5 * (1 + _erf(x / math.sqrt(2)))


def n(x: float) -> float:
    """Standard normal PDF."""
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


# ── 1. Black-Scholes Formula ─────────────────────────────────────────────────
# Assumptions: log-normal prices, constant vol, no dividends, no arbitrage.

def bs_d1(S: float, K: float, r: float, sigma: float, T: float) -> float:
    """d1 = [ln(S/K) + (r + σ²/2)T] / (σ√T)"""
    return (math.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * math.sqrt(T))


def bs_call(S: float, K: float, r: float, sigma: float, T: float) -> float:
    """
    Black-Scholes call price.
    S = spot price, K = strike, r = risk-free rate, sigma = vol, T = years to expiry.
    """
    d1 = bs_d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    return S * N(d1) - K * math.exp(-r * T) * N(d2)


def bs_put(S: float, K: float, r: float, sigma: float, T: float) -> float:
    """Black-Scholes put price (derived from put-call parity)."""
    d1 = bs_d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    return K * math.exp(-r * T) * N(-d2) - S * N(-d1)


# ── 2. Put-Call Parity ────────────────────────────────────────────────────────
# C - P = S - K * e^(-rT)
# Holds in the absence of arbitrage. Lets you derive put price from call.

def parity_check(S, K, r, sigma, T):
    c = bs_call(S, K, r, sigma, T)
    p = bs_put(S, K, r, sigma, T)
    lhs = c - p
    rhs = S - K * math.exp(-r * T)
    return lhs, rhs  # should be equal


# ── 3. The Greeks ─────────────────────────────────────────────────────────────

def delta_call(S, K, r, sigma, T) -> float:
    """∂C/∂S — hedge ratio: shares needed to delta-hedge one call."""
    return N(bs_d1(S, K, r, sigma, T))


def delta_put(S, K, r, sigma, T) -> float:
    return delta_call(S, K, r, sigma, T) - 1


def gamma(S, K, r, sigma, T) -> float:
    """∂²C/∂S² — rate of change of delta. Same for calls and puts."""
    d1 = bs_d1(S, K, r, sigma, T)
    return n(d1) / (S * sigma * math.sqrt(T))


def theta_call(S, K, r, sigma, T) -> float:
    """∂C/∂t — time decay (per day). Usually negative: options lose value over time."""
    d1 = bs_d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    term1 = -S * n(d1) * sigma / (2 * math.sqrt(T))
    term2 = -r * K * math.exp(-r * T) * N(d2)
    return (term1 + term2) / 365


def vega(S, K, r, sigma, T) -> float:
    """∂C/∂σ — sensitivity to 1% change in vol. Same for calls and puts."""
    d1 = bs_d1(S, K, r, sigma, T)
    return S * n(d1) * math.sqrt(T) / 100  # per 1% vol move


def rho_call(S, K, r, sigma, T) -> float:
    """∂C/∂r — sensitivity to interest rate change (per 1%)."""
    d1 = bs_d1(S, K, r, sigma, T)
    d2 = d1 - sigma * math.sqrt(T)
    return K * T * math.exp(-r * T) * N(d2) / 100


# ── 4. Implied Volatility ─────────────────────────────────────────────────────

def implied_vol(market_price: float, S, K, r, T,
                option_type: str = "call",
                tol: float = 1e-8) -> float:
    """
    Find σ such that BS price = market_price.
    Markets quote options in vol terms (IV), not dollar price.
    IV surface (vol vs strike/maturity) reveals market's risk expectations.
    """
    lo, hi = 1e-6, 10.0
    pricer = bs_call if option_type == "call" else bs_put
    for _ in range(200):
        mid = (lo + hi) / 2
        price = pricer(S, K, r, mid, T)
        if price < market_price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


# ── 5. Binomial Tree (CRR model) ─────────────────────────────────────────────
# Discretises the stock path into up/down moves. Converges to BS as n→∞.
# Can price American options (early exercise) unlike closed-form BS.

def binomial_option(S, K, r, sigma, T, n_steps: int,
                    option_type: str = "call",
                    style: str = "european") -> float:
    dt = T / n_steps
    u  = math.exp(sigma * math.sqrt(dt))      # up factor
    d  = 1 / u                                  # down factor (recombining tree)
    p  = (math.exp(r * dt) - d) / (u - d)      # risk-neutral probability
    disc = math.exp(-r * dt)

    # Terminal payoffs
    payoff = bs_call if option_type == "call" else bs_put
    nodes = [
        max(S * u ** j * d ** (n_steps - j) - K, 0) if option_type == "call"
        else max(K - S * u ** j * d ** (n_steps - j), 0)
        for j in range(n_steps + 1)
    ]

    # Backward induction
    for i in range(n_steps - 1, -1, -1):
        for j in range(i + 1):
            continuation = disc * (p * nodes[j + 1] + (1 - p) * nodes[j])
            if style == "american":
                stock_price = S * u ** j * d ** (i - j)
                intrinsic = max(stock_price - K, 0) if option_type == "call" \
                            else max(K - stock_price, 0)
                nodes[j] = max(continuation, intrinsic)
            else:
                nodes[j] = continuation

    return nodes[0]


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    S, K, r, sigma, T = 100, 100, 0.05, 0.20, 1.0  # ATM, 1-year option

    print("=" * 55)
    print("MODULE 4: Options Pricing & the Greeks")
    print("=" * 55)

    c = bs_call(S, K, r, sigma, T)
    p = bs_put(S, K, r, sigma, T)
    print(f"\n--- Black-Scholes (S={S}, K={K}, r={r:.0%}, σ={sigma:.0%}, T={T}yr) ---")
    print(f"Call price: ${c:.4f}")
    print(f"Put  price: ${p:.4f}")

    lhs, rhs = parity_check(S, K, r, sigma, T)
    print(f"\n--- Put-Call Parity ---")
    print(f"C - P = {lhs:.4f}  |  S - Ke^(-rT) = {rhs:.4f}  ✓")

    print(f"\n--- Greeks (Call) ---")
    print(f"Delta:  {delta_call(S, K, r, sigma, T):.4f}  (buy {delta_call(S, K, r, sigma, T):.0%} shares to hedge)")
    print(f"Gamma:  {gamma(S, K, r, sigma, T):.4f}  (delta changes this much per $1 move)")
    print(f"Theta:  ${theta_call(S, K, r, sigma, T):.4f}/day  (time decay)")
    print(f"Vega:   ${vega(S, K, r, sigma, T):.4f}/1% vol")
    print(f"Rho:    ${rho_call(S, K, r, sigma, T):.4f}/1% rate")

    print(f"\n--- Implied Volatility ---")
    market_price = 12.0  # observed market price
    iv = implied_vol(market_price, S, K, r, T)
    print(f"Market call price ${market_price:.2f} → IV = {iv:.2%}")
    print(f"Verify: BS({iv:.4f}) = ${bs_call(S, K, r, iv, T):.4f}")

    print(f"\n--- Binomial Tree (n=200 steps) ---")
    c_bin = binomial_option(S, K, r, sigma, T, 200, "call", "european")
    p_amer = binomial_option(S, K, r, sigma, T, 200, "put", "american")
    print(f"European call (binomial): ${c_bin:.4f}  (BS: ${c:.4f})")
    print(f"American put  (binomial): ${p_amer:.4f}  (European: ${p:.4f})")
    print(f"American premium: ${p_amer - p:.4f}  (value of early exercise)")
