"""
Module 6: Fixed Income
========================
Bonds are the world's largest asset class (~$130 trillion). Understanding
bond math is essential for rates trading, ALM, and macro strategy.

Topics:
  - Bond pricing from cash flows
  - Yield to Maturity (YTM)
  - Duration (Macaulay & Modified)
  - Convexity
  - Yield curve: spot, forward, par rates
  - Duration-based hedging
"""

import math


# ── 1. Bond Pricing ───────────────────────────────────────────────────────────
# A bond pays periodic coupons + face value at maturity.
# Price = PV of all cash flows discounted at the yield.

def bond_price(face: float, coupon_rate: float, ytm: float,
               periods: int, freq: int = 2) -> float:
    """
    Price a fixed-coupon bond.
    face        = par value (e.g. 1000)
    coupon_rate = annual coupon rate (e.g. 0.05 for 5%)
    ytm         = annual yield to maturity
    periods     = total coupon payments remaining
    freq        = payments per year (2 = semi-annual, standard for US Treasuries)
    """
    c   = face * coupon_rate / freq   # periodic coupon
    r   = ytm / freq                   # periodic yield
    pv_coupons = c * (1 - (1 + r) ** -periods) / r
    pv_face    = face / (1 + r) ** periods
    return pv_coupons + pv_face


def bond_cash_flows(face: float, coupon_rate: float,
                    periods: int, freq: int = 2) -> list[tuple[float, float]]:
    """Returns list of (time_in_years, cash_flow) tuples."""
    c = face * coupon_rate / freq
    flows = [(t / freq, c) for t in range(1, periods)]
    flows.append((periods / freq, c + face))  # final coupon + face
    return flows


# ── 2. Yield to Maturity (bisection) ─────────────────────────────────────────
# YTM = the single discount rate that makes PV of cash flows equal to price.
# It's the bond's implied IRR.

def ytm(price: float, face: float, coupon_rate: float,
        periods: int, freq: int = 2,
        tol: float = 1e-10) -> float:
    """Solve for YTM numerically."""
    lo, hi = 1e-8, 10.0
    for _ in range(200):
        mid = (lo + hi) / 2
        p   = bond_price(face, coupon_rate, mid, periods, freq)
        if p > price:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


# ── 3. Duration ───────────────────────────────────────────────────────────────

def macaulay_duration(face: float, coupon_rate: float, ytm_rate: float,
                      periods: int, freq: int = 2) -> float:
    """
    Macaulay Duration = weighted average time to receive cash flows (in years).
    D = Σ [t · PV(CF_t)] / Price
    Intuition: a zero-coupon bond's duration equals its maturity.
    A coupon bond's duration < maturity (some cash comes earlier).
    """
    c   = face * coupon_rate / freq
    r   = ytm_rate / freq
    price = bond_price(face, coupon_rate, ytm_rate, periods, freq)
    weighted_sum = sum(
        (t / freq) * (c / (1 + r) ** t)
        for t in range(1, periods)
    )
    weighted_sum += (periods / freq) * ((c + face) / (1 + r) ** periods)
    return weighted_sum / price


def modified_duration(mac_dur: float, ytm_rate: float, freq: int = 2) -> float:
    """
    Modified Duration = Macaulay Duration / (1 + y/m)
    Measures % price change for a 1% (100 bps) change in yield.
    ΔP/P ≈ -MD · Δy
    """
    return mac_dur / (1 + ytm_rate / freq)


def dollar_duration(price: float, mod_dur: float) -> float:
    """DV01-adjacent: $ price change per 1% yield move."""
    return price * mod_dur / 100


def dv01(price: float, mod_dur: float) -> float:
    """Dollar Value of 1 basis point (0.01%) yield change."""
    return price * mod_dur / 10_000


# ── 4. Convexity ──────────────────────────────────────────────────────────────
# Duration is a linear approximation. Convexity captures the curvature.
# Full price change: ΔP/P ≈ -MD·Δy + ½·C·(Δy)²
# Positive convexity is good: bond gains more when yields fall than it loses when yields rise.

def convexity(face: float, coupon_rate: float, ytm_rate: float,
              periods: int, freq: int = 2) -> float:
    """
    C = Σ [t(t+1) · PV(CF_t)] / [(1+y/m)² · Price · m²]
    """
    c     = face * coupon_rate / freq
    r     = ytm_rate / freq
    price = bond_price(face, coupon_rate, ytm_rate, periods, freq)
    weighted = sum(
        t * (t + 1) * (c / (1 + r) ** t) for t in range(1, periods)
    )
    weighted += periods * (periods + 1) * ((c + face) / (1 + r) ** periods)
    return weighted / ((1 + r) ** 2 * price * freq ** 2)


def price_change_estimate(price: float, mod_dur: float,
                          conv: float, delta_y: float) -> float:
    """
    Second-order Taylor approximation of price change.
    ΔP ≈ -MD · Δy · P + ½ · C · (Δy)² · P
    """
    return price * (-mod_dur * delta_y + 0.5 * conv * delta_y ** 2)


# ── 5. Yield Curve: Bootstrapping Spot Rates ─────────────────────────────────
# The yield curve shows YTMs vs maturities. Spot rates are zero-coupon yields
# bootstrapped from par bond prices.

def bootstrap_spot_rates(par_rates: list[float], freq: int = 2) -> list[float]:
    """
    Given a list of par rates for maturities 1/freq, 2/freq, ..., n/freq years,
    bootstrap the zero-coupon (spot) rate for each maturity.
    """
    spot_rates = []
    for i, par in enumerate(par_rates):
        c = par / freq  # coupon per period on a par bond
        # PV of prior coupons using already-known spot rates
        pv_coupons = sum(
            c / (1 + spot_rates[j] / freq) ** (j + 1)
            for j in range(i)
        )
        # Solve for spot rate at period i+1
        # 1 = pv_coupons + (1 + c) / (1 + s/freq)^(i+1)
        discount_factor = (1 + c) / (1 - pv_coupons)
        s = (discount_factor ** (1 / (i + 1)) - 1) * freq
        spot_rates.append(s)
    return spot_rates


def forward_rate(spot1: float, t1: float, spot2: float, t2: float) -> float:
    """
    Implied forward rate between t1 and t2.
    f(t1,t2) = [(1+s2)^t2 / (1+s1)^t1]^(1/(t2-t1)) - 1
    Represents the market's expectation of the future short rate.
    """
    return ((1 + spot2) ** t2 / (1 + spot1) ** t1) ** (1 / (t2 - t1)) - 1


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("MODULE 6: Fixed Income")
    print("=" * 55)

    face, coupon_rate, periods, freq = 1000, 0.05, 20, 2  # 5% 10-yr semi-annual

    print("\n--- Bond Pricing ---")
    for y in [0.03, 0.05, 0.07]:
        p = bond_price(face, coupon_rate, y, periods, freq)
        label = "premium" if p > face else "discount" if p < face else "par"
        print(f"  YTM={y:.0%}: Price=${p:.2f} ({label})")
    print("(Bond price and yield move in opposite directions)")

    print("\n--- Yield to Maturity ---")
    price = 950.0
    y = ytm(price, face, coupon_rate, periods, freq)
    print(f"  Price=${price} → YTM={y:.4%}")

    print("\n--- Duration & Convexity (YTM=5%) ---")
    y = 0.05
    price = bond_price(face, coupon_rate, y, periods, freq)
    mac  = macaulay_duration(face, coupon_rate, y, periods, freq)
    mod  = modified_duration(mac, y, freq)
    conv = convexity(face, coupon_rate, y, periods, freq)
    dv   = dv01(price, mod)
    print(f"  Price:             ${price:.2f}")
    print(f"  Macaulay Duration: {mac:.4f} years")
    print(f"  Modified Duration: {mod:.4f}")
    print(f"  DV01:              ${dv:.4f} per $1,000 face  (per bp)")
    print(f"  Convexity:         {conv:.4f}")

    print("\n--- Price Sensitivity (first vs second order) ---")
    for dy in [-0.01, +0.01, -0.02, +0.02]:
        approx  = price_change_estimate(price, mod, conv, dy)
        actual  = bond_price(face, coupon_rate, y + dy, periods, freq) - price
        print(f"  Δy={dy*100:+.0f}bp: approx=${approx:.2f}, actual=${actual:.2f}")

    print("\n--- Spot Rate Bootstrapping ---")
    # Hypothetical par rate curve (1y, 2y, 3y, 4y, 5y) — semi-annual
    par_rates = [0.02, 0.025, 0.030, 0.033, 0.035]
    periods_per_mat = [2, 4, 6, 8, 10]
    par_2 = [r / 2 for r in par_rates]  # convert to semi-annual par rates for bootstrap
    spots = bootstrap_spot_rates(par_rates, freq=2)
    print("  Maturity | Par Rate | Spot Rate")
    for i, (par, spot) in enumerate(zip(par_rates, spots)):
        mat = (i + 1)
        print(f"  {mat}yr      | {par:.2%}     | {spot:.4%}")

    print("\n--- Implied Forward Rates ---")
    for i in range(1, len(spots)):
        fwd = forward_rate(spots[i - 1], i, spots[i], i + 1)
        print(f"  f({i}yr, {i+1}yr) = {fwd:.4%}")
