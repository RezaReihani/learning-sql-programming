"""
Module 1: Financial Mathematics
================================
Core building block of quantitative finance: the time value of money.
$1 today is worth more than $1 tomorrow because it can be invested.

Topics:
  - Present Value / Future Value
  - Compounding frequencies
  - Net Present Value (NPV)
  - Internal Rate of Return (IRR)
  - Annuities & Perpetuities
"""

import math


# ── 1. Future Value & Present Value ──────────────────────────────────────────

def future_value(pv: float, r: float, n: float) -> float:
    """FV = PV * (1 + r)^n"""
    return pv * (1 + r) ** n


def present_value(fv: float, r: float, n: float) -> float:
    """PV = FV / (1 + r)^n"""
    return fv / (1 + r) ** n


# ── 2. Compounding Frequencies ────────────────────────────────────────────────
# Annual: (1 + r)^n
# Monthly: (1 + r/12)^(12n)
# Continuous: e^(r*n)  ← used heavily in options pricing

def fv_compounded(pv: float, annual_rate: float, periods_per_year: int, years: float) -> float:
    r = annual_rate / periods_per_year
    n = periods_per_year * years
    return pv * (1 + r) ** n


def fv_continuous(pv: float, r: float, t: float) -> float:
    """Continuous compounding: FV = PV * e^(r*t)"""
    return pv * math.exp(r * t)


def effective_annual_rate(nominal_rate: float, m: int) -> float:
    """EAR = (1 + r/m)^m - 1"""
    return (1 + nominal_rate / m) ** m - 1


# ── 3. Net Present Value ──────────────────────────────────────────────────────

def npv(rate: float, cash_flows: list[float]) -> float:
    """
    NPV = sum of CF_t / (1+r)^t  for t = 0..T
    Positive NPV → project adds value.
    """
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(cash_flows))


# ── 4. Internal Rate of Return (bisection method) ────────────────────────────

def irr(cash_flows: list[float], tol: float = 1e-8, max_iter: int = 1000) -> float:
    """
    IRR is the rate r where NPV(r) = 0.
    We find it numerically via bisection.
    """
    lo, hi = -0.999, 10.0
    for _ in range(max_iter):
        mid = (lo + hi) / 2
        if npv(mid, cash_flows) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return (lo + hi) / 2


# ── 5. Annuities & Perpetuities ───────────────────────────────────────────────

def pv_annuity(pmt: float, r: float, n: int) -> float:
    """PV of ordinary annuity: fixed payment every period for n periods."""
    if r == 0:
        return pmt * n
    return pmt * (1 - (1 + r) ** -n) / r


def pv_perpetuity(pmt: float, r: float) -> float:
    """PV of perpetuity: fixed payment forever. PV = PMT / r"""
    return pmt / r


def pv_growing_perpetuity(pmt: float, r: float, g: float) -> float:
    """Gordon Growth Model: PV = PMT / (r - g). Used for stock valuation."""
    if r <= g:
        raise ValueError("Discount rate must exceed growth rate")
    return pmt / (r - g)


# ── Demo ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("MODULE 1: Financial Mathematics")
    print("=" * 55)

    print("\n--- Future / Present Value ---")
    fv = future_value(1000, 0.08, 5)
    print(f"$1,000 invested at 8% for 5 years → ${fv:,.2f}")
    pv = present_value(1469.33, 0.08, 5)
    print(f"PV of $1,469.33 in 5 years at 8% → ${pv:,.2f}")

    print("\n--- Compounding ---")
    annual   = fv_compounded(1000, 0.12, 1,   1)
    monthly  = fv_compounded(1000, 0.12, 12,  1)
    daily    = fv_compounded(1000, 0.12, 365, 1)
    cont     = fv_continuous(1000, 0.12, 1)
    print(f"12% annual  → ${annual:.2f}")
    print(f"12% monthly → ${monthly:.2f}")
    print(f"12% daily   → ${daily:.2f}")
    print(f"12% cont.   → ${cont:.2f}")

    ear = effective_annual_rate(0.12, 12)
    print(f"EAR for 12% compounded monthly: {ear:.4%}")

    print("\n--- NPV ---")
    # invest $1,000 today, receive $400/yr for 3 years at 10% discount rate
    cfs = [-1000, 400, 400, 400]
    print(f"Cash flows: {cfs}")
    print(f"NPV at 10%: ${npv(0.10, cfs):,.2f}  (positive → accept project)")

    print("\n--- IRR ---")
    rate = irr(cfs)
    print(f"IRR of project: {rate:.4%}  (above 10% hurdle → good)")

    print("\n--- Annuities & Perpetuities ---")
    loan_pv = pv_annuity(500, 0.06 / 12, 60)
    print(f"PV of $500/month for 5 years at 6% annual: ${loan_pv:,.2f}")
    perp = pv_perpetuity(100, 0.05)
    print(f"PV of $100/year forever at 5%: ${perp:,.2f}")
    stock = pv_growing_perpetuity(2.00, 0.10, 0.04)
    print(f"Stock paying $2 dividend growing 4% (r=10%): ${stock:.2f}")
