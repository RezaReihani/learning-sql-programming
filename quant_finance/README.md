# Quantitative Finance — Learning Curriculum

A self-contained Python curriculum covering the core pillars of quantitative finance.
**No external dependencies** — pure Python standard library only (runs anywhere).

## Modules

| File | Topic | Key Concepts |
|------|-------|-------------|
| `01_financial_math.py` | Financial Mathematics | PV/FV, compounding, NPV, IRR, annuities |
| `02_statistics_for_finance.py` | Statistics | Returns, volatility, skewness, kurtosis, beta |
| `03_portfolio_theory.py` | Modern Portfolio Theory | Efficient frontier, Sharpe ratio, diversification |
| `04_options_pricing.py` | Derivatives | Black-Scholes, Greeks, implied vol, binomial trees |
| `05_risk_metrics.py` | Risk Management | VaR, CVaR, drawdown, Sortino, Calmar |
| `06_fixed_income.py` | Bonds | Pricing, YTM, duration, convexity, yield curve |
| `07_algorithmic_strategies.py` | Algo Trading | SMA crossover, mean reversion, momentum, backtesting |

## How to Use

Run any module directly to see worked examples with printed output:

```bash
python quant_finance/01_financial_math.py
python quant_finance/02_statistics_for_finance.py
# ... etc.
```

## Recommended Learning Path

1. **Start with Module 1** — time value of money underpins everything else.
2. **Module 2** — understand how to measure and describe returns statistically.
3. **Module 3** — learn why diversification works and how to construct portfolios.
4. **Module 4** — options pricing is where stochastic calculus meets practice.
5. **Module 5** — risk measurement is as important as return generation.
6. **Module 6** — fixed income is the world's largest asset class.
7. **Module 7** — put it all together: build and test systematic strategies.

## Core Concepts Map

```
Time Value of Money (Module 1)
        ↓
Return & Risk Statistics (Module 2)
        ↓
Portfolio Construction (Module 3)  ←→  Risk Metrics (Module 5)
        ↓
Derivatives Pricing (Module 4)
        ↓
Fixed Income (Module 6)
        ↓
Systematic Strategies (Module 7)
```

## Key Formulas at a Glance

**Time Value**
- FV = PV · (1 + r)ⁿ
- Continuous: FV = PV · eʳᵗ

**Black-Scholes Call**
- C = S·N(d₁) − K·e^(−rT)·N(d₂)
- d₁ = [ln(S/K) + (r + σ²/2)T] / (σ√T)

**Portfolio Variance**
- σ²_p = wᵀ Σ w

**Duration Price Sensitivity**
- ΔP/P ≈ −MD · Δy + ½ · C · (Δy)²

**VaR (Parametric)**
- VaR = −(μ − z_α · σ) · Portfolio Value

**Sharpe Ratio**
- Sharpe = (E[R] − Rƒ) / σ

## Next Steps

Once comfortable with these modules, explore:
- **Stochastic Calculus**: Ito's lemma, Girsanov theorem (theoretical foundation)
- **Factor Models**: Fama-French 3/5 factor models
- **Machine Learning in Finance**: sklearn, neural nets for alpha research
- **Real Data**: `yfinance`, `pandas`, `numpy`, `scipy.optimize` for production-grade work
