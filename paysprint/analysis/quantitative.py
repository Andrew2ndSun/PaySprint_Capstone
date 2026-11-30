"""
Quantitative risk and return analytics.
All metrics are built on numpy/pandas — no additional statistical library needed.
"""

import logging
import math

import numpy as np
import pandas as pd

from ..config import RISK_FREE_RATE, N_MONTE_CARLO, ATR_PERIOD, ATR_GAP_CAP_FACTOR

log = logging.getLogger(__name__)


def _r(prices: pd.Series) -> pd.Series:
    return prices.pct_change().dropna()


# ── Risk-adjusted return metrics ──────────────────────────────────────────────

def sharpe_ratio(prices: pd.Series, rfr: float = RISK_FREE_RATE) -> float:
    r = _r(prices)
    e = r - rfr / 252
    return float(math.sqrt(252) * e.mean() / e.std()) if e.std() else 0.0


def sortino_ratio(prices: pd.Series, rfr: float = RISK_FREE_RATE) -> float:
    r  = _r(prices)
    e  = r - rfr / 252
    ds = r[r < 0].std()
    return float(math.sqrt(252) * e.mean() / ds) if ds else 0.0


def calmar_ratio(prices: pd.Series) -> float:
    ann = _r(prices).mean() * 252
    mdd = abs(max_drawdown(prices))
    return float(ann / mdd) if mdd else 0.0


# ── Risk metrics ──────────────────────────────────────────────────────────────

def max_drawdown(prices: pd.Series) -> float:
    return float(((prices - prices.cummax()) / prices.cummax()).min())


def value_at_risk(prices: pd.Series, confidence: float = 0.95) -> float:
    return float(np.percentile(_r(prices), (1 - confidence) * 100))


def conditional_var(prices: pd.Series, confidence: float = 0.95) -> float:
    r   = _r(prices)
    var = value_at_risk(prices, confidence)
    t   = r[r <= var]
    return float(t.mean()) if not t.empty else var


def beta(ticker: pd.Series, bench: pd.Series) -> float:
    aligned = pd.concat([_r(ticker), _r(bench)], axis=1).dropna()
    if len(aligned) < 10:
        return 1.0
    cov = np.cov(aligned.iloc[:, 0], aligned.iloc[:, 1])
    return float(cov[0, 1] / cov[1, 1]) if cov[1, 1] else 1.0


def alpha(ticker: pd.Series, bench: pd.Series, rfr: float = RISK_FREE_RATE) -> float:
    ar  = _r(ticker).mean() * 252
    arb = _r(bench).mean()  * 252
    return float(ar - (rfr + beta(ticker, bench) * (arb - rfr)))


def z_score(prices: pd.Series, window: int = 20) -> float:
    if len(prices) < window:
        return 0.0
    w = prices.tail(window)
    return float((prices.iloc[-1] - w.mean()) / w.std()) if w.std() else 0.0


def volatility_regime(prices: pd.Series) -> str:
    vol = _r(prices).tail(30).std() * math.sqrt(252)
    return "HIGH" if vol > 0.40 else ("MEDIUM" if vol > 0.20 else "LOW")


# ── Monte Carlo (bootstrap resampling, not GBM) ───────────────────────────────
# GBM assumes Gaussian returns and zero drift — real equity returns are
# fat-tailed and auto-correlated.  Bootstrapping from the stock's own
# historical daily returns preserves the marginal distribution and skew.
# Independent daily sampling does NOT preserve volatility clustering.

SIMULATION_SEED = 1729


def _bootstrap_paths(prices, horizon_days, n, entry_price=None, seed=SIMULATION_SEED):
    """Reproducible zero-arithmetic-drift scenarios; never a calibrated forecast."""
    values = np.asarray(prices, dtype=float)
    if (len(values) < 30 or not np.isfinite(values).all() or (values <= 0).any()
            or horizon_days < 1 or n < 2):
        raise ValueError("simulation requires 30 finite positive prices, horizon >= 1 and n >= 2")
    start = float(values[-1] if entry_price is None else entry_price)
    if not math.isfinite(start) or start <= 0:
        raise ValueError("entry price must be finite and positive")
    # Normalize gross returns rather than subtracting drift: factors stay positive.
    factors = values[1:] / values[:-1]
    factors = factors / factors.mean()
    sampled = np.random.default_rng(seed).choice(factors, size=(n, horizon_days))
    return start * np.cumprod(sampled, axis=1)


def simulate_trade_outcomes(prices, target_price, stop_price, horizon_days,
                            n=N_MONTE_CARLO, *, entry_price=None, seed=SIMULATION_SEED):
    """Daily-close barrier approximation, with terminal returns on expiry.

    Target fills are capped at the limit; stop fills use the first crossing close
    (including overshoot). Intraday touches and actual execution are not modeled.
    Standard error describes simulation noise only, not forecast/model uncertainty.
    """
    entry = float(prices.iloc[-1] if entry_price is None else entry_price)
    if not (0 < stop_price < entry < target_price < math.inf):
        raise ValueError("require 0 < stop < entry < target, all finite")
    paths = _bootstrap_paths(prices, horizon_days, n, entry, seed)
    hit_t, hit_s = paths >= target_price, paths <= stop_price
    t_idx = np.where(hit_t.any(axis=1), hit_t.argmax(axis=1), horizon_days)
    s_idx = np.where(hit_s.any(axis=1), hit_s.argmax(axis=1), horizon_days)
    wins, stops = t_idx < s_idx, s_idx < t_idx
    expires = ~(wins | stops)
    exits = paths[:, -1].copy()
    exits[wins] = target_price
    exits[stops] = paths[np.flatnonzero(stops), s_idx[stops]]
    returns = (exits / entry - 1) * 100
    return {
        "p_win": float(wins.mean()), "p_stop": float(stops.mean()),
        "p_expire": float(expires.mean()),
        "expected_return_pct": float(returns.mean()),
        "standard_error_pct": float(returns.std(ddof=1) / math.sqrt(n)),
        "expiry_mean_return_pct": float(returns[expires].mean()) if expires.any() else None,
        "stop_mean_return_pct": float(returns[stops].mean()) if stops.any() else None,
        "n_simulations": n, "seed": seed, "entry_price": entry,
        "method": "iid_bootstrap_zero_drift_daily_close_v1",
        "calibrated": False,
        "limitations": ["Scenario estimates, not observed win rates or validated predictive edge.",
                        "Daily closes miss intraday barrier touches; stop execution can differ.",
                        "Independent sampling does not preserve volatility clustering.",
                        "Simulation standard error excludes model and data uncertainty."],
    }

def monte_carlo_forecast(
    prices: pd.Series,
    horizon_days: int,
    n: int = N_MONTE_CARLO,
) -> dict:
    """Bootstrap Monte Carlo: resample historical daily returns N × horizon times."""
    if prices.empty or len(prices) < 30:
        last = float(prices.iloc[-1]) if not prices.empty else 0.0
        return {"current_price": round(last, 2), "horizon_days": horizon_days,
                "p5": None, "p25": None, "median": None, "p75": None, "p95": None,
                "prob_gain": 0.5, "n_simulations": 0}

    last     = float(prices.iloc[-1])
    hist_ret = _r(prices).values
    # Remove historical drift — zero-drift is the honest default for short horizons.
    # Keeping drift inflates hit probabilities because recent bull runs compound forward.
    hist_ret = hist_ret - hist_ret.mean()

    final = _bootstrap_paths(prices, horizon_days, n)[:, -1]

    return {
        "current_price": round(last, 2),
        "horizon_days":  horizon_days,
        "p5":            round(float(np.percentile(final, 5)),  2),
        "p25":           round(float(np.percentile(final, 25)), 2),
        "median":        round(float(np.median(final)),         2),
        "p75":           round(float(np.percentile(final, 75)), 2),
        "p95":           round(float(np.percentile(final, 95)), 2),
        "prob_gain":     round(float((final > last).mean()),    3),
        "n_simulations": n,
        "seed": SIMULATION_SEED,
        "method": "iid_bootstrap_zero_drift_daily_close_v1",
        "calibrated": False,
    }


def prob_outcome(
    prices:       pd.Series,
    target_price: float,
    stop_price:   float,
    horizon_days: int,
    n:            int = N_MONTE_CARLO,
) -> tuple[float, float, float]:
    """Compatibility tuple for the reproducible daily-close scenario model."""
    result = simulate_trade_outcomes(prices, target_price, stop_price, horizon_days, n)
    return result["p_win"], result["p_stop"], result["p_expire"]


def prob_hit_target(
    prices: pd.Series,
    target_price: float,
    horizon_days: int,
    stop_price: float | None = None,
    n: int = N_MONTE_CARLO,
) -> float:
    """
    Backward-compatible wrapper.  When stop_price is provided, returns the correct
    first-touch p_win from prob_outcome.  Without stop_price, falls back to the old
    P(path ever touches target) — kept only for callers that don't have a stop.
    """
    if stop_price is not None:
        p_win, _, _ = prob_outcome(prices, target_price, stop_price, horizon_days, n)
        return p_win
    # Legacy path (overstates p_win — prefer prob_outcome when stop is known)
    if prices.empty or len(prices) < 20:
        return 0.0
    last = float(prices.iloc[-1])
    if target_price <= last:
        return 1.0
    hist_ret = _r(prices).values
    if len(hist_ret) < 10:
        return 0.0
    hist_ret = hist_ret - hist_ret.mean()
    rng     = np.random.default_rng(SIMULATION_SEED)
    sampled = rng.choice(hist_ret, size=(n, max(horizon_days, 1)), replace=True)
    paths   = last * np.cumprod(1.0 + sampled, axis=1)
    return round(float(np.any(paths >= target_price, axis=1).mean()), 4)


# ── Full stats bundle ─────────────────────────────────────────────────────────

def compute_full_stats(
    ticker: str,
    prices: pd.Series,
    bench_prices: pd.Series | None = None,
    horizon_days: int = 63,
    rfr: float = RISK_FREE_RATE,
) -> dict:
    """Compute all quantitative statistics in a single call."""
    if prices.empty or len(prices) < 5:
        return {"ticker": ticker, "error": "insufficient price data"}

    result: dict = {
        "ticker":                ticker,
        "sharpe_ratio":          round(sharpe_ratio(prices, rfr), 3),
        "sortino_ratio":         round(sortino_ratio(prices, rfr), 3),
        "calmar_ratio":          round(calmar_ratio(prices), 3),
        "max_drawdown_pct":      round(max_drawdown(prices) * 100, 2),
        "var_95_daily_pct":      round(value_at_risk(prices) * 100, 3),
        "cvar_95_daily_pct":     round(conditional_var(prices) * 100, 3),
        "annual_volatility_pct": round(_r(prices).std() * math.sqrt(252) * 100, 2),
        "daily_volatility_pct":  round(_r(prices).std() * 100, 3),
        "z_score":               round(z_score(prices), 2),
        "volatility_regime":     volatility_regime(prices),
        "monte_carlo":           monte_carlo_forecast(prices, horizon_days),
    }

    if bench_prices is not None and not bench_prices.empty:
        result["beta"]  = round(beta(prices, bench_prices), 3)
        result["alpha"] = round(alpha(prices, bench_prices, rfr), 4)
    else:
        result["beta"]  = None
        result["alpha"] = None

    return result


_ATR_WARN_THRESHOLD = 15.0  # daily ATR% above this is suspicious (unlikely even in crashes)


def compute_atr(ohlcv: "pd.DataFrame", period: int = ATR_PERIOD) -> float:
    """
    Average True Range as a % of the current close price, with gap-inflation cap.
    Returns 2.0 (%) as a safe default when data is insufficient.

    H/L-based True Range is inflated on gap-open days: if a stock gaps down $50
    overnight the TR for that day is $50 + intraday_range, even though the stock
    only moved a small amount intraday.  This pushes the ATR well above what the
    market actually moves on a *typical* day and widens stops unnecessarily.

    We cap ATR at ATR_GAP_CAP_FACTOR × close-to-close daily vol.  C2C vol is
    unaffected by where the gap landed and is the honest measure of how much the
    stock moves from session to session.  Ratio > 1.7 means gaps are dominating.
    """
    if ohlcv is None or ohlcv.empty or len(ohlcv) < period + 1:
        return 2.0
    try:
        h  = ohlcv["High"]
        lo = ohlcv["Low"]
        c  = ohlcv["Close"]
        tr = pd.concat([
            h - lo,
            (h - c.shift(1)).abs(),
            (lo - c.shift(1)).abs(),
        ], axis=1).max(axis=1)
        atr    = float(tr.ewm(span=period, adjust=False).mean().iloc[-1])
        price  = float(c.iloc[-1])
        result = round(atr / price * 100, 4) if price > 0 else 2.0

        # ── Gap-inflation cap ──────────────────────────────────────────────────
        # Close-to-close daily vol (std of log returns) is unaffected by where the
        # stock gaps; ATR should not exceed 1.7× this benchmark.
        c2c_vol_pct = float(c.pct_change().dropna().tail(period * 2).std() * 100)
        if c2c_vol_pct > 0:
            cap = round(ATR_GAP_CAP_FACTOR * c2c_vol_pct, 4)
            if result > cap:
                log.info(
                    "ATR gap-cap: H/L %.2f%% → capped to %.2f%% "
                    "(C2C vol=%.2f%%, ratio=%.2fx — gap-dominated)",
                    result, cap, c2c_vol_pct, result / c2c_vol_pct,
                )
                result = cap

        if result > _ATR_WARN_THRESHOLD:
            log.warning(
                "ATR=%.1f%% exceeds %.0f%% threshold — possible bad price data "
                "(price=%.2f, raw_atr=%.2f). Check split adjustment.",
                result, _ATR_WARN_THRESHOLD, price, atr,
            )
        return result
    except Exception:
        return 2.0
