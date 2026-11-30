"""Shared trade specification and conservative paper execution rules.

Signals use completed bars. Entries occur at the next available session's open;
live specifications are indicative until that price is known. All prices in a
historical experiment must use the same adjustment basis.
"""
import math
import numpy as np
import pandas as pd
from ..config import (ATR_STOP_MULTIPLE, RR_TARGET_MULTIPLE, MIN_RR_RATIO,
                      ESTIMATED_SPREAD_PCT, SLIPPAGE_MULT)

ENGINE_VERSION = "next_open_requested_target_v1"


def style_params(horizon_days):
    if horizon_days <= 5:
        return .8, 1.3, 1.2, "SCALP"
    if horizon_days <= 21:
        return ATR_STOP_MULTIPLE, RR_TARGET_MULTIPLE, MIN_RR_RATIO, "SWING"
    return 2., 3.5, 2., "POSITION"


def trade_spec(entry_price, target_return_pct, horizon_days, atr_pct):
    if not all(math.isfinite(v) and v > 0 for v in (entry_price, target_return_pct, atr_pct)):
        raise ValueError("price, target and ATR must be finite and positive")
    if not isinstance(horizon_days, int) or horizon_days < 1:
        raise ValueError("horizon must be a positive integer")
    stop_mult, advisory_mult, min_rr, style = style_params(horizon_days)
    distance = entry_price * stop_mult * atr_pct / 100
    stop, target = round(entry_price - distance, 2), round(entry_price * (1 + target_return_pct / 100), 2)
    if not 0 < stop < entry_price < target:
        raise ValueError("trade barriers cannot be represented at cent precision")
    risk, reward = (entry_price - stop) / entry_price * 100, (target - entry_price) / entry_price * 100
    return dict(engine_version=ENGINE_VERSION, entry_price=entry_price,
                target_price=target, stop_loss=stop, risk_pct=round(risk, 2),
                reward_pct=round(reward, 2), rr_ratio=round(reward / risk, 2),
                minimum_rr=min_rr, trading_style=style,
                transaction_cost_pct=round(2 * ESTIMATED_SPREAD_PCT + 2 * SLIPPAGE_MULT * atr_pct, 3),
                atr_target_price=round(entry_price + advisory_mult * distance, 2))


def validate_bars(bars):
    required = ["Open", "High", "Low", "Close"]
    if bars.empty or not set(required).issubset(bars.columns):
        raise ValueError("OHLC data required")
    values = bars[required].to_numpy(dtype=float)
    tolerance = bars[required].abs().max(axis=1) * 1e-10
    if (not np.isfinite(values).all() or (values <= 0).any()
            or not isinstance(bars.index, pd.DatetimeIndex) or bars.index.hasnans
            or bars.index.has_duplicates or not bars.index.is_monotonic_increasing
            or (bars.High + tolerance < bars[["Open", "Close", "Low"]].max(axis=1)).any()
            or (bars.Low - tolerance > bars[["Open", "Close", "High"]].min(axis=1)).any()):
        raise ValueError("invalid or unordered OHLC data")


def strategy_atr(bars):
    """Same completed-bar ATR window in live research and historical evaluation."""
    validate_bars(bars)
    if len(bars) < 30:
        raise ValueError("at least 30 completed OHLC bars required")
    from ..analysis.quantitative import compute_atr
    return compute_atr(bars.tail(60))


def realize_trade(future, spec, horizon_days, *, mode="ohlc"):
    """Exit at gap open first, otherwise stop-first for ambiguous OHLC bars.

    Unfinished horizons without a barrier exit remain PENDING, never TIMEOUT.
    Close-only mode is solely for calibration of the daily-close risk simulator.
    """
    if mode not in ("ohlc", "daily_close"):
        raise ValueError("unsupported execution mode")
    if future.empty:
        return dict(outcome="PENDING", exit_price=None, return_pct=None)
    validate_bars(future)
    stop, target, entry = spec["stop_loss"], spec["target_price"], spec["entry_price"]
    for day, (date, bar) in enumerate(future.head(horizon_days).iterrows(), 1):
        outcome, exit_price, ambiguous = None, None, False
        if mode == "daily_close":
            if bar.Close <= stop:
                outcome, exit_price = "LOSS", float(bar.Close)
            elif bar.Close >= target:
                outcome, exit_price = "WIN", target
        elif bar.Open <= stop:
            outcome, exit_price = "LOSS", float(bar.Open)
        elif bar.Open >= target:
            outcome, exit_price = "WIN", target
        elif bar.Low <= stop:
            outcome, exit_price = "LOSS", stop
            ambiguous = bool(bar.High >= target)
        elif bar.High >= target:
            outcome, exit_price = "WIN", target
        if outcome is None and day == horizon_days:
            outcome, exit_price = "TIMEOUT", float(bar.Close)
        if outcome:
            gross = (exit_price / entry - 1) * 100
            return dict(outcome=outcome, exit_price=exit_price, exit_date=str(date.date()),
                        gross_return_pct=gross, return_pct=gross - spec["transaction_cost_pct"],
                        bars_held=day, ambiguous_bar=ambiguous)
    return dict(outcome="PENDING", exit_price=None, return_pct=None)
