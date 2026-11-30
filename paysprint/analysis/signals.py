"""Small, frozen research hypotheses shared by live screening and validation."""
import math
import numpy as np
import pandas as pd

SIGNAL_VERSION = "relative_trend_volatility_v1"
VARIANTS = ("relative_momentum", "trend", "low_volatility")


def signal_features(prices, benchmark):
    aligned = pd.concat([prices.rename("stock"), benchmark.rename("market")], axis=1).dropna().tail(126)
    if len(aligned) < 126 or not np.isfinite(aligned.to_numpy()).all() or (aligned <= 0).any().any():
        return {"available": False, "reason": "126 aligned completed bars required", "version": SIGNAL_VERSION}
    p, b = aligned.stock, aligned.market
    momentum = float((p.iloc[-1] / p.iloc[-64] - b.iloc[-1] / b.iloc[-64]) * 100)
    trend = float((p.tail(21).mean() / p.tail(126).mean() - 1) * 100)
    vol = float(p.pct_change().dropna().tail(63).std() * math.sqrt(252) * 100)
    return dict(available=True, version=SIGNAL_VERSION, as_of=str(aligned.index[-1].date()),
                relative_momentum=momentum, trend=trend, low_volatility=-vol,
                annual_volatility_pct=vol,
                reasons=[f"63-session return relative to benchmark: {momentum:+.2f} percentage points",
                         f"21-session average versus 126-session average: {trend:+.2f}%",
                         f"63-session annualized volatility: {vol:.2f}%"])


def watchlist_from(candidates, limit=5):
    """Rank descriptive signals, never simulation EV. Watchlists allocate no money."""
    rows = [t for t in candidates if "error" not in t and t.get("signal", {}).get("available")]
    rows.sort(key=lambda t: (-t["signal"]["relative_momentum"], t.get("ticker", "")))
    return [{**t, "allocation_usd": 0., "allocation_pct": 0., "shares": 0.,
             "is_valid_trade": False, "status": "WATCHLIST_ONLY",
             "ranking_basis": "relative_momentum", "rank": i + 1,
             "validation_status": "UNVALIDATED", "forecast_net_return_pct": None,
             "qualification_reason": "No promoted out-of-sample signal evidence; scenario EV is not a forecast."}
            for i, t in enumerate(rows[:limit])]
