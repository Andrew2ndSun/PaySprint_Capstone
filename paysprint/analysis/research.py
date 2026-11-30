"""Chronological research protocol with purged labels and an untouched holdout.

Three hypotheses are fixed before the run. Development selects one; holdout is
reported once for that selection. Estimates use only fully matured earlier
periods. Dates (not individual stocks) are the unit of uncertainty.
"""
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from .signals import signal_features, SIGNAL_VERSION, VARIANTS
from .quantitative import compute_atr
from ..trading.engine import strategy_atr, trade_spec, realize_trade, validate_bars, ENGINE_VERSION
from ..config import RISK_PER_TRADE_PCT, MAX_PORTFOLIO_HEAT

PROTOCOL_VERSION = "chronological_60_20_20_v1"


def _summary(periods):
    if not periods:
        return {"periods": 0, "net_return_pct": None, "mean_period_return_pct": None,
                "lower_bound_pct": None, "period_end_max_drawdown_pct": None, "excess_return_pct": None}
    r = np.array([p["net_return_pct"] for p in periods])
    bm = np.array([p["matched_benchmark_return_pct"] for p in periods])
    curve = np.r_[1., np.cumprod(1 + r / 100)]
    # Conservative 3-SE diagnostic across non-overlapping date cohorts.
    # Not a distribution-free confidence guarantee, especially for short samples.
    lower = float(r.mean() - 3 * r.std(ddof=1) / math.sqrt(len(r))) if len(r) > 1 else None
    return dict(periods=len(r), net_return_pct=float((curve[-1] - 1) * 100),
                mean_period_return_pct=float(r.mean()), lower_bound_pct=lower,
                period_end_max_drawdown_pct=float(((curve / np.maximum.accumulate(curve)) - 1).min() * 100),
                matched_benchmark_return_pct=float((np.prod(1 + bm / 100) - 1) * 100),
                excess_return_pct=float((np.prod(1 + r / 100) - np.prod(1 + bm / 100)) * 100),
                cash_return_pct=0.)


def build_observations(data, benchmark, start_date, end_date, horizon_days, target_pct,
                       membership=None):
    """One non-overlapping cohort per horizon, with next-session-open entries.

    membership optionally maps decision-date strings to that date's eligible
    tickers. Missing dates then have no eligible names. Caller-supplied lists
    without membership are explicitly subject to survivorship bias.
    """
    validate_bars(benchmark)
    for bars in data.values():
        validate_bars(bars)
    calendar = benchmark.loc[start_date:end_date].index
    observations, skipped = [], []
    for pos in range(0, len(calendar) - horizon_days, horizon_days):
        decision, entry_date, end = calendar[pos], calendar[pos + 1], calendar[pos + horizon_days]
        allowed = set(membership.get(str(decision.date()), [])) if membership is not None else set(data)
        bench_hist = benchmark.loc[:decision, "Close"]
        for ticker in sorted(allowed):
            if ticker not in data:
                skipped.append(dict(ticker=ticker, date=str(decision.date()), reason="historical universe member has no supplied data"))
                continue
            bars = data[ticker]
            hist, future = bars.loc[:decision], bars.loc[entry_date:end]
            # Missing sessions/delistings cannot silently become flat exits.
            if len(hist) < 126 or hist.index[-1] != decision or not future.index.equals(calendar[pos+1:pos+horizon_days+1]):
                skipped.append(dict(ticker=ticker, date=str(decision.date()), reason="incomplete history or outcome sessions"))
                continue
            features = signal_features(hist.Close, bench_hist)
            if not features["available"]:
                continue
            try:
                atr = strategy_atr(hist)
                spec = trade_spec(float(future.Open.iloc[0]), target_pct, horizon_days, atr)
                realized = realize_trade(future, spec, horizon_days)
            except ValueError as exc:
                skipped.append(dict(ticker=ticker, date=str(decision.date()), reason=str(exc)))
                continue
            bench_path = benchmark.loc[entry_date:end]
            # Match invested notional AND exit date, with remaining time in cash.
            benchmark_exit = float(bench_path.loc[realized["exit_date"], "Close"])
            benchmark_return = (benchmark_exit / float(bench_path.Open.iloc[0]) - 1) * 100
            observations.append(dict(ticker=ticker, decision_date=str(decision.date()),
                entry_date=str(entry_date.date()), label_end=str(end.date()),
                features=features, atr_pct=atr, spec=spec, **realized,
                benchmark_return_pct=benchmark_return))
    return observations, skipped


def evaluate_observations(observations, n_picks=5):
    dates = sorted({r["decision_date"] for r in observations})
    if len(dates) < 10:
        return {"error": "at least 10 non-overlapping date cohorts required", "cohorts": len(dates)}
    train_end, development_end = int(len(dates) * .6), int(len(dates) * .8)
    development_dates, test_dates = dates[train_end:development_end], dates[development_end:]
    period_map = {}
    predictions = []
    for variant in VARIANTS:
        periods = []
        for date in development_dates + test_dates:
            # All names in a date stay in one split. Purge labels reaching decision time.
            training = [r for r in observations if r["label_end"] < date]
            # Frozen holdout: do not fit on outcomes from any holdout date.
            if date in test_dates:
                training = [r for r in training if r["decision_date"] < test_dates[0]
                            and r["label_end"] < test_dates[0]]
            pool = [r for r in observations if r["decision_date"] == date]
            chosen = sorted(pool, key=lambda r: (-r["features"][variant], r["ticker"]))[:n_picks]
            if not chosen:
                continue
            # Equal-risk allocation, capped per name and across the portfolio.
            weights = [min(.30, RISK_PER_TRADE_PCT / r["spec"]["risk_pct"],
                           MAX_PORTFOLIO_HEAT / len(chosen) / r["spec"]["risk_pct"])
                       for r in chosen]
            scale = max(sum(weights), 1.)
            weights = [w / scale for w in weights]
            period = dict(date=date, variant=variant, split="holdout" if date in test_dates else "development",
                net_return_pct=sum(w * r["return_pct"] for w, r in zip(weights, chosen)),
                matched_benchmark_return_pct=sum(w * r["benchmark_return_pct"] for w, r in zip(weights, chosen)),
                exposure=sum(weights), tickers=[r["ticker"] for r in chosen])
            periods.append(period)
            # Empirical conditional forecasts; sign buckets are fixed, never tuned.
            for r in chosen:
                sign = r["features"][variant] >= 0
                sample = [t for t in training if (t["features"][variant] >= 0) == sign]
                if not sample:
                    continue
                mean = float(np.mean([t["return_pct"] for t in sample]))
                p = float(np.mean([t["outcome"] == "WIN" for t in sample]))
                baseline = float(np.mean([t["outcome"] == "WIN" for t in training]))
                predictions.append(dict(ticker=r["ticker"], date=date, split=period["split"], variant=variant,
                    training_label_end=max(t["label_end"] for t in sample), training_observations=len(sample),
                    training_dates=len({t["decision_date"] for t in sample}),
                    expected_net_return_pct=mean, target_probability=p, baseline_probability=baseline,
                    actual_net_return_pct=r["return_pct"], actual_target_hit=int(r["outcome"] == "WIN")))
        period_map[variant] = periods
    development = {v: _summary([p for p in period_map[v] if p["split"] == "development"]) for v in VARIANTS}
    selected = max(VARIANTS, key=lambda v: development[v]["mean_period_return_pct"] if development[v]["mean_period_return_pct"] is not None else -math.inf)
    holdout = [p for p in period_map[selected] if p["split"] == "holdout"]
    summary = _summary(holdout)
    preds = [p for p in predictions if p["variant"] == selected and p["split"] == "holdout"]
    brier = float(np.mean([(p["target_probability"] - p["actual_target_hit"])**2 for p in preds])) if preds else None
    baseline = float(np.mean([(p["baseline_probability"] - p["actual_target_hit"])**2 for p in preds])) if preds else None
    buckets = []
    for i in range(5):
        sample = [p for p in preds if min(int(p["target_probability"] * 5), 4) == i]
        if sample:
            buckets.append(dict(bin=f"{i/5:.1f}-{(i+1)/5:.1f}", n=len(sample),
                predicted=float(np.mean([p["target_probability"] for p in sample])),
                realized=float(np.mean([p["actual_target_hit"] for p in sample]))))
    reasons = []
    if summary["periods"] < 12:
        reasons.append("fewer than 12 independent holdout date cohorts")
    if summary["lower_bound_pct"] is None or summary["lower_bound_pct"] <= 0:
        reasons.append("positive net return not established beyond date-level sampling uncertainty")
    if summary["excess_return_pct"] is None or summary["excess_return_pct"] <= 0:
        reasons.append("did not outperform the exposure/holding-period matched benchmark")
    if brier is None or baseline is None or brier >= baseline:
        reasons.append("conditional target probabilities did not improve on the training base-rate forecast")
    return dict(selected_variant=selected, variants_tested=list(VARIANTS), development=development,
        holdout=summary, periods=period_map[selected], predictions=preds,
        calibration=dict(brier_score=brier, baseline_brier_score=baseline, buckets=buckets),
        split_dates=dict(development_start=development_dates[0], holdout_start=test_dates[0], holdout_end=test_dates[-1]),
        statistical_checks_passed=not reasons, rejection_reasons=reasons)


def run_research(data, benchmark, start_date, end_date, horizon_days=21,
                 target_pct=10., n_picks=5, membership=None):
    if not 1 <= horizon_days <= 504 or not 1 <= n_picks <= 25 or not math.isfinite(target_pct) or target_pct <= 0:
        raise ValueError("invalid horizon, target or pick count")
    observations, skipped = build_observations(data, benchmark, start_date, end_date, horizon_days, target_pct, membership)
    result = evaluate_observations(observations, n_picks)
    if skipped:
        result["statistical_checks_passed"] = False
        result.setdefault("rejection_reasons", []).append("incomplete historical membership or outcome coverage; missing observations were not treated as zero returns")
    if len(data) <= n_picks:
        result["statistical_checks_passed"] = False
        result.setdefault("rejection_reasons", []).append("universe must exceed pick count to compare rankings")
    code_digest = hashlib.sha256()
    for source in (Path(__file__), Path(__file__).with_name("signals.py"),
                   Path(__file__).with_name("quantitative.py"),
                   Path(__file__).parent.parent / "trading" / "engine.py"):
        code_digest.update(source.read_bytes())
    config = dict(protocol=PROTOCOL_VERSION, engine=ENGINE_VERSION, signals=SIGNAL_VERSION,
                  code_sha256=code_digest.hexdigest(),
                  start_date=start_date, end_date=end_date, horizon_days=horizon_days,
                  target_pct=target_pct, n_picks=n_picks, tickers=sorted(data), membership=membership)
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for ticker, bars in sorted({**data, "__benchmark__": benchmark}.items()):
        digest.update(ticker.encode())
        digest.update(bars.to_csv().encode())
    result.update(config=config, experiment_id=digest.hexdigest()[:24], trade_log=observations,
                  skipped=skipped, production_eligible=False,
                  universe_status="provided_date_membership_unverified" if membership is not None else "current_universe_survivorship_bias",
                  limitations=["Research only: no automatic model promotion.",
                    "Historical membership and delisting completeness require independent verification.",
                    "3-SE bound is a date-level sampling diagnostic, not a guaranteed confidence interval.",
                    "Cash earns zero; benchmark matches notional and holding period but not volatility.",
                    "Drawdown is measured at cohort endpoints and can understate intraperiod drawdowns.",
                    "Adjusted daily OHLC cannot establish intraday event order; ambiguous bars stop first.",
                    "Repeated use of the holdout invalidates its untouched status; all runs are journaled."])
    return result
