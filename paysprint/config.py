"""
Central configuration for PaySprint.
All environment variables and shared constants are read here.
"""

import os
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR   = Path(__file__).parent.parent
DATA_DIR   = ROOT_DIR / "data"
TRACES_DIR = DATA_DIR / "traces"
DB_PATH    = DATA_DIR / "paysprint.db"

# ── API Keys ──────────────────────────────────────────────────────────────────
# Only OpenAI and Anthropic (Claude) are supported.
OPENAI_API_KEY    = os.getenv("OPENAI_API_KEY",    "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
# Optional news source; Alpha Vantage is skipped when this is empty.
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")

# ── Model routing ─────────────────────────────────────────────────────────────
# OpenAI is the default when its key is set; otherwise Claude.
# Either default can be overridden with MODEL_PRIMARY / MODEL_SECONDARY.
if OPENAI_API_KEY or not ANTHROPIC_API_KEY:
    MODEL_PRIMARY   = os.getenv("MODEL_PRIMARY",   "gpt-4o")
    MODEL_SECONDARY = os.getenv("MODEL_SECONDARY", "gpt-4o-mini")
else:
    MODEL_PRIMARY   = os.getenv("MODEL_PRIMARY",   "claude-opus-5")
    MODEL_SECONDARY = os.getenv("MODEL_SECONDARY", "claude-sonnet-5")

# ── Available models (for dropdown) ──────────────────────────────────────────
AVAILABLE_MODELS: list[dict] = [
    # OpenAI
    {"id": "gpt-4o",             "provider": "openai",    "label": "GPT-4o (powerful)"},
    {"id": "gpt-4o-mini",        "provider": "openai",    "label": "GPT-4o Mini (fast & cheap)"},
    {"id": "gpt-5.6-luna",       "provider": "openai",    "label": "GPT-5.6 Luna"},
    # Anthropic / Claude
    {"id": "claude-opus-5",      "provider": "anthropic", "label": "Claude Opus 5 (most capable)"},
    {"id": "claude-sonnet-5",    "provider": "anthropic", "label": "Claude Sonnet 5 (balanced)"},
    {"id": "claude-haiku-4-5",   "provider": "anthropic", "label": "Claude Haiku 4.5 (fastest & cheapest)"},
    {"id": "claude-opus-4-8",    "provider": "anthropic", "label": "Claude Opus 4.8 (previous generation)"},
    {"id": "claude-sonnet-4-6",  "provider": "anthropic", "label": "Claude Sonnet 4.6 (previous generation)"},
]

# ── Pricing (per 1M tokens) ───────────────────────────────────────────────────
MODEL_PRICES: dict[str, dict[str, float]] = {
    "gpt-4o":                       {"input": 2.50,  "output": 10.00},
    "gpt-4o-mini":                  {"input": 0.15,  "output":  0.60},
    # "gpt-5.6-luna": {"input": ?, "output": ?},  # TODO: add real per-1M-token prices;
    #   until then estimate_cost() reports cost_usd=None for this model instead of crashing.
    # Anthropic first-party API rates — https://www.anthropic.com/pricing
    "claude-opus-5":                {"input":  5.00, "output": 25.00},
    "claude-sonnet-5":              {"input":  2.00, "output": 10.00},
    "claude-haiku-4-5":             {"input":  1.00, "output":  5.00},
    "claude-opus-4-8":              {"input":  5.00, "output": 25.00},
    "claude-sonnet-4-6":            {"input":  3.00, "output": 15.00},
}

# ── News sources ──────────────────────────────────────────────────────────────
TRUSTED_SOURCES: set[str] = {
    "reuters", "bloomberg", "wsj", "cnbc", "financial times",
    "yahoo finance", "marketwatch", "barrons", "seeking alpha",
    "morningstar", "nasdaq", "forbes", "investopedia",
    "the wall street journal", "ft.com", "benzinga",
    "the motley fool", "fool.com", "thestreet", "zacks",
    "associated press", "apnews", "businesswire", "prnewswire",
}

# ── Risk constants ────────────────────────────────────────────────────────────
RISK_FREE_RATE    = 0.05   # annualised
MAX_SINGLE_WEIGHT = 0.40   # max single-position weight in any portfolio
MIN_RR_RATIO      = 1.5    # minimum reward-to-risk ratio for trade acceptance
N_MONTE_CARLO     = 2000   # bootstrap simulation paths (was GBM, now resampled returns)

# ── ATR-based stop/target ─────────────────────────────────────────────────────
ATR_STOP_MULTIPLE   = 1.5  # stop  = entry − 1.5×ATR
RR_TARGET_MULTIPLE  = 2.5  # target = entry + 2.5×risk  → 2.5:1 R/R floor
ATR_PERIOD          = 14   # lookback for average true range

# Gap-inflation cap: H/L-based ATR is boosted when a stock gaps overnight — that day's
# True Range = |gap| + intraday_range, making ATR >> actual intraday volatility.
# We cap ATR at ATR_GAP_CAP_FACTOR × close-to-close daily vol (which is unaffected by
# where the stock opens).  Empirically, ATR ≈ 1.5× C2C vol in normal markets; when the
# ratio exceeds 1.7 we know gaps are dominating and the stop is wider than the market
# actually moves on a typical day.
ATR_GAP_CAP_FACTOR  = 1.7  # cap H/L ATR at 1.7× close-to-close daily vol

# ── Transaction cost model (round-trip per trade) ────────────────────────────
# Spread: bid-ask half-spread × 2 sides; liquid large-caps ≈ 0.02% each way (~2bp)
# Slippage: market impact ≈ SLIPPAGE_MULT × daily ATR% per side (2% of ATR is realistic
#           for liquid names; at 2% daily ATR that's 0.04% per side = 4bp)
ESTIMATED_SPREAD_PCT = 0.02   # one-way half-spread (%)
SLIPPAGE_MULT        = 0.02   # slippage per side = 2% of ATR%

# ── Position sizing — equal-risk (not score-derived) ─────────────────────────
# Each trade risks RISK_PER_TRADE_PCT of total budget at its stop-loss.
# Portfolio "heat" (total risk budget) is capped at MAX_PORTFOLIO_HEAT.
RISK_PER_TRADE_PCT  = 1.0   # risk 1% of capital per trade (e.g. $5 on $500)
MAX_PORTFOLIO_HEAT  = 5.0   # total portfolio risk ≤ 5% of capital at any one time

# ── Position sizing ───────────────────────────────────────────────────────────
FRACTIONAL_SHARES   = True  # allow fractional shares in allocation math

# ── Portfolio diversification ─────────────────────────────────────────────────
MAX_SECTOR_WEIGHT   = 0.50  # max combined weight in any single sector
MAX_AVG_CORRELATION = 0.70  # reject portfolio if avg pairwise return correlation exceeds this

# ── Data quality ──────────────────────────────────────────────────────────────
MAX_DAILY_MOVE_PCT  = 20.0  # flag any quote with a 1-day move larger than this

# ── Technical analysis windows (trading days) ─────────────────────────────────
LOOKBACK_SHORT = 63    # ~3 months
LOOKBACK_LONG  = 252   # ~1 year
