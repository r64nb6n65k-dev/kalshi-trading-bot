"""Weather bot settings, loaded through ``KALSHI_WEATHER__*`` env variables.

Kept in its own module (plain pydantic, no pydantic-settings import) so the
weather package can be used and tested without the full app config.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_DATA_DIR = "./data/weather"


class WeatherSettings(BaseModel):
    """Everything the weather engine, model and strategy need."""

    # --- Universe -----------------------------------------------------------
    stations: str = Field(
        default="NYC,CHI,AUS,MIA,DEN,LAX,PHX,SFO,SEA,LV,SAN,MIN,ATL,BOS,HOU,OKC,DAL,DC,TTN",
        description="Comma-separated codes (see stations.py).",
    )
    kinds: str = Field(default="high,low", description="'high', 'low' or 'high,low'.")
    hourly: bool = Field(default=True, description="Trade the hourly temperature markets.")
    rain: bool = Field(default=True, description="Trade the daily 'Where will it rain?' markets.")
    hourly_min_lead_minutes: float = Field(
        default=45.0,
        ge=0,
        description="Don't bet an hourly market this close to its reading time.",
    )
    rain_cutoff_hours: float = Field(
        default=6.0,
        description="Stop betting a day's rain market this many hours after local midnight.",
    )
    series_overrides: dict[str, str] = Field(
        default_factory=dict,
        description='Override series tickers, e.g. {"NYC:low": "KXLOWTNYC"}.',
    )
    max_lead_hours: float = Field(
        default=52.0,
        gt=0,
        description="Ignore events whose climate day ends more than this many hours out.",
    )

    # --- Data sources -------------------------------------------------------
    user_agent: str = Field(
        default="kalshi-weather-bot (set KALSHI_WEATHER__USER_AGENT to your email)",
        description="api.weather.gov requires a User-Agent that identifies you.",
    )
    data_dir: str = Field(
        default=DEFAULT_DATA_DIR,
        description="Where logs/ledger live. Default uses the Railway volume when mounted.",
    )
    openmeteo_api_key: str = Field(
        default="",
        description="Optional paid Open-Meteo key (free tier is non-commercial, ~10k calls/day).",
    )
    # Each inner list is one model *group*: the first ID that works is used, the
    # rest are alternates (Open-Meteo has renamed IDs over time).
    ensemble_models: list[list[str]] = Field(
        default_factory=lambda: [
            ["gfs_seamless", "gfs025", "ncep_gefs025"],
            ["ecmwf_ifs025", "ecmwf_ifs04", "ecmwf_ifs"],
            ["icon_seamless", "dwd_icon_seamless_eps", "icon_global"],
            ["gem_global", "cmc_gem_geps"],
        ]
    )
    deterministic_models: list[list[str]] = Field(
        default_factory=lambda: [["ncep_nbm_conus"], ["gfs_seamless"], ["ecmwf_ifs025"]]
    )
    use_nws_gridpoint: bool = True
    nws_weight: float = Field(default=2.0, ge=0)
    nbm_weight: float = Field(default=2.0, ge=0)
    ensemble_weight: float = Field(default=1.0, ge=0)
    deterministic_weight: float = Field(default=1.0, ge=0)

    # --- Refresh cadence (seconds) ------------------------------------------
    poll_interval: float = Field(default=60.0, gt=0)
    forecast_refresh: float = Field(default=3600.0, gt=0)
    obs_refresh: float = Field(default=300.0, gt=0)
    log_interval: float = Field(
        default=600.0, gt=0, description="Seconds between logged snapshots per event."
    )
    settle_check_interval: float = Field(default=900.0, gt=0)

    # --- Model --------------------------------------------------------------
    samples: int = Field(default=40_000, ge=1_000)
    tail_weight: float = Field(
        default=0.05,
        ge=0,
        le=0.5,
        description="Share of samples drawn with doubled spread (fat tails).",
    )
    obs_persistence: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="How much of today's observed-vs-forecast anomaly carries forward.",
    )

    # --- Which strategy ------------------------------------------------------
    strategy: str = Field(
        default="live",
        description=(
            "'live' = only bet outcomes live airport readings show are already decided "
            "(see live.py). 'simple' = bet the NWS forecast before the day starts. "
            "'model' = the older multi-model strategy."
        ),
    )

    # --- Beyond weather (same "already decided" idea) ----------------------------
    weather: bool = Field(default=False, description="Weather markets already decided by readings.")
    sports: bool = Field(default=False, description="Game-winner markets for games already over.")
    prices: bool = Field(
        default=False, description="Crypto/commodity/index markets decided by price near close."
    )
    fast_poll_interval: float = Field(
        default=15.0, gt=0, description="Seconds between sports/price checks."
    )
    price_window_seconds: float = Field(
        default=900.0, gt=0, description="Only judge price markets this close to their close."
    )
    # --- Sure bets: every market, every category (sure.py) --------------------
    sure: bool = Field(default=False, description="Scan every open market in every category.")
    sure_contracts: int = Field(default=10, gt=0, description="Contracts per bet (all sure bets).")
    sure_min_price: int = Field(default=93, ge=50, le=99)
    sure_max_price: int = Field(
        default=97, ge=50, le=99, description="Above 97c the fee eats almost all the win."
    )
    sure_window_minutes: float = Field(
        default=30.0, gt=0, description="Only markets whose answer is due within this long."
    )
    sure_stop_seconds: float = Field(default=20.0, ge=0)
    sure_max_spread: int = Field(default=3, ge=1, description="Skip thin markets.")
    sure_poll_seconds: float = Field(default=60.0, gt=0)
    sure_sweep_seconds: float = Field(
        default=300.0, gt=0, description="How often to read every open market on Kalshi."
    )
    sure_max_per_event: int = Field(
        default=3, ge=1, description="Most bets on one event (e.g. one Bitcoin hour), so one "
        "big move can't sink many bets at once.",
    )
    sure_skip_series: list[str] = Field(
        default_factory=lambda: ["15M"],
        description="Series endings to skip: 15-minute markets were tested on 6,365 "
        "markets and big favourites there lose money after fees.",
    )
    sure_live_categories: list[str] = Field(
        default_factory=list,
        description="Categories whose big-favourite bets use real money. Empty = paper only "
        "until a category proves itself on the dashboard.",
    )
    sure_min_confidence: float = Field(
        default=0.99, ge=0, le=1,
        description="'Already happened' rules (weather, sports) must be at least this sure. "
        "0.99 keeps only things that already happened (game over, temperature reached).",
    )
    sure_daily_loss_limit_cents: int = Field(
        default=3_000, gt=0, description="Stop new real-money bets after losing this today."
    )

    # --- AI chart analyst (analyst.py) -------------------------------------
    ai: bool = Field(default=True, description="Claude studies the charts (needs "
                     "ANTHROPIC_API_KEY in Railway).")
    ai_markets: list[str] = Field(default_factory=lambda: ["BTC"])
    ai_model: str = Field(default="claude-opus-5-5", description="Claude model to use.")
    ai_check_minutes_left: list[float] = Field(
        default_factory=lambda: [10.0, 7.0, 4.0],
        description="Study the charts when this many minutes are left in each market "
        "(first look after the first 5 minutes).",
    )
    ai_follow: bool = Field(
        default=True, description="Bet the side Claude thinks will win, every market "
        "(instead of only when it disagrees with Kalshi's price).",
    )
    ai_min_lean: float = Field(
        default=5.0, ge=0, le=50, description="Skip when Claude is this close to 50/50 "
        "(e.g. 5 = needs 55%+ one way).",
    )
    ai_drop_recheck_cents: int = Field(
        default=20, ge=0, description="While holding: if our side's price falls this much "
        "from its high, Claude rechecks right away (0 = off).",
    )
    ai_skip_chop: bool = Field(default=True, description="No new bets in choppy markets.")
    ai_chart: bool = Field(
        default=True, description="Paper test: Claude reads a PICTURE of the chart and decides "
        "buy/wait/hold/sell itself, next to the live bot (never sends orders).",
    )
    ai_chart_model: str = Field(default="claude-opus-5-5")
    ai_chart_hold_seconds: float = Field(
        default=60.0, gt=0, description="Chart test: look again this often while holding."
    )
    ai_chart_budget_cents: int = Field(
        default=2_500, ge=0, description="Claude-in-charge: most to spend on Claude per day."
    )
    hedge: bool = Field(
        default=False, description="Paper test: rule-based hedge scanner across every Kalshi "
        "market (bracket bundles, ladder pairs, insured crypto pairs). No Claude.",
    )
    hedge_scan_seconds: float = Field(default=120.0, ge=20, description="Hedge: sweep this often.")
    hedge_insured: bool = Field(
        default=True, description="Hedge rule 4: bets that win most of the time, from our own "
        "odds (crypto prices, hourly temps, daily highs/lows). Not guaranteed.",
    )
    hedge_live: bool = Field(
        default=False, description="Hedge: send REAL orders. Also needs --live and "
        "KALSHI_DRY_RUN=false. Off = paper.",
    )
    hedge_live_contracts: int = Field(
        default=0, ge=0, description="Hedge live: contracts per bet (each leg). 0 = same as "
        "SURE_CONTRACTS.",
    )
    hedge_live_daily_loss_cents: int = Field(
        default=0, ge=0, description="Hedge live: stop new bets after losing this much today "
        "(cents). 0 = no limit.",
    )
    hedge_live_max_open_cents: int = Field(
        default=0, ge=0, description="Hedge live: most money in open bets at once (cents). "
        "0 = no limit.",
    )
    hedge_crypto: bool = Field(default=False, description="Hedge: look at crypto markets at all.")
    hedge_locks: bool = Field(
        default=False, description="Hedge rules 1-2 (bracket bundles, ladder locks)."
    )
    hedge_wx_hourly: bool = Field(default=True, description="Rule 4: hourly temperatures.")
    hedge_wx_daily: bool = Field(default=False, description="Rule 4: daily highs and lows.")
    hedge_singles: bool = Field(
        default=False, description="Rule 4 singles (one market, one side). Off: pairs only.",
    )
    hedge_buy_deeper: bool = Field(
        default=True, description="Rule 4: keep buying at the next prices up while every extra "
        "contract still passes the same rules (like sliding the amount up in the app).",
    )
    hedge_dollars: float = Field(
        default=0.0, ge=0, description="Hedge: most dollars per bet (all legs, fees included). "
        "0 = size by SURE_CONTRACTS (or HEDGE_LIVE_CONTRACTS live) instead.",
    )
    hedge_single_on_our_side: bool = Field(
        default=True, description="Hourly singles: only when the reading right now already "
        "wins (never bet on it crossing the line).",
    )
    hedge_trend_minutes: float = Field(
        default=150.0, gt=0, description="Hourly: how far back to look at station readings for "
        "the trend (minutes).",
    )
    hedge_trend_max_per_hour: float = Field(
        default=10.0, gt=0, description="Hourly: biggest trend (F per hour) the odds may use."
    )
    hedge_wx_need_trend: bool = Field(
        default=True, description="Hourly: no bet when the recent readings can't show which "
        "way the temperature is heading.",
    )
    hedge_wx_max_change: float = Field(
        default=1.0, ge=0, description="Hourly: most forecast change (F) to the reading hour "
        "the odds may assume.",
    )
    hedge_pair_start_hour: int = Field(default=6, ge=0, le=24, description="Hourly pairs: from "
                                       "this hour (Central).")  # fmt: skip
    hedge_pair_end_hour: int = Field(default=20, ge=0, le=24, description="Hourly pairs: until "
                                     "this hour (Central).")  # fmt: skip
    hedge_morning_end_hour: int = Field(
        default=12, ge=0, le=24, description="Hourly pairs: 'morning' runs from "
        "hedge_pair_start_hour until this hour (Central). 0 = no morning rules.",
    )
    hedge_morning_rate_f: float = Field(
        default=1.0, ge=0, description="Morning warm-up: the hourly forecast assumes at least "
        "this many F an hour of warming (0 = off). Cooling trends are left as they are.",
    )
    hedge_morning_max_market_against: float = Field(
        default=0.30, ge=0, le=1, description="Morning: skip a pair when the market prices our "
        "losing zone above this (the market sees the warm-up). Rest of the day: "
        "hedge_max_market_against.",
    )
    hedge_morning_nws: bool = Field(
        default=True, description="Morning: when the NWS hourly forecast says it warms faster "
        "than the trend shows, use the NWS warm-up rate (that day, that city).",
    )
    hedge_exit: str = Field(
        default="watch", description="Smart exit for hourly pairs we hold. Every cycle: "
        "re-forecast with the latest reading, blend with the market, and compare holding vs selling now. "
        "'watch' = log what it would do (no orders), 'on' = actually sell, 'off' = nothing.",
    )
    hedge_exit_model_weight: float = Field(
        default=0.2, ge=0, le=1, description="Smart exit: weight on our forecast vs the market's "
        "prices (the market knows the latest station reports).",
    )
    hedge_exit_margin_cents: float = Field(
        default=2.0, ge=0, description="Smart exit: sell only if selling beats holding by this "
        "many cents a contract.",
    )
    hedge_take_profit: float = Field(
        default=0.0, ge=0, le=1, description="Sell every leg we can once selling now locks in "
        "this share of the bet's most possible profit (0 = off, hold to settlement).",
    )
    hedge_pair_skip_series: list[str] = Field(
        default_factory=lambda: ["KXTEMPLAXHS"], description="Hourly pairs: skip these (LA)."
    )
    hedge_crypto_odds: bool = Field(
        default=False, description="Rule 4 on crypto (old single-formula odds). Replaced by "
        "rule 5 for the swing coins.",
    )
    hedge_swing: bool = Field(
        default=False, description="Rule 5: Bitcoin swing pairs (real swing vs the market's)."
    )
    hedge_swing_coins: list[str] = Field(default_factory=lambda: ["BTC"])
    hedge_swing_gap: float = Field(
        default=0.25, ge=0, description="Rule 5: bet only when the real swing is this much "
        "bigger (outside pair) or smaller (inside pair) than the market's.",
    )
    hedge_swing_min_minutes: float = Field(
        default=20.0, ge=0, description="Rule 5: never enter with fewer minutes left than this."
    )
    hedge_pair_gap_f: float = Field(
        default=0.0, ge=0, description="Hourly pairs: also skip unless our forecast is at least "
        "this many F outside the pair's losing zone (0 = off). Inside the zone is always skipped.",
    )
    hedge_sell_at: int = Field(
        default=99, ge=0, le=99, description="Hedge: once a leg we hold can be sold at this "
        "price or more, sell it instead of waiting for settlement. 0 = off (always hold).",
    )
    hedge_swing_exit_minutes: float = Field(
        default=10.0, ge=0, description="Rule 5: with this many minutes left, sell if in the "
        "losing zone.",
    )
    hedge_swing_take: float = Field(
        default=0.9, gt=0, le=1, description="Rule 5: sell when the legs are worth this share "
        "of the best payout.",
    )
    hedge_wx_change_weight: float = Field(
        default=0.5, ge=0, le=1, description="Rule 4 hourly temps: how much of the forecast's "
        "change to the reading hour to trust.",
    )
    hedge_max_market_against: float = Field(
        default=0.75, gt=0, le=1, description="Rule 4: skip a bet when the market's own prices "
        "say we lose more often than this.",
    )
    hedge_max_days: float = Field(
        default=1.0, gt=0, description="Hedge: only markets that close within this many days."
    )
    hedge_max_hole: float = Field(
        default=0.15, ge=0, le=1, description="Rule 4: most chance of landing in the hole."
    )
    hedge_max_loss_x: float = Field(
        default=3.0, gt=0, description="Rule 4: worst loss at most this many times the win."
    )
    hedge_min_ev_cents: float = Field(
        default=2.0, description="Rule 4: least expected profit a contract after fees."
    )
    hedge_vol_mult: float = Field(
        default=1.05, gt=0, description="Rule 4: widen recent moves by this much (safety)."
    )
    hedge_max_checks: int = Field(
        default=40, ge=1, description="Hedge: most live order-book re-checks per sweep."
    )
    wx_ai: bool = Field(
        default=False, description="Paper test: Claude trades every Kalshi weather market "
        "(highs, lows, hourly, rain, snow, everything) with NWS data and web search.",
    )
    wx_ai_model: str = Field(default="claude-opus-5-5")
    wx_ai_budget_cents: int = Field(
        default=1_500, ge=0, description="Weather Claude: most to spend on Claude per day."
    )
    wx_ai_searches: int = Field(
        default=3, ge=0, le=10, description="Weather Claude: most web searches per look."
    )
    wx_ai_per_cycle: int = Field(
        default=3, ge=1, description="Weather Claude: most events looked at per minute."
    )
    wx_ai_min_recheck: float = Field(
        default=15.0, ge=1, description="Weather Claude: soonest it may look at an event again "
        "(minutes)."
    )
    wx_ai_max_recheck: float = Field(
        default=720.0, ge=1, description="Weather Claude: latest it may wait (minutes)."
    )
    ai_skip_claude_choppy: bool = Field(
        default=True, description="Skip when Claude labels the market choppy (as overnight "
        "Dec 20-21). Turned off on Dec 21 morning, both trades were choppy markets bought on "
        "weak reads and sold on noise, so it's back on.",
    )
    ai_sell_check_delay: float = Field(
        default=1.0, ge=0, description="Kalshi's position list can lag a fill by a moment: "
        "wait this long (up to 3 times) before deciding a sell didn't go through.",
    )
    ai_sell_tries: int = Field(
        default=4, ge=1, le=10, description="Live sells: confirm with Kalshi after each try "
        "and sell again until the position is really gone.",
    )
    ai_min_efficiency: float = Field(
        default=0.0, ge=0, le=1, description="Off by default: on 250 recorded markets the "
        "side ahead won MORE often when the last 30 minutes went nowhere (80%) than in "
        "trends (65%). Still logged so it can be tuned.",
    )
    ai_quiet_volume_x: float = Field(
        default=0.5, ge=0, description="Coin toss if volume is under this x normal..."
    )
    ai_quiet_gap_dollars: float = Field(
        default=40.0, ge=0, description="...and price is within this many dollars of target."
    )
    ai_monitor_seconds: float = Field(
        default=120.0, gt=0, description="While holding a bet, Claude restudies the charts "
        "this often and the bot sells if its read flips.",
    )
    ai_exit_on_flip: bool = Field(default=True, description="Sell when Claude's read flips.")
    ai_watch_seconds: float = Field(
        default=2.0, gt=0, description="How often the take-profit watcher reads Kalshi's "
        "live order book for open AI bets (separate from Claude's studies).",
    )
    ai_take_profit: int = Field(
        default=95, ge=0, le=99, description="Sell once our side can be sold for this many "
        "cents or more (0 = off, hold to the end).",
    )
    ai_stale_cents: int = Field(
        default=10, ge=0, description="If Claude's pick got this much cheaper while it was "
        "thinking (market moved against its read), don't buy; take a fresh look (0 = off).",
    )
    ai_max_relooks: int = Field(default=2, ge=0, description="Fresh looks per market.")
    ai_buy_slip: int = Field(
        default=3, ge=0, le=10, description="Live buys: pay up to this many cents above the "
        "ask seen in the live order book, so the order fills.",
    )
    ai_max_price: int = Field(
        default=90, ge=1, le=99, description="Don't pay more than this for Claude's pick."
    )
    ai_edge_cents: int = Field(
        default=10, ge=1, description="Edge mode (ai_follow off): bet only on this much "
        "disagreement with Kalshi.",
    )
    ai_daily_budget_cents: int = Field(
        default=1_000, ge=0, description="Most to spend on Claude calls per day (rough)."
    )

    # --- the 15-minute plan (fifteen.py) ---------------------------------
    fifteen: bool = Field(default=False, description="The 15-minute plan (off: lost money live).")
    fifteen_poll_seconds: float = Field(default=3.0, gt=0)
    lagwatch: bool = Field(
        default=False,
        description="Log only: several times a second, when Bitcoin's fair value for the "
        "current 15-min market moves, read Kalshi's live order book and log fair vs the real "
        "asks (lagwatch.csv). Never trades.",
    )
    lag_markets: list[str] = Field(default=["BTC"])
    lag_trigger_cents: float = Field(default=3.0, gt=0, description="Fair-value move that "
                                     "triggers a book read.")  # fmt: skip
    lag_baseline_seconds: float = Field(default=30.0, gt=0)
    lag_min_gap_seconds: float = Field(default=0.5, gt=0, description="Max ~2 book reads/s.")
    lag_edge_cents: float = Field(default=4.0, description="Ask this far under fair: recheck "
                                  "3 s and 10 s later.")  # fmt: skip
    lag_tick_seconds: float = Field(default=0.25, gt=0)
    fresh_quotes: bool = Field(
        default=True,
        description="Read the market's live order book right before each 15-minute order "
        "instead of trusting the 3-second-old market list (Dec 18: live dip buys missed).",
    )
    order_buy_slip: int = Field(
        default=2, ge=0, description="Buy limit up to this many cents above the fresh ask."
    )
    order_bail_slip: int = Field(
        default=5,
        ge=0,
        description="Bails and end-of-market exits sell down to this many cents below the "
        "fresh bid, so an exit isn't missed in a fast drop. Take-profits use the bid.",
    )
    fifteen_trend_minutes: float = Field(default=15.0, gt=0)
    fifteen_trend_strength: float = Field(default=0.6, gt=0, le=1)
    fifteen_dip: bool = Field(
        default=False, description="The 25c method (off since Dec 16: -$345.89 that morning)."
    )
    fifteen_dip_seconds: float = Field(default=120.0, ge=0)
    fifteen_dip_price: int = Field(default=25, ge=1, le=99)
    fifteen_dip_stake_cents: int = Field(default=10_000, gt=0)
    fifteen_take_profit: int = Field(default=45, ge=1, le=99)
    fifteen_any_profit_minutes: float = Field(default=10.0, ge=0)
    fifteen_late_seconds: float = Field(default=300.0, ge=0)
    fifteen_late_min_price: int = Field(default=95, ge=1, le=99)
    fifteen_late_price: int = Field(default=95, ge=1, le=99)
    fifteen_late_stake_cents: int = Field(default=100_000, gt=0)
    fifteen_stop_loss: int = Field(default=85, ge=1, le=99)
    fifteen_record_seconds: float = Field(default=900.0, ge=0)  # whole 15 minutes
    fifteen_late: bool = Field(default=False, description="The 95c method (replaced by momentum).")
    # --- the owner's two setups (setups.py) ---------------------------------
    setup_max_trades: int = Field(
        default=1,
        ge=1,
        description="Trades per market, max, all setups together (owner, Dec 19: once. BTC 8:30 PM "
        "made $10 on the underdog, then bought back in 23 s later and lost $28).",
    )
    setup_markets: list[str] = Field(
        default=["BTC", "ETH"],
        description="Series (without KX/15M) the setups trade. Bitcoin and Ethereum only: they "
        "fill our orders. Thin coins filled 11-40% and lost on bails. Empty = every market.",
    )
    # --- reading the chart (chart.py) --------------------------------------
    chart: bool = Field(default=True, description="Use the chart mood to filter setups.")
    chart_backfill: bool = Field(default=True, description="Load today's candles from Coinbase at start.")
    chart_trend_moves: float = Field(default=1.0, ge=0, description="30-min trend for up/down.")
    chart_spike_moves: float = Field(default=4.0, gt=0)
    chart_wick_moves: float = Field(default=1.0, gt=0)
    scalp_max_against_trend: float = Field(
        default=0.5, ge=0, description="No scalp against a 30-min trend this strong."
    )
    momo_max_against_trend: float = Field(
        default=1.0, ge=0, description="No momentum ride against a trend this strong."
    )
    scalp_markets: list[str] = Field(
        default=["BTC"],
        description="Coins the scalp trades. Ethereum scalps went 5 of 16 for -$538 on Dec 17: "
        "too few buyers when a bail is needed. Empty = every setup coin.",
    )
    pullback: bool = Field(default=True, description="Trend dip-buy setup.")
    pullback_markets: list[str] = Field(
        default=["BTC", "ETH"],
        description="Coins the trend dip trades (owner, Dec 18: both; the underdog is BTC "
        "only). Empty = every setup coin.",
    )
    pullback_min_price: int = Field(default=55, ge=1, le=99)
    pullback_max_price: int = Field(default=75, ge=1, le=99)
    pullback_take_profit: int = Field(default=10, ge=1)
    bail_confirm_seconds: float = Field(
        default=5.0,
        ge=0,
        description="Trend dip / underdog: only bail if the price is still at or below the "
        "bail level this many seconds later (Dec 19 2:47 PM: BTC dipped $50 for ~4 s, the bot "
        "bailed at 28c, then it hit the 69c take-profit 2.5 min later).",
    )
    bail_hard_cents: int = Field(
        default=45, ge=1, description="Always bail at once this far below the buy price."
    )
    pullback_bail: int = Field(
        default=30,
        ge=1,
        description="Dec 16-18 first dips (42): bail 20c +$444, 30c +$877 after fees; 28-35c "
        "all beat 20c, positive in every session.",
    )
    pullback_min_trend: float = Field(
        default=1.3,
        ge=0,
        description="Only dip-buy when the 30-min trend is this strong. 1.0-1.2: -$660, lost in "
        "all 3 sessions; 1.3+: +$1,537, won in all 3 (with the 30c bail, after fees).",
    )
    pullback_stake_cents: int = Field(default=50_000, gt=0)
    pullback_max_entry_seconds: float = Field(
        default=120.0,
        ge=0,
        description="Only dip-buy in the first 2 minutes of a market. Dec 16-18 trend 1.3+ dips: "
        "first 2 min 22 of 24 won +$321 (at $100, after fees), later 4 of 6 -$79.",
    )
    resting_take_profit: bool = Field(
        default=True,
        description="Live: as soon as a trend dip buy fills, rest a sell order at entry + take "
        "profit on Kalshi so it fills the moment a buyer shows up (Dec 18: BTC 3:45 PM missed "
        "5 take-profit sells at 70-72c, then bailed at 30c).",
    )
    # --- cheap side with the trend ("underdog") ----------------------------
    underdog: bool = Field(
        default=True,
        description="Buy the trend's side while it is the cheap side (coin just past the "
        "line against the 30-min trend), sell a bounce. The owner's manual setup, Dec 18.",
    )
    underdog_paper_only: bool = Field(
        default=True,
        description="When the bot runs live, only log what this setup would buy (dipwatch) "
        "instead of trading real money, until it has proven itself on paper.",
    )
    underdog_markets: list[str] = Field(
        default=["BTC"], description="Coins the underdog setup trades (owner, Dec 18: BTC only)."
    )
    underdog_min_trend: float = Field(default=1.5, ge=0, description="|30-min trend| needed.")
    underdog_min_price: int = Field(default=25, ge=1, le=99)
    underdog_max_price: int = Field(default=45, ge=1, le=99)
    underdog_take_profit: int = Field(default=10, ge=1)
    underdog_bail: int = Field(default=20, ge=1)
    underdog_min_left_seconds: float = Field(default=180.0, ge=0)
    underdog_stake_cents: int = Field(default=10_000, gt=0)
    pullback_max_per_market: int = Field(
        default=1,
        ge=0,
        description="Trend dip-buys per market. Dec 17: the first in a market went 26 of 34, "
        "+$1,824; re-buys in the same market 17 of 33, -$1,231.",
    )
    setup_no_entry_seconds: float = Field(default=60.0, ge=0)
    setup_exit_seconds: float = Field(default=15.0, ge=0, description="Close out before the end.")
    scalp: bool = Field(
        default=False,
        description="Off: after Kalshi fees (~$10 a trade) Bitcoin scalps made +$63 over 31 "
        "trades on Dec 16-17, and -$111 on Dec 17 alone.",
    )
    scalp_window_seconds: float = Field(default=180.0, gt=0)
    scalp_swing: int = Field(default=15, ge=1)
    scalp_min_swings: int = Field(default=3, ge=1)
    scalp_min_price: int = Field(default=15, ge=1, le=99, description="No lottery tickets.")
    scalp_max_price: int = Field(default=30, ge=1, le=99)  # Dec 16 replay: 30 beat 35-50
    scalp_take_profit: int = Field(default=8, ge=1)
    scalp_bail: int = Field(default=15, ge=1)
    scalp_no_entry_seconds: float = Field(
        default=180.0,
        ge=0,
        description="No new scalp in the last 3 minutes. Dec 17 BTC scalps bought with under "
        "3 min left: 6 of 13 won, -$108; with 3+ min left: 10 of 11 won, +$384.",
    )
    scalp_stake_cents: int = Field(default=10_000, gt=0)
    momo: bool = Field(
        default=False,
        description="Off: Dec 17 overnight it went 4 of 16 for -$1,019. Buying at 80-92c risks "
        "15-30c to make 5-10c.",
    )
    momo_min_moves: float = Field(default=1.5, ge=0, description="1-minute move, in normal moves.")
    momo_min_same_way: float = Field(default=0.6, ge=0, le=1)
    momo_min_volume_x: float = Field(default=1.3, ge=0)
    momo_min_separation: float = Field(default=0.75, ge=0)  # 1.5 left almost no 80-92c buys
    momo_min_price: int = Field(default=80, ge=1, le=99)
    momo_max_price: int = Field(default=92, ge=1, le=99)
    momo_take_profit: int = Field(default=98, ge=1, le=99)
    momo_bail: int = Field(default=25, ge=1)
    momo_slow_moves: float = Field(default=0.0, description="Exit when the recent gain <= this.")
    momo_slow_seconds: int = Field(default=60, description="Look-back for 'slowed' (30 or 60).")
    momo_stake_cents: int = Field(default=100_000, gt=0)
    # Comeback test: in the last 5 minutes, buy the side that is BEHIND when it
    # is 0.5-2 moves behind and costs 20c or less. Recorded separately (not in
    # the ledger) so it never changes the 25c / 95c trades.
    comeback: bool = Field(default=False)  # tested Dec 16: -37% on money staked
    comeback_min_moves: float = Field(default=0.5, ge=0)
    comeback_max_moves: float = Field(default=2.0, ge=0)
    comeback_max_price: int = Field(default=20, ge=1, le=99)
    comeback_stake_cents: int = Field(default=2_500, gt=0)
    # 95c method filters (from Dec 16 paper results):
    fifteen_late_skip: list[str] = Field(
        default=[
            "EURUSD", "GBPUSD", "AUDUSD", "USDCAD", "USDJPY", "USDMXN",
            "2YRRATE", "5YRRATE", "10YRRATE", "30YRRATE",
        ],
        description="Series (without KX/15M) the 95c method never buys: currencies and rates.",
    )  # fmt: skip
    fifteen_late_min_moves: float = Field(
        default=1.5, ge=0,
        description="95c buys need the price at least this many normal moves from the line "
        "(only where the bot can measure it). 0 = off.",
    )  # fmt: skip
    fifteen_late_with_trend: bool = Field(
        default=True, description="Skip 95c buys that go against the 1-hour trend."
    )
    fifteen_late_require_feed: bool = Field(
        default=True,
        description="Only buy at 95c where the bot has a live price (can measure separation). "
        "Skips Brent, platinum, palladium, Top crypto, S&P and anything else without a feed.",
    )
    fifteen_use_stop_loss: bool = Field(
        default=False, description="Off: 95c trades ride to the end (price path is recorded)."
    )
    fifteen_stop_seconds: float = Field(default=10.0, ge=0)
    price_stop_seconds: float = Field(
        default=10.0, ge=0, description="Stop betting a price market this close to its close."
    )
    price_z: float = Field(
        default=3.0, gt=0, description="Standard moves the price must sit from the line."
    )

    # --- Live strategy ----------------------------------------------------------
    live_stake_cents: int = Field(default=1_000, gt=0, description="Money per bet ($10).")
    live_max_price: int = Field(default=97, ge=1, le=99, description="Never pay more than this.")
    live_cushion_cents: int = Field(
        default=2, ge=0, description="Price must be this far below the chance of winning."
    )
    live_min_price: int = Field(
        default=85,
        ge=1,
        le=99,
        description=(
            "Only buy a side Kalshi also prices as the favourite (at least this many cents). "
            "If the bot is sure but the market says it's a long shot, the bot is missing something."
        ),
    )
    hourly_live_gap: float = Field(
        default=3.0,
        gt=0,
        description="Hourly, using Kalshi's own index: projected reading must be this many °F "
        "from the line.",
    )
    hourly_fallback_gap: float = Field(
        default=5.0,
        gt=0,
        description="Hourly, when the index can't be read and airports are used instead.",
    )
    hourly_live_minutes: float = Field(
        default=60.0, gt=0, description="Hourly: only bet within this many minutes of the reading."
    )

    # --- Simple strategy --------------------------------------------------------
    simple_margin: float = Field(
        default=0.05,
        ge=0,
        description="Buy only if the forecast odds beat Kalshi's price + fee by this (0.05 = 5c).",
    )
    simple_stake_cents: int = Field(default=500, gt=0, description="Money per bet ($5).")

    # --- Model strategy (strategy='model') -----------------------------------
    min_edge: float = Field(
        default=0.08,
        ge=0,
        description="Required edge after fees, in probability units (0.08 = 8c).",
    )
    confidence: float = Field(
        default=0.5,
        ge=0,
        le=1,
        description="Weight on the model vs the market mid before the day starts (1 = model only).",
    )
    intraday_confidence: float = Field(
        default=0.25,
        ge=0,
        le=1,
        description=(
            "Weight on the model once the climate day is under way. Traders watch the same "
            "observations, so the market mid gets more say."
        ),
    )
    # Never buy a contract priced below min_price: cheap long shots (either side)
    # are where the market is usually right and the model most often wrong.
    min_price: int = Field(default=12, ge=1, le=99)
    max_price: int = Field(default=88, ge=1, le=99)
    fee_rate: float = Field(default=0.07, ge=0)
    max_contracts_per_order: int = Field(default=50, gt=0)
    max_cost_per_market_cents: int = Field(default=1_500, gt=0)
    max_cost_per_event_cents: int = Field(default=2_500, gt=0)
    max_cost_per_day_cents: int = Field(
        default=60_000,
        gt=0,
        description="Cap across ALL cities for one date (weather systems are correlated).",
    )
    paper_bankroll_cents: int = Field(default=50_000, gt=0)
    reentry_cooldown_s: float = Field(
        default=3600.0, ge=0, description="No new entry on a market this soon after any trade."
    )
    exit_on_reversal: bool = True
    exit_margin: float = Field(default=0.08, ge=0)
    partition_arb: bool = True
    stop_trading_minutes_before_close: float = Field(default=5.0, ge=0)

    def station_codes(self) -> list[str]:
        return [s.strip().upper() for s in self.stations.split(",") if s.strip()]

    def kind_names(self) -> list[str]:
        return [k.strip().lower() for k in self.kinds.split(",") if k.strip()]

    def data_path(self) -> Path:
        """Resolved data directory.

        With the default setting and a Railway volume mounted
        (``RAILWAY_VOLUME_MOUNT_PATH``), data goes to ``<volume>/weather`` so it
        survives redeploys. Falls back to the local default if that isn't writable.
        """
        volume = os.getenv("RAILWAY_VOLUME_MOUNT_PATH")
        if self.data_dir == DEFAULT_DATA_DIR and volume:
            candidate = Path(volume) / "weather"
            try:
                candidate.mkdir(parents=True, exist_ok=True)
                probe = candidate / ".write_test"
                probe.write_text("ok", encoding="utf-8")
                probe.unlink()
                return candidate
            except OSError:
                pass
        path = Path(self.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
