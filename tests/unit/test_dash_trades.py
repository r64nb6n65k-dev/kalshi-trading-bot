"""The dashboard counts each trade under the setup that made it."""

from __future__ import annotations

from kalshi_bot.weather.fifteen_dash import build_trades

TK = "KXBTC15M-26DEC171600-00"


def row(t: str, action: str, n: int, price: int, reason: str) -> dict:
    return {"type": "order", "t": t, "ticker": TK, "action": action, "side": "yes",
            "filled": n, "fill_price": price, "reason": reason}  # fmt: skip


def settle(t: str, pnl: int) -> dict:
    return {"type": "settle", "t": t, "ticker": TK, "result": "sold", "pnl": pnl}


def test_two_setups_in_one_market_are_two_trades() -> None:
    rows = [
        row("2026-12-17T20:45:01", "buy", 909, 55, "trend dip: YES pulled back to 55c"),
        row("2026-12-17T20:47:01", "sell", 909, 67, "trend dip: took +12c"),
        settle("2026-12-17T20:47:01", 10908),
        row("2026-12-17T20:47:05", "buy", 793, 63, "trend dip: YES pulled back to 63c"),
        row("2026-12-17T20:50:04", "sell", 793, 37, "trend dip: bail at 37c"),
        settle("2026-12-17T20:50:04", -20618),
        row("2026-12-17T20:55:03", "buy", 500, 20, "scalp: choppy, YES dipped to 20c"),
        row("2026-12-17T20:55:29", "sell", 500, 28, "scalp: took +8c"),
        settle("2026-12-17T20:55:29", 4000),
    ]
    trades = build_trades(rows, {TK}, 0.07)
    assert [t["method"] for t in trades] == ["Scalp", "Trend dip", "Trend dip"]
    scalp = trades[0]
    assert scalp["bought"] == 500 and scalp["gross"] == 4000 and scalp["status"] == "sold"
    assert scalp["pnl"] == 4000 - scalp["fees"]
    assert trades[1]["gross"] == -20618 and trades[2]["gross"] == 10908
    assert sum(t["gross"] for t in trades) == 10908 - 20618 + 4000


def test_open_trade_is_only_the_latest() -> None:
    rows = [
        row("2026-12-17T20:45:01", "buy", 909, 55, "trend dip: x"),
        row("2026-12-17T20:47:01", "sell", 909, 67, "trend dip: took +12c"),
        settle("2026-12-17T20:47:01", 10908),
        row("2026-12-17T20:55:03", "buy", 500, 20, "scalp: x"),
    ]
    trades = build_trades(rows, {TK}, 0.07)
    assert trades[0]["status"] == "open" and trades[0]["pnl"] is None
    assert trades[1]["status"] == "sold" and trades[1]["pnl"] is not None
