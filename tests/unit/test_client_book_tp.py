"""Kalshi's current order book format, and no reduce_only on resting orders."""

from __future__ import annotations

import asyncio
from typing import Any

from kalshi_bot.exchange.client import KalshiClient
from kalshi_bot.exchange.models import Action, OrderRequest, OrderType, Side, TimeInForce
from kalshi_bot.weather.fifteen import book_quotes


def _client(reply: dict[str, Any], sent: list[dict[str, Any]]) -> KalshiClient:
    c = KalshiClient.__new__(KalshiClient)

    async def fake(method: str, path: str, **kw: Any) -> dict[str, Any]:
        sent.append({"method": method, "path": path, **kw})
        return reply

    c._request = fake  # type: ignore[method-assign]
    return c


def test_orderbook_fp_is_read() -> None:
    reply = {"orderbook_fp": {"yes_dollars": [["0.4500", "100.00"], ["0.4600", "20.00"]],
                              "no_dollars": [["0.5100", "30.00"]]}}  # fmt: skip
    book = asyncio.run(_client(reply, []).get_orderbook("KXBTC15M-X"))
    assert book_quotes(book, Side.YES) == (49, 30, 46, 20)  # ask = 100 - 51
    assert book_quotes(book, Side.NO) == (54, 20, 51, 30)
    old = asyncio.run(_client({"orderbook": {"yes": [[45, 10]], "no": [[51, 5]]}}, []).get_orderbook("X"))
    assert book_quotes(old, Side.YES) == (49, 5, 45, 10)


def _order(tif: TimeInForce, action: Action = Action.SELL) -> OrderRequest:
    return OrderRequest(ticker="KXBTC15M-X", action=action, side=Side.YES, count=50,
                        type=OrderType.LIMIT, yes_price=70, time_in_force=tif)  # fmt: skip


def _payload(tif: TimeInForce, action: Action = Action.SELL) -> dict[str, Any]:
    sent: list[dict[str, Any]] = []
    reply = {"order": {"order_id": "o1", "ticker": "KXBTC15M-X", "status": "resting",
                       "action": action.value, "side": "yes", "type": "limit",
                       "yes_price": 70, "no_price": 30, "fill_count": 0,
                       "remaining_count": 50}}  # fmt: skip
    try:
        asyncio.run(_client(reply, sent).create_order(_order(tif, action)))
    except Exception:  # noqa: BLE001 - only the request matters here
        pass
    body = sent[0].get("json") or sent[0].get("body") or {}
    return body


def test_resting_sell_has_no_reduce_only() -> None:
    gtc = _payload(TimeInForce.GOOD_TILL_CANCELED)
    assert gtc["time_in_force"] == "good_till_canceled" and gtc["reduce_only"] is False
    ioc = _payload(TimeInForce.IMMEDIATE_OR_CANCEL)
    assert ioc["time_in_force"] == "immediate_or_cancel" and ioc["reduce_only"] is True
    buy = _payload(TimeInForce.IMMEDIATE_OR_CANCEL, Action.BUY)
    assert buy["reduce_only"] is False


def test_cancel_names_the_market_so_kalshi_finds_the_order() -> None:
    # Without market_ticker Kalshi only looks on shard 0 and answers 404 even
    # though the order is still resting (the Dec 19 orphan take-profit).
    sent: list[dict[str, Any]] = []
    c = _client({"order_id": "o9", "reduced_by": "81.00", "ts_ms": 1}, sent)
    asyncio.run(c.cancel_order("o9", None, "KXBTC15M-X"))
    assert sent[0]["method"] == "DELETE" and sent[0]["path"].endswith("/o9")
    assert sent[0]["params"] == {"market_ticker": "KXBTC15M-X"}
