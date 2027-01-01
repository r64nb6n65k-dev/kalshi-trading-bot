"""Start the AI bot.

Paper:  python -m kalshi_bot.aibot
Live:   env KALSHI_DRY_RUN=false python -m kalshi_bot.aibot --live
Bitcoin 15-minute markets instead of weather: add AIBOT_MARKET=btc
Bitcoin, no rules, Claude trades freely: add AIBOT_MARKET=free (paper, or live as above)
"""

from __future__ import annotations

import asyncio
import logging
import sys

from kalshi_bot.aibot.bot import AIBot
from kalshi_bot.aibot.core import Log, Settings
from kalshi_bot.aibot.web import serve


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    from kalshi_bot.config import load_settings
    from kalshi_bot.exchange.client import KalshiClient

    settings = load_settings()
    want_live = "--live" in sys.argv
    if want_live and settings.dry_run:
        print(
            "Refusing live: add KALSHI_DRY_RUN=false to the start command as well as --live.",
            file=sys.stderr,
        )
        sys.exit(1)
    s = Settings.from_env()

    async def run() -> None:
        async with KalshiClient.from_settings(settings) as client:
            if s.market.lower() == "free":
                from kalshi_bot.aibot.free import FreeBot

                folder = s.path().with_name(s.path().name + "-live") if want_live else s.path()
                bot: AIBot = FreeBot(client, s, Log(folder), live=want_live)
            elif s.market.lower() == "btc":
                from kalshi_bot.aibot.btc import BtcBot

                bot = BtcBot(client, s, Log(s.path()), live=want_live)
            else:
                bot = AIBot(client, s, Log(s.path()), live=want_live)
            logging.getLogger("kalshi_bot.aibot").warning("AI bot starting: %s", bot.mode.upper())
            serve(bot)
            await bot.run()

    asyncio.run(run())


if __name__ == "__main__":
    main()
