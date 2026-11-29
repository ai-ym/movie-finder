import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from .config import StartupError, load_configuration
from .search import Search
from .telegram import Router, Telegram, TelegramError, poll


def main():
    load_dotenv()
    try:
        config = load_configuration(os.environ)
        api = Telegram(config.telegram_base, config.telegram_token)
        username = api.call("getMe")["username"]
        search = Search(OpenAI(api_key=config.openai_key), config.films)
        router = Router(
            search, username, reset=search.reset, follow_up=search.follow_up
        )
        poll(api, router)
    except (StartupError, TelegramError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
