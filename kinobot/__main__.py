import os
import sys
from collections import ChainMap

from dotenv import dotenv_values
from openai import OpenAI

from .config import StartupError, load_configuration
from .search import Search
from .telegram import Router, Telegram, TelegramError, poll


def main():
    try:
        file_env = {
            key: value
            for key, value in dotenv_values(".env").items()
            if value is not None
        }
        config = load_configuration(ChainMap(os.environ, file_env))
        api = Telegram(config.telegram_base, config.telegram_token)
        username = api.call("getMe")["username"]
        client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")
        search = Search(client, config.films)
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
