import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class TelegramError(RuntimeError):
    pass


class Telegram:
    def __init__(self, base, token):
        self.base = f"{base.rstrip('/')}/bot{token}"

    def call(self, method, **params):
        request = Request(
            f"{self.base}/{method}",
            data=json.dumps(params).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=40) as response:
                payload = json.load(response)
        except (OSError, URLError, ValueError) as error:
            raise TelegramError(f"Ошибка Telegram Bot API ({method})") from error
        if (
            not isinstance(payload, dict)
            or not payload.get("ok")
            or "result" not in payload
        ):
            raise TelegramError(f"Ошибка Telegram Bot API ({method})")
        return payload["result"]


class Router:
    def __init__(self, search, username, *, reset=None, follow_up=None):
        self.search = search
        self.reset = reset
        self.follow_up = follow_up
        self.username = username.casefold()

    def handle(self, update):
        message = update.get("message", {})
        text = message.get("text", "")
        words = text.split(maxsplit=1)
        if not words or "chat" not in message or "from" not in message:
            return
        chat = message["chat"]["id"]
        key = (chat, message["from"]["id"])
        command, at, username = words[0].casefold().partition("@")
        if not command.startswith("/"):
            if self.follow_up is not None:
                reply = self.follow_up(key, text.strip())
                if reply is not None:
                    return chat, reply
            return
        if command != "/search" or (at and username != self.username):
            return
        query = words[1].strip() if len(words) > 1 else ""
        if not query:
            if self.reset is not None:
                self.reset(key)
            return (
                chat,
                "Опишите ваши пожелания. Например: /search детектив до 100 минут",
            )
        return chat, self.search(key, query)


def poll(api, router):
    offset = 0
    while True:
        updates = api.call(
            "getUpdates", offset=offset, timeout=25, allowed_updates=["message"]
        )
        for update in updates:
            reply = router.handle(update)
            if reply is not None:
                chat, text = reply
                api.call("sendMessage", chat_id=chat, text=text)
            offset = update["update_id"] + 1
