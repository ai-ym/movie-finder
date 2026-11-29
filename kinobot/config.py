from dataclasses import dataclass

from .catalog import CATALOG, CatalogError, load_catalog


class StartupError(ValueError):
    pass


@dataclass(frozen=True)
class Configuration:
    telegram_token: str
    openai_key: str
    telegram_base: str
    films: list[dict]


def load_configuration(env, path=CATALOG):
    required = {}
    for name in ("TELEGRAM_BOT_TOKEN", "OPENAI_API_KEY"):
        value = env.get(name, "").strip()
        if not value:
            raise StartupError(f"Не задана переменная {name}")
        required[name] = value
    try:
        films = load_catalog(path)
    except CatalogError as error:
        raise StartupError(str(error)) from error
    return Configuration(
        required["TELEGRAM_BOT_TOKEN"],
        required["OPENAI_API_KEY"],
        env.get("TELEGRAM_API_BASE", "").strip() or "https://api.telegram.org",
        films,
    )
