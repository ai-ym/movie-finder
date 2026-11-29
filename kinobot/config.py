from dataclasses import dataclass

from .catalog import CATALOG, CatalogError, load_catalog


class StartupError(ValueError):
    pass


@dataclass(frozen=True)
class Configuration:
    telegram_token: str
    telegram_base: str
    films: list[dict]


def load_configuration(env, path=CATALOG):
    token = env.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise StartupError("Не задана переменная TELEGRAM_BOT_TOKEN")
    try:
        films = load_catalog(path)
    except CatalogError as error:
        raise StartupError(str(error)) from error
    return Configuration(
        token,
        env.get("TELEGRAM_API_BASE", "").strip() or "https://api.telegram.org",
        films,
    )
