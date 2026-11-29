import json

import pytest


def test_load_catalog(tmp_path):
    from kinobot.catalog import CatalogError, load_catalog

    path = tmp_path / "films.json"
    with pytest.raises(CatalogError, match="films.json"):
        load_catalog(path)
    path.write_text("[", encoding="utf-8")
    with pytest.raises(CatalogError, match="JSON"):
        load_catalog(path)
    film = {
        "id": "f",
        "title": "Title",
        "year": 2000,
        "minutes": 90,
        "genres": ["Drama"],
        "countries": ["FR"],
        "languages": ["fr"],
        "description": "Synopsis.",
        "source": "catalog",
    }
    for rows in ([], [film], [film, dict(film, id="g")]):
        path.write_text(json.dumps(rows), encoding="utf-8")
        assert load_catalog(path) == rows
    for rows in (
        [dict(film, year=True)],
        [dict(film, genres=[1])],
        [{}, film],
        [film, film],
        {"films": [film]},
    ):
        path.write_text(json.dumps(rows), encoding="utf-8")
        with pytest.raises(CatalogError):
            load_catalog(path)


def test_startup_configuration(tmp_path):
    from kinobot.config import StartupError, load_configuration

    path = tmp_path / "films.json"
    env = {"TELEGRAM_BOT_TOKEN": "telegram-test", "OPENAI_API_KEY": "openai-test"}
    for missing in env:
        with pytest.raises(StartupError, match=missing):
            load_configuration({k: v for k, v in env.items() if k != missing}, path)
    with pytest.raises(StartupError, match="films.json"):
        load_configuration(env, path)
    path.write_text("[", encoding="utf-8")
    with pytest.raises(StartupError, match="JSON"):
        load_configuration(env, path)
    path.write_text("[]", encoding="utf-8")
    config = load_configuration(env, path)
    assert config.telegram_base == "https://api.telegram.org"
    assert config.films == []
    custom = "http://localhost:9000"
    assert (
        load_configuration(dict(env, TELEGRAM_API_BASE=custom), path).telegram_base
        == custom
    )
