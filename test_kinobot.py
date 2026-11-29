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
