import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parents[1] / "data" / "films_big.json"


class CatalogError(ValueError):
    pass


def load_catalog(path=CATALOG):
    path = Path(path)
    try:
        films = json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise CatalogError(f"Не удалось прочитать каталог {path}") from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"Некорректный JSON в каталоге {path}") from error
    if not isinstance(films, list):
        raise CatalogError(f"Каталог {path} должен содержать список фильмов")

    fields = {
        "id": str,
        "title": str,
        "year": int,
        "minutes": int,
        "genres": list,
        "countries": list,
        "languages": list,
        "description": str,
        "source": str,
    }
    seen = set()
    for index, film in enumerate(films, 1):
        if not isinstance(film, dict):
            raise CatalogError(f"Запись {index} в каталоге {path} должна быть объектом")
        for name, kind in fields.items():
            value = film.get(name)
            if type(value) is not kind or (
                kind is list and any(not isinstance(item, str) for item in value)
            ):
                raise CatalogError(
                    f"Некорректное поле {name} в записи {index} ({path})"
                )
        if not film["id"].strip() or film["id"] in seen:
            raise CatalogError(f"Пустой или повторный ID в записи {index} ({path})")
        seen.add(film["id"])
    return films
