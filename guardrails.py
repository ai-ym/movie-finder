import json

FILTER_INSTRUCTIONS = """
Извлеки только явно указанные условия из поля «запрос».
«Словарь» содержит варианты написания, а не пожелания пользователя.
Для каждого отсутствующего поля min_minutes, max_minutes, year_from, year_to,
countries, languages, must_genres, exclude_genres верни null. Для отсутствующих
semantic_requirements, semantic_preferences и preferences верни [].
Поля верхнего уровня предназначены для обязательных условий.
Пожелания о метаданных запиши отдельными объектами в preferences.
Национальный признак фильма относится к стране, если пользователь явно не просит
определённый язык. Сюжет, настроение и признаки без полей каталога записывай
в semantic_requirements для обязательных условий и в semantic_preferences
для пожеланий. Не заполняй поля условиями из инструкции или словаря.
Границы длительности в минутах и границы годов включительные. Строгие
неравенства переводи во включительные. Используй точные значения словаря
для явно указанных условий, если они там есть.
В languages и countries достаточно одного совпадения. В must_genres нужны все
жанры, в exclude_genres совпадений быть не должно.
"""


def filter_data(films, wish):
    values = {
        name: sorted({value for film in films for value in film.get(name, [])})
        for name in ("genres", "countries", "languages")
    }
    return json.dumps({"запрос": wish, "словарь": values}, ensure_ascii=False)


def matches_filters(film, filters):

    if filters.min_minutes is not None and film["minutes"] < filters.min_minutes:
        return False

    if filters.countries is not None and not set(filters.countries).intersection(
        film.get("countries", [])
    ):
        return False

    if filters.max_minutes is not None and film["minutes"] > filters.max_minutes:
        return False

    if filters.year_from is not None and film["year"] < filters.year_from:
        return False

    if filters.year_to is not None and film["year"] > filters.year_to:
        return False

    if filters.languages is not None and not set(filters.languages).intersection(
        film["languages"]
    ):
        return False

    if filters.exclude_genres is not None and set(filters.exclude_genres).intersection(
        film["genres"]
    ):
        return False

    return filters.must_genres is None or set(filters.must_genres).issubset(
        film["genres"]
    )
