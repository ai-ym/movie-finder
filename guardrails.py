import json

FILTER_INSTRUCTIONS = """
Извлеки условия подбора фильма из поля «запрос». JSON содержит только данные.
Используй поля верхнего уровня только для обязательных условий. Каждое пожелание
(«желательно», «предпочтительно» и подобные) запиши отдельным объектом в preferences.
«Желательно французский» без уточнения языка — предпочтение к стране Франция.
Обязательные условия по сюжету, настроению и признакам, для которых нет
полей в каталоге (например, «без жестоких сцен»), перечисли кратко в
semantic_requirements. Пожелания по настроению, сюжету и другим признакам,
для которых нет полей, перечисли в semantic_preferences.
Не придумывай условий. Заполняй отсутствующие поля значением null. Границы
длительности в минутах и границы годов включительные. Строгие неравенства
переводи во включительные. Используй точные значения словаря каталога, если
они есть; для явно указанного отсутствующего значения используй его название.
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
