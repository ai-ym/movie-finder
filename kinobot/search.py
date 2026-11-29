import kino

PICK_ERROR = (
    "Не удалось выполнить подбор, возможно в нашем каталоге нет фильмов под ваш запрос"
)
NO_MATCH = "В каталоге нет совпадений. Измените запрос и попробуйте снова."


class Search:
    def __init__(self, client, films):
        self.client = client
        self.films = films
        self.by_id = {film["id"]: film for film in films}

    def __call__(self, key, query):
        try:
            result = kino.pick(self.client, kino.MODEL, self.films, query)
        except Exception:  # noqa: BLE001 - isolate failures at the model boundary
            return PICK_ERROR
        if not isinstance(result, kino.Recommendation) or not isinstance(
            result.picks, list
        ):
            return PICK_ERROR
        if result.status == "no_match" and not result.picks:
            return NO_MATCH
        if result.status != "ok" or not 1 <= len(result.picks) <= 3:
            return PICK_ERROR

        seen = set()
        for pick in result.picks:
            if (
                not isinstance(pick, kino.FilmPick)
                or not isinstance(pick.film_id, str)
                or pick.film_id not in self.by_id
                or pick.film_id in seen
                or not all(
                    isinstance(text, str) and text.strip()
                    for text in (pick.plot, pick.why)
                )
            ):
                return PICK_ERROR
            seen.add(pick.film_id)
        return "\n\n".join(self.format_film(pick) for pick in result.picks)

    def format_film(self, pick):
        film = self.by_id[pick.film_id]
        return (
            f"{film['title']} ({film['year']})\n"
            f"Сюжет: {pick.plot}\nПочему подходит: {pick.why}"
        )
