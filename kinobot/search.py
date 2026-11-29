from dataclasses import dataclass, field

import kino

PICK_ERROR = (
    "Не удалось выполнить подбор, возможно в нашем каталоге нет фильмов под ваш запрос"
)
NO_MATCH = "В каталоге нет совпадений. Измените запрос и попробуйте снова."


@dataclass
class SearchSession:
    query: str
    pending: tuple[str, ...] = ()
    seen: set[str] = field(default_factory=set)


class Search:
    def __init__(self, client, films):
        self.client = client
        self.films = films
        self.by_id = {film["id"]: film for film in films}

        self.sessions: dict[tuple[int, int], SearchSession] = {}

    def reset(self, key):
        self.sessions.pop(key, None)

    def __call__(self, key, query):
        session = self.sessions[key] = SearchSession(query)
        try:
            return self.recommend(session)
        except Exception:  # noqa: BLE001 - isolate failures at the model boundary
            self.reset(key)
            return PICK_ERROR

    def recommend(self, session):
        query = session.query
        result = kino.pick(self.client, kino.MODEL, self.films, query)
        if isinstance(result, kino.ConsentNeeded):
            session.pending = result.conditions
            names = "; ".join(session.pending)
            return f"Каталог не позволяет подтвердить: {names}. Продолжить без гарантии? Ответьте «да» или «нет»."
        if not isinstance(result, kino.Recommendation) or not isinstance(
            result.picks, list
        ):
            raise TypeError("Некорректный тип выдачи подбора")
        if result.status == "no_match" and not result.picks:
            return NO_MATCH
        if result.status != "ok" or not 1 <= len(result.picks) <= 3:
            raise ValueError("Некорректный статус или число фильмов")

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
                raise ValueError("Некорректный фильм в выдаче")
            seen.add(pick.film_id)
        reply = "\n\n".join(self.format_film(pick) for pick in result.picks)
        session.seen.update(seen)
        return reply

    def format_film(self, pick):
        film = self.by_id[pick.film_id]
        return (
            f"{film['title']} ({film['year']})\n"
            f"Сюжет: {pick.plot}\nПочему подходит: {pick.why}"
        )
