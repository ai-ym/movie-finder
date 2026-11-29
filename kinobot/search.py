from dataclasses import dataclass, field

import kino

PICK_ERROR = (
    "Не удалось выполнить подбор, возможно в нашем каталоге нет фильмов под ваш запрос"
)
EXHAUSTED = "Новые подходящие фильмы закончились. Начните новый поиск командой /search."
NO_MATCH = "В каталоге нет совпадений. Измените запрос и попробуйте снова."


@dataclass
class SearchSession:
    query: str
    pending: tuple[str, ...] = ()
    filters: kino.Filters | None = None
    consents: set[str] = field(default_factory=set)
    refinements: list[str] = field(default_factory=list)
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
        return self.run(key, session)

    def follow_up(self, key, text):
        session = self.sessions.get(key)
        if session is None:
            return
        if not session.pending:
            return self.run(key, session, refinement=text)
        answer = text.casefold().strip(" .!?")
        if answer in {"нет", "отказываюсь", "не согласен", "не согласна"}:
            session.pending = ()
            return "Измените запрос и попробуйте снова."
        if answer not in {"да", "согласен", "согласна", "продолжить"}:
            return "Ответьте явно: «да» для продолжения или «нет» для отказа."
        session.consents.update(session.pending)
        session.pending = ()
        return self.run(key, session)

    def run(self, key, session, *, refinement=None):
        try:
            with kino.without_cli_reporting():
                if session.seen and len(session.seen) == len(self.by_id):
                    return EXHAUSTED
                if refinement is not None:
                    session.filters = kino.refine(
                        self.client,
                        self.films,
                        session.filters or kino.Filters(),
                        refinement,
                        model=kino.OLLAMA_MODEL,
                    )
                    session.consents.intersection_update(
                        session.filters.semantic_requirements
                    )
                    session.refinements.append(refinement)
                return self.recommend(session)
        except Exception:  # noqa: BLE001 - isolate failures at the model boundary
            self.reset(key)
            return PICK_ERROR

    def recommend(self, session):
        query = (
            session.filters.model_dump_json(exclude_defaults=True)
            if session.refinements and session.filters is not None
            else session.query
        )
        options = {}
        if session.filters is not None:
            options = {"filters": session.filters, "consents": session.consents}
        remaining = [film for film in self.films if film["id"] not in session.seen]
        result = kino.pick(self.client, kino.OLLAMA_MODEL, remaining, query, **options)
        if isinstance(result, kino.ConsentNeeded):
            session.filters = result.filters
            session.pending = result.conditions
            names = "; ".join(session.pending)
            return f"Каталог не позволяет подтвердить: {names}. Продолжить без гарантии? Ответьте «да» или «нет»."
        if not isinstance(result, kino.Recommendation) or not isinstance(
            result.picks, list
        ):
            raise TypeError("Некорректный тип выдачи подбора")
        session.filters = result._filters
        if result.status == "no_match" and not result.picks:
            return EXHAUSTED if session.seen else NO_MATCH
        if result.status != "ok" or not 1 <= len(result.picks) <= 3:
            raise ValueError("Некорректный статус или число фильмов")

        seen = set()
        for pick in result.picks:
            if (
                not isinstance(pick, kino.FilmPick)
                or not isinstance(pick.film_id, str)
                or pick.film_id not in self.by_id
                or pick.film_id in session.seen
                or pick.film_id in seen
                or not all(
                    isinstance(text, str) and text.strip()
                    for text in (pick.plot, pick.why)
                )
            ):
                raise ValueError("Некорректный фильм в выдаче")
            seen.add(pick.film_id)
        reply = "\n\n".join(self.format_film(pick) for pick in result.picks)
        if result._unverified:
            conditions = "; ".join(result._unverified)
            reply += f"\n\nБез гарантии по условиям: {conditions}."
        session.seen.update(seen)
        return reply

    def format_film(self, pick):
        film = self.by_id[pick.film_id]
        return (
            f"{film['title']} ({film['year']})\n"
            f"Сюжет: {pick.plot}\nПочему подходит: {pick.why}"
        )
