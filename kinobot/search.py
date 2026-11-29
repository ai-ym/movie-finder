import kino

NO_MATCH = "В каталоге нет совпадений. Измените запрос и попробуйте снова."


class Search:
    def __init__(self, client, films):
        self.client = client
        self.films = films
        self.by_id = {film["id"]: film for film in films}

    def __call__(self, key, query):
        result = kino.pick(self.client, "gpt-6-luna", self.films, query)
        if result.status == "no_match":
            return NO_MATCH
        return "\n\n".join(self.format_film(pick) for pick in result.picks)

    def format_film(self, pick):
        film = self.by_id[pick.film_id]
        return (
            f"{film['title']} ({film['year']})\n"
            f"Сюжет: {pick.plot}\nПочему подходит: {pick.why}"
        )
