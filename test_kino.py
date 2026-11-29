from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from guardrails import matches_filters
from kino import Filters, pick


@pytest.fixture
def film():
    return {
        "minutes": 100,
        "year": 2000,
        "genres": ["детектив"],
        "languages": ["французский"],
    }


def test_matches_filters_accepts_inclusive_limits(film):
    filters = Filters(
        max_minutes=100,
        year_from=2000,
        year_to=2000,
        languages=["английский", "французский"],
        must_genres=["детектив"],
        exclude_genres=["ужасы"],
    )

    assert matches_filters(film, filters)


@pytest.mark.parametrize(
    "constraints",
    [
        {"max_minutes": 99},
        {"year_from": 2001},
        {"year_to": 1999},
        {"languages": ["английский"]},
        {"must_genres": ["комедия"]},
        {"exclude_genres": ["детектив"]},
    ],
)
def test_matches_filters_rejects_violated_constraint(film, constraints):
    assert not matches_filters(film, Filters(**constraints))


def test_pick_returns_no_match_when_all_films_fail_the_filter(
    film, monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    client = Mock()
    message = SimpleNamespace(refusal=None, parsed=Filters(max_minutes=99))
    client.chat.completions.parse.return_value = SimpleNamespace(
        id="stub-completion",
        usage=None,
        choices=[SimpleNamespace(message=message)],
    )

    result = pick(client, "gpt-6-luna", [film], "До 99 минут")

    assert result.status == "no_match"
    assert result.picks == []
    client.chat.completions.parse.assert_called_once()
