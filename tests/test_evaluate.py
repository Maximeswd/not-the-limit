"""Texts, the teacher, ranks, synonyms and the controls. Expected values are worked out by hand from the definitions.

Spec:
- A document reads "Name likes A, B and C."; parsing a list of 30 or more attributes gives the attributes back.
- A document's units are its words and its adjacent word pairs, in lower case.
- A word weighs the sum of its tokens; a pair weighs twice the lighter word; the weights sum to one.
- The share of a query in a document is the weight of its units that occur there, between 0 and 1.
- The teacher adds at most the gain, and adds about nothing when no unit matches.
- A relevant document's rank counts the documents above it, and half of those tied with it.
- A synonym shares a word with its attribute when a word is equal after dropping a final s of longer words.
- Our own synonym map covers 1,067 attributes of LIMIT.
- Positions are grouped into first, last and three thirds in between.
- LIMIT has 46 relevant documents, 49,954 other documents and 1,000 questions; 998 questions can be shortened and
  are split into 46 groups in which no two questions share a relevant document.
- A shortened relevant document has the wanted number of attributes and holds the asked one at the reported position.
- Every default evaluation set is a known set, and the held-out world is called `heldout`.
"""

from pathlib import Path

import pytest
import torch
from hypothesis import given
from hypothesis import strategies as st

from notlimit.cli import EVALUATION_SETS
from notlimit.controls import load_limit, position_group, shortened_answers
from notlimit.data import BEIR_SETS
from notlimit.evaluate import LIST_SETS, limit_synonyms, listed_attributes, ranks, recall_at, shares_word
from notlimit.teacher import QueryUnits, document_units, share, teacher_scores, unit_weights
from notlimit.worlds import parse_attributes, render

DATA = Path("data")
ATTRIBUTES = tuple(f"Item {index}" for index in range(45))


def test_render_and_parse_are_inverse() -> None:
    assert render("Tess White", ("Apples",)) == "Tess White likes Apples."
    assert render("Tess White", ("Apples", "Rain", "Chess")) == "Tess White likes Apples, Rain and Chess."
    assert parse_attributes(render("Tess White", ATTRIBUTES)) == ATTRIBUTES
    assert parse_attributes("Tess White likes Apples.") is None


def test_document_units() -> None:
    assert document_units("Scuba Diving, Rain") == {"scuba", "diving", "rain", "scuba diving", "diving rain"}


def test_unit_weights_by_hand() -> None:
    # "red wine": tokens "red" (weight 1) and " wine" (weight 3); the pair weighs 2 * min(1, 3) = 2; total 6
    units = unit_weights("red wine", [(0, 3), (3, 8)], [1.0, 3.0])
    assert units == {"red": 1 / 6, "wine": 3 / 6, "red wine": 2 / 6}
    assert unit_weights("red wine", [(0, 3), (3, 8)], [0.0, 0.0]) == {}


def test_share_and_teacher() -> None:
    query = QueryUnits(0.5, ("red", "wine", "red wine"), (1 / 6, 3 / 6, 2 / 6))
    assert share(query, document_units("Anna likes red wine.")) == 1.0
    assert abs(share(query, document_units("Anna likes white wine.")) - 0.5) < 1e-9
    cosine = torch.tensor([0.2, 0.2, 0.2])
    scores = teacher_scores(cosine, query, ["Anna likes red wine.", "Anna likes white wine.", "Anna likes chess."])
    assert (
        abs(float(scores[0]) - (0.2 + 0.5 * torch.sigmoid(torch.tensor(6.0)).item())) < 1e-6
    )  # share 1: (1 - 0.7) / 0.05 = 6
    assert scores[0] > scores[1] > scores[2]
    assert abs(float(scores[2]) - 0.2) < 1e-6  # share 0: sigmoid(-14) is about 0


@given(st.lists(st.sampled_from(["red", "wine", "chess", "rain"]), min_size=1, max_size=6))
def test_share_is_a_fraction(words: list[str]) -> None:
    text = " ".join(words)
    spans, start = [], 0
    for word in words:
        spans.append((start, start + len(word)))
        start += len(word) + 1
    units = unit_weights(text, spans, [1.0] * len(words))
    query = QueryUnits(1.0, tuple(units), tuple(units.values()))
    assert abs(sum(query.weights) - 1) < 1e-9
    assert abs(share(query, document_units(text)) - 1) < 1e-9
    assert 0 <= share(query, document_units("red rain")) <= 1


def test_ranks_count_ties_as_half() -> None:
    scores = torch.tensor([0.9, 0.5, 0.5, 0.1])
    assert ranks(scores, (0,)) == [1.0]
    assert ranks(scores, (1, 3)) == [2.5, 4.0]
    assert recall_at([1.0, 2.5, 4.0], 2) == 1 / 3


def test_position_groups() -> None:
    assert [position_group(place, 45) for place in (0, 1, 14, 15, 29, 30, 43, 44)] == [
        "first", "early", "early", "middle", "middle", "late", "late", "last",
    ]  # fmt: skip
    assert position_group(-1, 45) is None


def test_synonym_rules() -> None:
    assert shares_word("Scuba Diving", "Underwater Diving")
    assert shares_word("Apples", "Apple Fruit")
    assert not shares_word("Quokkas", "Short-tailed Wallabies")
    assert listed_attributes("Tess White likes Apples, Red Wine and Chess.") == ["Apples", "Red Wine", "Chess"]
    assert len(limit_synonyms()) == 1067


@pytest.mark.data
def test_groups_and_shortened_documents() -> None:
    if not (DATA / "limit" / "corpus.jsonl").exists():
        pytest.skip("LIMIT is not downloaded")
    limit = load_limit(DATA / "limit")
    assert (len(limit.answer_texts), len(limit.other_texts), len(limit.queries)) == (46, 49_954, 1000)
    grouped = [query for group in limit.panels for query in group]
    assert len(grouped) == len(set(grouped)) == 998
    assert len(limit.panels) == 46
    for group in limit.panels:
        answers = [document for query in group for document in limit.relevant[query]]
        assert len(answers) == len(set(answers))
    texts, places = shortened_answers(limit, 0, 8)
    for query in limit.panels[0]:
        for document in limit.relevant[query]:
            listed = texts[document].split(" likes ", 1)[1].rstrip(".").replace(" and ", ", ").split(", ")
            assert len(listed) == 8
            assert listed[places[document]] == limit.asked[query]
    assert parse_attributes(limit.answer_texts[0]) == limit.answer_attributes[0]


def test_default_sets_are_known() -> None:
    assert all(name in LIST_SETS or name in BEIR_SETS for name in EVALUATION_SETS)
    assert LIST_SETS["heldout"] == "worlds/heldout"
