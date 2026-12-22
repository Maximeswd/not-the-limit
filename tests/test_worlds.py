"""The generated worlds and their attributes. Sizes are those of LIMIT, file hashes those of the worlds we trained on.

Spec, the generator:
- A world has 50,000 documents of 45 distinct attributes and 1,000 questions with two relevant documents each.
- An asked attribute occurs in exactly its two relevant documents.
- The separate layout has 2,000 relevant documents, the LIMIT layout 46.
- No asked attribute of a world occurs in LIMIT's questions.
- With LIMIT's person names, world 1 is byte for byte the world the paper used (sha256 of its files).

Spec, the attributes:
- Two attributes are the same up to singular or plural, a leading "the", and irregular plurals (Mouse and Mice).
- An attribute overlaps LIMIT when it equals a LIMIT attribute or holds one as a word sequence.
- A candidate needs one to four words of letters in Title Case; small words such as "of" may be lower case.
- The provided vocabulary has 52,000 attributes with a known source, and every one passes the filter against LIMIT.
"""

import hashlib
from collections import Counter
from pathlib import Path

import pytest

from notlimit.data import asked_attribute, load_control_attributes, load_vocabulary, read_questions
from notlimit.worlds import (
    Layout,
    Verdict,
    check_vocabulary,
    generate,
    has_form,
    held_out_targets,
    is_title_case,
    limit_attributes,
    limit_names,
    overlaps,
    sources,
    variants,
    word_sequences,
    write,
)

DATA = Path("data")
NAMES = tuple(f"Person {index:05d}" for index in range(50_000))
WORLD_ONE = {  # sha256 of the files of training world 1 as used for the paper
    "corpus.jsonl": "f3d6818ef6340a2875b0574c73944f3ad0edb56971d286a9c7253debd66c445d",
    "doc_attrs.jsonl": "97a097029fadc3bc7714dd95dfa0842191541774269d1a3750dcd38d4c06874d",
    "incidence.json": "e5edb9e61578f41095b88e666ca8a08e5f80811424aba28f4b037b43830ba75e",
    "qrels.jsonl": "54bfba5ad412ee4cd30ad9cf87212ad8691bc22fb34794228647392da80074d8",
    "queries.jsonl": "35fe174e82115ba47dc36be6b73d1bc68eaeb8e665efa243e0d2143bc691363c",
}


@pytest.mark.parametrize(("layout", "answer_documents"), [(Layout.SEPARATE, 2000), (Layout.LIMIT, 46)])
def test_world_has_the_shape_of_limit(layout: Layout, answer_documents: int) -> None:
    world = generate(3, layout, NAMES)
    assert len(world.attributes) == 50_000
    assert all(len(set(listed)) == 45 for listed in world.attributes)
    assert len(world.targets) == len(set(world.targets)) == 1000
    assert len(world.answer_positions) == answer_documents
    holders = Counter(target for listed in world.attributes for target in set(listed) & set(world.targets))
    assert all(holders[target] == 2 for target in world.targets)
    for target, (first, second) in zip(world.targets, world.pairs, strict=True):
        assert target in world.attributes[world.answer_positions[first]]
        assert target in world.attributes[world.answer_positions[second]]


def test_vocabulary_is_disjoint_between_worlds() -> None:
    targets, background = load_vocabulary()
    assert len(targets) == len(background) == 52
    everything = [target.lower() for listed in targets.values() for target in listed]
    assert len(everything) == len(set(everything))


def test_excluded_attributes() -> None:
    assert len(load_control_attributes()) == 25_000
    assert len(held_out_targets()) == 3000


@pytest.mark.data
def test_world_one_is_the_world_of_the_paper(tmp_path: Path) -> None:
    if not (DATA / "limit" / "corpus.jsonl").exists():
        pytest.skip("LIMIT is not downloaded")
    write(generate(1, Layout.SEPARATE, limit_names(DATA / "limit")), tmp_path)
    for file, expected in WORLD_ONE.items():
        assert hashlib.sha256((tmp_path / file).read_bytes()).hexdigest() == expected, file


@pytest.mark.data
def test_no_training_target_is_asked_by_limit() -> None:
    if not (DATA / "limit" / "queries.jsonl").exists():
        pytest.skip("LIMIT is not downloaded")
    limit = {asked_attribute(query) for query in read_questions(DATA / "limit")}
    targets, _ = load_vocabulary()
    assert not limit & {target.lower() for listed in targets.values() for target in listed}


def test_variants() -> None:
    assert {"apple", "apples"} <= variants("Apples")
    assert {"the beatles", "beatles", "beatle"} <= variants("The Beatles")
    assert "mouse" in variants("Mice")
    assert "mice" in variants("Field Mouse") or "field mice" in variants("Field Mouse")
    assert "berry" in variants("Berries")


def test_overlap_with_limit_attributes() -> None:
    keys = variants("Wine") | variants("Scuba Diving")
    assert overlaps("Wines", keys)
    assert overlaps("Red Wine Glasses", keys)
    assert not overlaps("Winery Tours", keys)
    assert word_sequences("Red Wine Glasses") == {"red", "wine", "glasses", "red wine", "wine glasses"}


def test_form_and_case() -> None:
    assert has_form("Kabocha Squash")
    assert not has_form("Salt and Pepper")
    assert not has_form("One Two Three Four Five")
    assert not has_form("Route 66")
    assert is_title_case("Lord of the Rings")
    assert not is_title_case("kabocha Squash")


def test_shipped_vocabulary_has_sources() -> None:
    targets, _ = load_vocabulary()
    origin = sources()
    listed = [attribute for world in targets.values() for attribute in world]
    assert len(listed) == 52_000
    assert all(attribute in origin for attribute in listed)


@pytest.mark.data
def test_shipped_vocabulary_passes_the_filters() -> None:
    if not (DATA / "limit" / "corpus.jsonl").exists():
        pytest.skip("LIMIT is not downloaded")
    assert len(limit_attributes(DATA / "limit")) > 1852
    assert check_vocabulary(DATA / "limit") == {Verdict.KEPT.name.lower(): 52_000}
