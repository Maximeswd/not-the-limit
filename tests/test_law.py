"""The random-vector reference. Expected values come from the paper's text, not from running the code.

Spec:
- Equation 1 on LIMIT (Recall@10 of 0.90 among 50,000 documents) needs about 23.2 dimensions per attribute.
- Doubling the attribute count doubles the required dimension; doubling the corpus adds about 8%.
- The exact form reaches 0.80 Recall@10 at 45 attributes with about 872 dimensions.
- Recall rises with the dimension and falls with the attribute count and with the corpus size.
- The effective width of a curve produced by the reference itself is the dimension that produced it.
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from notlimit import law


def test_equation_one_on_limit() -> None:
    assert abs(law.required_dimension(1, 50_000) - 23.2) < 0.1


def test_attributes_multiply_and_documents_add_little() -> None:
    assert abs(law.required_dimension(90, 50_000) / law.required_dimension(45, 50_000) - 2) < 1e-9
    growth = law.required_dimension(45, 50_000) / law.required_dimension(45, 25_000)
    assert 1.07 < growth < 1.09


def test_exact_form_needs_about_872_dimensions_for_limit() -> None:
    assert abs(law.reference_recall(45, 872, 50_000) - 0.80) < 0.01


@settings(max_examples=25, deadline=None)
@given(st.integers(2, 45), st.integers(64, 2048))
def test_recall_is_monotone(attributes: int, dimension: int) -> None:
    here = law.reference_recall(attributes, dimension, 50_000)
    assert 0 <= here <= 1
    assert law.reference_recall(attributes, 2 * dimension, 50_000) >= here - 1e-9
    assert law.reference_recall(attributes + 5, dimension, 50_000) <= here + 1e-9
    assert law.reference_recall(attributes, dimension, 1000) >= here - 1e-9


def test_effective_width_recovers_the_reference() -> None:
    curve = {load: law.reference_recall(load, 400, 50_000) for load in (1, 2, 4, 8, 16, 32, 45)}
    assert abs(law.effective_width(curve) - 400) < 20


def test_half_recall_is_none_for_a_curve_that_stays_high() -> None:
    assert law.half_recall_attributes({1: 1.0, 45: 0.9}) is None
