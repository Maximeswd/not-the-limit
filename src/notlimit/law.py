"""The crowding law of the random-vector reference, and the effective width of a model.

We compare every model with a simple reference, in which every attribute gets its own random vector and a document
is the sum of its attribute vectors. For this reference we can compute Recall@K exactly, so we use it as a ruler: the
effective width of a model is the dimension at which the reference retrieves attributes equally well.
"""

from __future__ import annotations

import itertools
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom, chi2, norm

if TYPE_CHECKING:
    from collections.abc import Mapping

HALF = 0.5


def required_dimension(attributes: int, documents: int, cutoff: int = 10, target: float = 0.9) -> float:
    """Dimension the reference needs for a target Recall@cutoff: d = s (z_{1-K/M} + z_{target})^2 (Equation 1)."""
    distractors = documents - 2
    return float(attributes * (norm.ppf(1 - cutoff / distractors) + norm.ppf(target)) ** 2)


def reference_recall(
    attributes: float, dimension: float, documents: int, cutoff: int = 10, draws: int = 20_000, seed: int = 1
) -> float:
    """Recall@cutoff of the reference among `documents` documents, two of which are relevant (exact form of the law).

    The relevant document scores rho + X, each distractor is Gaussian with variance rho * s / d, and the number of
    distractors above the relevant document is binomial. We average over rho and X with fixed draws.
    """
    rng = np.random.default_rng(seed)
    uniform = rng.random(draws)
    noise = rng.standard_normal(draws)
    rho = chi2.ppf(uniform, dimension) / dimension
    signal = rho + noise * np.sqrt(rho * (attributes - 1) / dimension)
    above = norm.sf(signal / np.sqrt(rho * attributes / dimension))
    return float(binom.cdf(cutoff - 1, documents - 2, above).mean())


def half_recall_attributes(curve: Mapping[int, float]) -> float | None:
    """Attribute count at which a measured recall curve falls to one half (log-linear between its two neighbours)."""
    loads = sorted(curve)
    for low, high in itertools.pairwise(loads):
        above, below = curve[low], curve[high]
        if above >= HALF > below:
            return float(low * (high / low) ** ((above - HALF) / (above - below)))
    return None


def effective_width(curve: Mapping[int, float], documents: int = 50_000, cutoff: int = 10) -> float:
    """Dimension of the reference that matches a measured Recall@cutoff curve over the attribute count.

    The match is made where the curve crosses one half, or at its largest attribute count if it stays above one half.
    """
    crossing = half_recall_attributes(curve)
    largest = max(curve)
    attributes, target = (crossing, HALF) if crossing is not None else (float(largest), curve[largest])
    return float(brentq(lambda d: reference_recall(attributes, d, documents, cutoff) - target, 2, 40 * attributes + 50))
