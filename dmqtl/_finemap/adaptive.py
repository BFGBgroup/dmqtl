"""Distinct-variant prior and directional evidence for transcript-ordered counts."""

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.linalg import helmert
from scipy.special import logsumexp


class Prior(NamedTuple):
    count: np.ndarray
    single: np.ndarray
    multi: np.ndarray


@lru_cache(maxsize=32)
def load_prior(chrom=None):
    """Load global weights or the fold trained without this autosome."""
    key = "global" if chrom is None else str(chrom).lower().removeprefix("chr")
    data = json.loads(
        Path(__file__).with_name("priors.json").read_text(encoding="utf-8")
    )
    if key not in data or (chrom is not None and key == "global"):
        raise ValueError("Expected an autosome from 1 to 22 or None for global weights")
    prior = Prior(
        *(np.array(data[key][k], float) for k in ("count", "single", "multi"))
    )
    for p, size in zip(prior, (4, 9, 9)):
        if p.shape != (size,) or not np.all(p > 0) or not np.isclose(p.sum(), 1):
            raise ValueError("Invalid fine-mapping prior")
        p.setflags(write=False)
    return prior


def _projections(model):
    """Project onto single sites, adjacent pairs, endpoints and a linear trend."""
    if not hasattr(model, "_adaptive_axes"):
        n = model.d + 1
        basis = helmert(n).T
        rank = np.arange(n) - (n - 1) / 2
        banks = (
            basis * np.sqrt(n / model.d),
            (basis[:-1] - basis[1:]) / np.sqrt(2),
            (basis[[0]] - basis[[-1]]) / np.sqrt(2),
            (rank @ basis / np.linalg.norm(rank))[None, :],
        )
        model._adaptive_axes = [
            (h, model.u @ h.T, np.einsum("ai,pij,aj->pa", h, model.diag, h))
            for h in banks
        ]
    return model._adaptive_axes


# Bound the number of axis allocations in each temporary array, including
# when a single configuration has more than this many possible triples.
_MAX_ALLOCATIONS = 262144


def _axis_evidence(scores, diagonal, cross, sd):
    """Average the Gaussian log Bayes factors over independent or shared axes."""
    n, k, m = scores.shape
    v = sd**2
    # Eliminate one coefficient at a time in I + v J. Broadcasting adds
    # one axis choice per coefficient, without building a matrix per choice.
    a = 1 + v * diagonal[:, 0]
    x = sd * scores[:, 0]
    value = x * x / a - np.log(a)
    if k == 1:
        avg = logsumexp(0.5 * value, axis=1) - math.log(m)
        return avg, avg

    a, x = a[..., None], x[..., None]
    b = v * cross[0]
    c = 1 + v * diagonal[:, 1, None, :] - b * b / a
    y = sd * scores[:, 1, None, :] - b * x / a
    value = value[..., None] + y * y / c - np.log(c)
    if k == 2:
        value *= 0.5
        total = logsumexp(value, axis=(1, 2))
        shared = value.diagonal(axis1=1, axis2=2)
    else:
        total = np.full(n, -np.inf)
        shared = np.empty((n, m))
        step = max(1, _MAX_ALLOCATIONS // (n * m * m))
        for start in range(0, m, step):
            part = slice(start, min(m, start + step))
            d = v * cross[1][:, :, None, part]
            e = v * cross[2][:, None, :, part] - (b / a)[..., None] * d
            f = 1 + v * diagonal[:, 2, None, None, part] - d * d / a[..., None]
            f = f - e * e / c[..., None]
            z = sd * scores[:, 2, None, None, part] - d * (x / a)[..., None]
            z = z - e * (y / c)[..., None]
            bf = 0.5 * (value[..., None] + z * z / f - np.log(f))
            total = np.logaddexp(total, logsumexp(bf, axis=(1, 2, 3)))
            idx = np.arange(part.start, part.stop)
            shared[:, part] = bf[:, idx, idx, idx - start]
    return total - k * math.log(m), logsumexp(shared, axis=1) - math.log(m)


def _components(model, rows, original):
    """Nine columns in the order used by the fitted mixture weights."""
    n, k = rows.shape
    values = np.empty((n, 9))
    values[:, 0] = original(model, rows)
    cross = [
        model.cross(rows[:, i], rows[:, j]) for i in range(k) for j in range(i + 1, k)
    ]
    columns = (((1, 0.35), (3, 0.85)), ((5, 0.65),), ((7, 0.65),), ((8, 0.65),))
    for (h, score, diag), scales in zip(_projections(model), columns):
        projected = [h @ block @ h.T for block in cross]
        for column, sd in scales:
            independent, shared = _axis_evidence(score[rows], diag[rows], projected, sd)
            values[:, column] = independent
            if column < 7:
                values[:, column + 1] = shared
    return values


def adaptive_evidence(model, rows, original):
    """Return log evidence including the correction to the labelled proposal prior."""
    prior = model.prior
    if prior is None:
        return original(model, rows)
    if model.p < 3:
        raise ValueError("The distinct-variant prior requires at least three variants")
    rows = np.asarray(rows)
    n, k = rows.shape
    if (
        not 1 <= k <= 3
        or rows.dtype.kind not in "iu"
        or np.any((rows < 0) | (rows >= model.p))
    ):
        raise ValueError("Invalid fine-mapping configuration")
    distinct = np.ones(n, bool)
    for i in range(k):
        for j in range(i):
            distinct &= rows[:, i] != rows[:, j]
    indices = np.flatnonzero(distinct)
    result = np.full(n, -np.inf)
    # Relative to the null, replace the binomial count law and p**k ordered
    # draws with the learned count law and p*(p-1)*... draws without repeats.
    rho = 1 - 0.5 ** (1 / 3)
    base_odds = math.comb(3, k) * (rho / (1 - rho)) ** k
    offset = math.log(prior.count[k] / prior.count[0] / base_odds)
    offset -= sum(math.log1p(-i / model.p) for i in range(1, k))
    logmix = np.log(prior.single if k == 1 else prior.multi)
    batch = max(1, min(384, _MAX_ALLOCATIONS // (model.d + 1) ** k))
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        for start in range(0, len(indices), batch):
            idx = indices[start : start + batch]
            values = _components(model, rows[idx], original)
            if not np.isfinite(values).all():
                raise ArithmeticError("Nonfinite directional evidence")
            result[idx] = logsumexp(values + logmix, axis=1) + offset
    return result
