"""Frozen synthetic fits and independent small-panel posterior calculations."""

from itertools import combinations, product
from math import comb

import numpy as np
import pytest
from scipy.linalg import block_diag, helmert

from dmqtl._finemap.adaptive import load_prior
from dmqtl._finemap.engine import fit


def _panel():
    """Two signals, with an allele-flipped copy of the first variant."""
    i = np.arange(45)
    u, v = i % 3 - 1, (i // 3) % 3 - 1
    g = np.column_stack([1 + u, 1 - u, 1 + v, (i * i + i // 9) % 3, (i * 7 % 19) % 3])
    x = np.column_stack([np.ones(len(i)), i // 9 - 2])
    y = np.column_stack(
        [
            13 + 4 * u + i % 5,
            12 - 4 * u + i * 5 % 7,
            9 + 3 * v + i // 9,
            15 - 3 * v + i % 11,
        ]
    )
    return y, g, x


def test_frozen_fits_and_switching_priors():
    # Generated on _panel() by frozen baseline run.inference and refit23.estimate
    # with the original compiled axes.cpp and global weights.json. Count distinct
    # variants in each posterior via fm23.distinct. Only includes variant 2
    # in the 95% credible sets returned by joint.credible.
    base_pip = [0.507068297, 0.507068297, 0.940094883, 0.001028497, 0.000911287]
    base_pk = [8.51591541934e-6, 0.058180617591, 0.927441956822, 0.014368909672]
    weighted_pip = [0.589154387, 0.589154387, 0.960300711, 0.048293472, 0.043279682]
    weighted_pk = [1.42700466116e-5, 0.036723753735, 0.696327043830, 0.266934932389]

    # Revisit baseline in the same process to expose any leakage of adaptive weights.
    for prior, pip, pk, groups in [
        (None, base_pip, base_pk, [[0, 1]]),
        (load_prior(None), weighted_pip, weighted_pk, [[2], [0, 1]]),
        (None, base_pip, base_pk, [[0, 1]]),
    ]:
        model, result, cs = fit(*_panel(), precision=54, seed=123, prior=prior)
        assert (model.n, model.p, model.d) == (45, 5, 3)
        assert result["stable"] and cs == groups
        np.testing.assert_allclose(result["pip"], pip, rtol=2e-5, atol=1e-9)
        np.testing.assert_allclose(result["pk"], pk, rtol=2e-5, atol=1e-9)
        np.testing.assert_allclose(result["pnull"], pk[0], rtol=2e-5)


@pytest.mark.parametrize(
    "p, core, initial_gap, final_gap, top_two",
    [
        (34, 34, 0.021410531, 0.0, [0.995607027, 0.723475606]),
        (40, 18, 0.024180951, 0.002490061, [0.994739021, 0.688834794]),
    ],
)
def test_frozen_adaptive_retries(p, core, initial_gap, final_gap, top_two):
    # Both original refit23.estimate fits triggered a retry. At p <= 36 it
    # enumerates all subsets, above 36 it switches to conditional sampling.
    y, g, x = _panel()
    extra = np.random.default_rng(11).integers(0, 3, size=(len(y), p - 4))
    g = np.column_stack([g[:, [0, 2, 3, 4]], extra])
    _, result, cs = fit(y, g, x, precision=54, seed=71, prior=load_prior(None))
    assert result["stable"] and result["refined"] and cs == [[0]]
    assert result["core"] == core
    np.testing.assert_allclose(
        [result["previous_gap"], result["gap"]], [initial_gap, final_gap], rtol=2e-5
    )
    np.testing.assert_allclose(result["pip"][:2], top_two, rtol=2e-5)


def _bayes_factor(model, variants, prior):
    """Integrate a small configuration directly in ordinary probability space."""
    k, d = len(variants), model.d
    if not k:
        return 1.0
    score = model.u[list(variants)].ravel()
    info = np.block([[model.cross([i], [j])[0] for j in variants] for i in variants])

    def gaussian(basis):
        u = basis.T @ score
        a = np.eye(len(u)) + basis.T @ info @ basis
        return np.exp(0.5 * u @ np.linalg.solve(a, u)) / np.sqrt(np.linalg.det(a))

    isotropic = gaussian(np.eye(k * d) * (0.5 / np.sqrt(d)))
    if prior is None:
        return isotropic

    # Enumerate every assignment of unit PAS directions to variants. The
    # shared-axis model ties directions while keeping amplitudes independent.
    def average(axes, sd, shared=False):
        unit = axes / np.linalg.norm(axes, axis=1, keepdims=True)
        choices = ((a,) * k for a in unit) if shared else product(unit, repeat=k)
        return np.mean(
            [gaussian(sd * block_diag(*(a[:, None] for a in row))) for row in choices]
        )

    sites = helmert(d + 1).T
    adjacent = np.diff(sites, axis=0)
    endpoints = sites[[0]] - sites[[-1]]
    trend = np.arange(d + 1)[None, :] @ sites
    factors = [isotropic]
    for axes, sd in [(sites, 0.35), (sites, 0.85), (adjacent, 0.65)]:
        factors.extend([average(axes, sd), average(axes, sd, shared=True)])
    factors.extend([average(endpoints, 0.65), average(trend, 0.65)])
    return (prior.single if k == 1 else prior.multi) @ factors


@pytest.mark.parametrize("adaptive", [False, True])
def test_posterior_against_direct_sum(adaptive):
    y, g, x = _panel()
    prior = load_prior("chr7") if adaptive else None
    model, result, _ = fit(y, g[:, [0, 2, 3, 4]], x, precision=20, prior=prior)
    p = model.p
    pip, pk = np.zeros(p), np.zeros(4)

    def add(variants, mass):
        weight = mass * _bayes_factor(model, variants, prior)
        distinct = set(variants)
        pk[len(distinct)] += weight
        for i in distinct:
            pip[i] += weight

    if adaptive:
        # Each subset of a fixed size has the same prior mass.
        for k in range(4):
            for subset in combinations(range(p), k):
                add(subset, prior.count[k] / comb(p, k))
    else:
        # Explicit labelled draws include inactive slots and repeated variants.
        rho = 1 - 0.5 ** (1 / 3)
        for labels in product(range(-1, p), repeat=3):
            variants = tuple(i for i in labels if i >= 0)
            k = len(variants)
            add(variants, (rho / p) ** k * (1 - rho) ** (3 - k))

    total = pk.sum()
    np.testing.assert_allclose(result["pip"], pip / total, rtol=1e-10)
    np.testing.assert_allclose(result["pk"], pk / total, rtol=1e-10)
    np.testing.assert_allclose(result["pnull"], pk[0] / total, rtol=1e-10)
