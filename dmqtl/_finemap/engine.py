"""Single-locus dmQTL fine mapping with transcript-aware priors."""

import numpy as np

from . import joint, refine
from .model import Score


def _initial(model, seed):
    if model.p > 1000:
        return refine.conditional(model, seed)
    result = joint.infer(model, seed)
    if result["gap"] > 0.04 or result["loggap"] > 0.10:
        result = joint.infer(model, seed + 13, 20, 768)
    if result["gap"] > 0.05 or result["loggap"] > 0.15:
        result = joint.infer(model, seed + 31, 28, 2048)
    return result


def _distinct(result):
    """Posterior for the number of distinct variants, excluding -1 padding."""
    ordered = np.sort(result["states"], axis=1)
    count = (ordered[:, 0] >= 0).astype(int) + (np.diff(ordered, axis=1) > 0).sum(
        axis=1
    )
    pk = np.bincount(count, weights=result["weights"], minlength=4)
    if (
        not np.isfinite(pk).all()
        or abs(pk.sum() - 1) > 1e-6
        or abs(pk @ np.arange(4) - result["pip"].sum()) > 1e-6
    ):
        raise ArithmeticError("invalid distinct-variant posterior")
    return pk


def fit(y, g, x, precision=None, *, seed=0, prior=None):
    """Fit one locus and return the score model, posterior and 95% credible sets.

    Rows are donors. The columns of y, g and x are PAS counts, dosages and
    covariates (including an intercept), respectively. A missing precision is
    estimated under the null. Pass a prior to use adaptive inference.

    The posterior includes inclusion probabilities (pip), probabilities for
    0..3 distinct variants (pk), and integration diagnostics. Credible sets
    contain zero-based indices into g and are withheld for unstable fits.
    """
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    model = Score(y, g, x, precision, prior=prior)
    if prior is not None and model.p < 3:
        raise ValueError("adaptive fine mapping requires at least three variants")

    result = _initial(model, seed)
    # Only modest adaptive panels use the tighter retry schedule.
    previous_gap = None
    if (
        prior is not None
        and model.p <= 1000
        and (result["gap"] > 0.02 or result["loggap"] > 0.06)
    ):
        previous_gap = result["gap"]
        if model.p <= 36:
            result = joint.infer(model, seed, exact=True)
        else:
            result = refine.conditional(model, seed, initial=result)

    result["refined"] = previous_gap is not None
    result["previous_gap"] = previous_gap
    result["stable"] = bool(result["gap"] <= 0.05 and result["loggap"] <= 0.15)
    result["pk"] = _distinct(result)
    groups = joint.credible(model, result, level=0.95) if result["stable"] else []
    return model, result, groups
