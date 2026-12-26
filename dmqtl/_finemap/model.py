"""Dirichlet-multinomial null fit and efficient score information by locus."""

import numpy as np
from scipy.linalg import helmert, solve_triangular
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, log_softmax, softmax

_RIDGE = 1e-4
_GRADIENT_LIMIT = 0.01


def _initial_coefficients(y, x, h):
    n, k = y.shape
    freq = (y.sum(0) + 0.5) / (y.sum() + k * 0.5)
    logits = np.ones((n, 1)) @ (np.log(freq) @ h)[None, :]
    return np.linalg.lstsq(x, logits, rcond=None)[0].ravel()


def _fit_null(y, x, precision):
    """Fit orthonormal logits, with optional estimation of a common precision."""
    n, k = y.shape
    d = k - 1
    h = helmert(k).T
    totals = y.sum(1)
    q = x.shape[1]
    start = _initial_coefficients(y, x, h)
    estimate = precision is None
    bounds = [(None, None)] * len(start)
    if estimate:
        start = np.r_[start, np.log(40.0)]
        bounds.append((np.log(0.25), np.log(5000.0)))

    def loss(theta):
        b = theta[: q * d].reshape(q, d)
        f = np.exp(theta[-1]) if estimate else precision
        a = f * softmax(x @ b @ h.T, axis=1)
        v = digamma(y + a) - digamma(a)
        ll = (gammaln(y + a) - gammaln(a)).sum() - 0.5 * _RIDGE * (b * b).sum()
        score = a * (v - (a * v).sum(1, keepdims=True) / f)
        grad = (x.T @ score @ h - _RIDGE * b).ravel()
        if estimate:
            ll += (gammaln(f) - gammaln(f + totals)).sum()
            grad = np.r_[
                grad, (a * v).sum() + f * (digamma(f) - digamma(f + totals)).sum()
            ]
        return -ll, -grad

    fit = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-13, "gtol": 1e-6, "maxls": 40},
    )
    if not fit.success or np.max(abs(fit.jac[: q * d])) > _GRADIENT_LIMIT:
        # Near the optimum the change in the summed likelihood can be below
        # rounding precision. Restart on the mean likelihood per donor.
        def per_donor(theta):
            value, gradient = loss(theta)
            return value / n, gradient / n

        fit = minimize(
            per_donor,
            fit.x,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 800, "ftol": 1e-14, "gtol": 5e-7, "maxls": 60},
        )
        fit.jac *= n

    f = np.exp(fit.x[-1]) if estimate else float(precision)
    b = fit.x[: q * d].reshape(q, d)
    gradient = np.max(abs(fit.jac[: q * d]))
    if not fit.success or not np.isfinite(gradient) or gradient > _GRADIENT_LIMIT:
        raise ArithmeticError(f"null fit {fit.message} gradient={gradient:.5g}")
    pi = softmax(x @ b @ h.T, axis=1)
    return pi, f, _RIDGE, b, gradient


def _fixed_fit(y, x, precision):
    """Retry the same fixed-precision fit using log rising factorials."""
    n, k = y.shape
    d = k - 1
    q = x.shape[1]
    h = helmert(k).T
    counts = np.asarray(y, dtype=int).ravel()
    if not np.array_equal(y.ravel(), counts) or counts.sum() > 5_000_000:
        raise ValueError("count or memory range of fixed likelihood")
    f = float(precision)
    cells = np.repeat(np.arange(n * k), counts)
    steps = np.arange(len(cells)) - np.repeat(np.cumsum(counts) - counts, counts)
    offsets = np.log(np.maximum(steps, 1)) - np.log(f)
    offsets[steps == 0] = -np.inf
    start = _initial_coefficients(y, x, h)

    def loss(theta):
        b = theta.reshape(q, d)
        log_pi = log_softmax(x @ b @ h.T, axis=1)
        logits = log_pi.ravel()[cells]
        terms = np.logaddexp(logits, offsets)
        w = np.bincount(cells, weights=np.exp(logits - terms), minlength=n * k).reshape(
            n, k
        )
        grad = x.T @ (w - np.exp(log_pi) * w.sum(1, keepdims=True)) @ h - _RIDGE * b
        return -terms.sum() + _RIDGE * 0.5 * (theta @ theta), -grad.ravel()

    fit = minimize(
        loss,
        start,
        method="L-BFGS-B",
        jac=True,
        options={
            "ftol": 1e-15,
            "gtol": 1e-6,
            "maxiter": 1500,
            "maxls": 80,
            "maxcor": 30,
        },
    )
    if not fit.success or abs(fit.jac).max() > _GRADIENT_LIMIT:
        fit = minimize(
            loss, fit.x, method="BFGS", jac=True, options={"gtol": 1e-4, "maxiter": 500}
        )
    grad = float(abs(fit.jac).max())
    if not fit.success or not np.isfinite(grad) or grad > _GRADIENT_LIMIT:
        raise ArithmeticError(f"fixed precision solver gradient {grad:g}")
    b = fit.x.reshape(q, d)
    return softmax(x @ b @ h.T, axis=1), f, _RIDGE, b, grad


def null_fit(y, x, precision=None):
    if np.any(y.sum(0) == 0):
        raise ValueError("unobserved PAS")
    if precision is not None:
        precision = float(precision)
        if not np.isfinite(precision) or precision <= 0:
            raise ValueError("precision must be finite and positive")
    try:
        return _fit_null(y, x, precision)
    except ArithmeticError:
        if precision is None:
            raise
        return _fixed_fit(y, x, precision)


def expected_w(pi, totals, f, h):
    """Return the logit Jacobian and expected information for each donor."""
    a = f * pi
    # Summing the other categories retains their mass when a single probability
    # rounds to 1. Even the smallest remaining mass matters at the last count.
    left = np.cumsum(a, axis=1)
    right = np.cumsum(a[:, ::-1], axis=1)[:, ::-1]
    b = np.column_stack([np.zeros(len(a)), left[:, :-1]]) + np.column_stack(
        [right[:, 1:], np.zeros(len(a))]
    )
    if not np.isfinite(a).all() or (a <= 0).any() or (b <= 0).any():
        raise ArithmeticError("degenerate null composition")
    n = totals[:, None].astype(float)
    mass = np.exp(gammaln(b + n) - gammaln(b) + gammaln(f) - gammaln(f + n))
    norm = mass.copy()
    diff = np.zeros_like(a)
    weight = np.zeros_like(a)
    # Beta-binomial marginal recursion. The trigamma difference after t
    # observations is the sum of (a+j)^-2 for j=0,...,t-1.
    for j in range(int(n.max())):
        diff += (a / (a + j)) ** 2
        active = n > j
        ratio = np.where(
            active,
            (n - j) / (j + 1) * (a + j) / np.where(active, b + (n - (j + 1)), 1),
            0,
        )
        mass *= ratio
        weight += mass * diff
        norm += mass

    # Recompute underflowed marginals on the log scale and check their means.
    bad = (abs(norm - 1) > 1e-6) | ~np.isfinite(weight) | ~np.isfinite(norm)
    for i, k in zip(*np.nonzero(bad)):
        nn = int(n[i, 0])
        z = np.arange(nn, dtype=float)
        ratio = (
            np.log(nn - z)
            - np.log(z + 1)
            + np.log(a[i, k] + z)
            - np.log(b[i, k] + (nn - 1 - z))
        )
        pmf = softmax(np.r_[0.0, np.cumsum(ratio)])
        if (
            not np.isfinite(pmf).all()
            or abs(pmf.sum() - 1) > 1e-8
            or not np.isclose(
                pmf @ np.arange(nn + 1), nn * pi[i, k], rtol=1e-6, atol=1e-8
            )
        ):
            raise ArithmeticError("beta-binomial probability check")
        weight[i, k] = pmf @ np.cumsum(np.r_[0.0, (a[i, k] / (a[i, k] + z)) ** 2])
    centered = h - (pi @ h)[:, None, :]
    return a[:, :, None] * centered, np.einsum(
        "nki,nk,nkj->nij", centered, weight, centered
    )


class Score:
    """Nuisance-adjusted DM scores with cross information computed on demand."""

    def __init__(self, y, g, x, precision=None, *, prior=None):
        y, g, x = (np.asarray(a, dtype=float) for a in (y, g, x))
        if (
            y.ndim != 2
            or g.ndim != 2
            or x.ndim != 2
            or len(y) != len(g)
            or len(y) != len(x)
        ):
            raise ValueError(
                "counts, genotypes and covariates must be matrices with matching rows"
            )
        if y.shape[1] < 2 or g.shape[1] < 1 or x.shape[1] < 1:
            raise ValueError("need at least two PAS, one variant and an intercept")
        if (
            not np.isfinite(y).all()
            or np.any(y < 0)
            or not np.allclose(y, y.round(), rtol=0, atol=1e-6)
        ):
            raise ValueError("invalid counts")
        y = y.round()
        use = y.sum(1) > 0
        if not use.any():
            raise ValueError("no donors with positive total counts")
        y, x, g = y[use], x[use], g[use]
        if not np.isfinite(x).all():
            raise ValueError("missing covariates")
        if not np.isfinite(g).all() or np.any(g.std(0) < 1e-9):
            raise ValueError("missing or constant genotypes")
        self.g = g = g - g.mean(0)
        self.prior = prior
        self.n, self.p = g.shape
        self.d = d = y.shape[1] - 1
        h = helmert(d + 1).T

        # Fit in an orthonormal basis of the nuisance design's column space.
        left, s, _ = np.linalg.svd(x, full_matrices=False)
        x = left[:, s > s.max() * 1e-9] * np.sqrt(self.n)
        if not x.shape[1] or self.n <= x.shape[1] + 5:
            raise ValueError(
                "insufficient residual degrees of freedom or empty covariate design"
            )
        pi, self.f, ridge, b, self.grad = null_fit(y, x, precision)
        jac, w = expected_w(pi, y.sum(1), self.f, h)
        self.w = w.reshape(self.n, -1)
        v = digamma(y + pi * self.f) - digamma(pi * self.f)
        r = np.einsum("nk,nki->ni", v, jac)
        q = x.shape[1] * d
        wx = (
            (x[:, :, None, None] * w[:, None, :, :])
            .transpose(0, 2, 1, 3)
            .reshape(self.n, d * q)
        )
        ax = (x.T @ wx).reshape(-1, q)
        chol = np.linalg.cholesky((ax + ax.T) / 2 + ridge * np.eye(q))
        proj = solve_triangular(chol, (g.T @ wx).reshape(-1, q).T, lower=True).T
        adj = solve_triangular(chol, (x.T @ r - ridge * b).ravel(), lower=True)
        self.u = g.T @ r - (proj @ adj).reshape(self.p, d)
        self.proj = proj.reshape(self.p, d, q)
        self.diag = ((g * g).T @ self.w).reshape(
            self.p, d, d
        ) - self.proj @ self.proj.transpose(0, 2, 1)
        if (
            not np.isfinite(self.diag).all()
            or np.min(np.linalg.eigvalsh(self.diag)[:, 0]) < -1e-6
        ):
            raise ArithmeticError("invalid diagonal information")

    def cross(self, i, j):
        """Compute one information block per pair of variant indices."""
        raw = ((self.g[:, i] * self.g[:, j]).T @ self.w).reshape(-1, self.d, self.d)
        return raw - self.proj[i] @ self.proj[j].transpose(0, 2, 1)
