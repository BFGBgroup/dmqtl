"""Conditional scan proposals for dense cis panels. Same prior, likelihood and CS as joint.py."""

import math

import numpy as np
from scipy.special import logsumexp, softmax

from .joint import evidence, gaps, marginal, multisets, pool

_DENSE_SCHEDULE = ((15, 768), (22, 4096), (30, 16384), (36, 65536))
_REFINEMENT_SCHEDULE = ((18, 2048), (28, 8192), (40, 32768), (50, 65536))


def proposal(m, single, high=False, extra=()):
    """Mix marginal and conditional scans with a uniform proposal."""
    xs = np.arange(m.p)
    scans = {(): single}

    def scan(a):
        a = tuple(sorted(a))
        if a not in scans:
            ix = np.column_stack([np.full_like(xs, j) for j in a] + [xs])
            scans[a] = evidence(m, ix)
        return scans[a]

    a = int(single.argmax())
    b = int(scan([a]).argmax())
    c = int(scan([a, b]).argmax())
    mode = [a, b, c]
    for j in range(3):
        others = mode[:j] + mode[j + 1 :]
        mode[j] = int(scan(others).argmax())
    if high:
        for j in mode:
            scan([j])
        for j in range(3):
            scan(mode[:j] + mode[j + 1 :])
        for row in extra:
            if len(row) > 1:
                for j in range(len(row)):
                    scan(row[:j] + row[j + 1 :])
    qs = np.array([softmax(0.9 * x) for x in scans.values()]).mean(0)
    # For a diffuse missing signal the uniform part protects prior-like tails.
    return 0.30 / m.p + 0.70 * qs


def unique_logbf(model, rows):
    """Evaluate each sampled multiset once regardless of order."""
    a = np.sort(rows, axis=1)
    p = model.p
    if p > 2000000:
        raise ValueError("index exceeds integer encoding")
    # Three base-p digits must fit a signed 64-bit integer, including on Windows.
    code = a[:, 0].astype(np.int64)
    for col in a.T[1:]:
        code = code * p + col
    _, first, inv = np.unique(code, return_index=True, return_inverse=True)
    vals = evidence(model, a[first])
    return a[first], vals, inv.ravel()


def integrate(m, single, q, seed, h, budget):
    """Sample ordered core/tail slots independently, retaining multiplicities."""
    p = m.p
    core = np.sort(np.argsort(-q, kind="stable")[:h])
    tail = np.setdiff1d(np.arange(p), core)
    rho = 1 - 0.5 ** (1 / 3)
    rng = np.random.default_rng(seed)
    ss = []
    log = []
    modes = []

    def keep(states, w):
        ss.append(
            np.pad(states, ((0, 0), (0, 3 - states.shape[1])), constant_values=-1)
        )
        log.append(w)

    keep(np.empty((1, 0), int), np.array([np.log(0.5)]))
    for k in (1, 2, 3):
        lp = np.log(math.comb(3, k)) + k * np.log(rho / p) + (3 - k) * np.log1p(-rho)
        if k == 1:
            keep(np.arange(p)[:, None], lp + single)
            continue
        a, u = multisets(core, k)
        bf = evidence(m, a)
        best = (bf.max(), a[bf.argmax()].tolist())
        keep(a, lp + u + bf)
        if len(tail):
            for r in range(k):
                # Conditional on r core entries, draw ordered slots independently.
                # Rao-Blackwellize over repeated sampled multisets; no factorial
                # term for the sampled strata, only for the exact core above.
                a = (
                    rng.choice(core, (budget, r), p=q[core] / q[core].sum())
                    if r
                    else np.empty((budget, 0), int)
                )
                b = rng.choice(tail, (budget, k - r), p=q[tail] / q[tail].sum())
                draws = np.column_stack((a, b))
                states, bf, inv = unique_logbf(m, draws)
                if bf.max() > best[0]:
                    best = (bf.max(), states[bf.argmax()].tolist())
                counts = np.bincount(inv)
                corr = (
                    np.log(math.comb(k, r))
                    + r * np.log(q[core].sum())
                    + (k - r) * np.log(q[tail].sum())
                    - np.log(q[states]).sum(1)
                    + np.log(counts / budget)
                )
                keep(states, lp + bf + corr)
        modes.append(best[1])
    x = np.vstack(ss)
    w = np.concatenate(log)
    z = logsumexp(w)
    prob = np.exp(w - z)
    return x, prob, z, marginal(x, prob, p), modes


def conditional(model, seed, initial=None):
    """Run dense-panel integration, or tighten an adaptive fit with excessive gaps."""
    refining = initial is not None
    schedule = _REFINEMENT_SCHEDULE if refining else _DENSE_SCHEDULE
    pip_limit, log_limit = (0.025, 0.08) if refining else (0.04, 0.10)
    single = (
        initial["single"] if refining else evidence(model, np.arange(model.p)[:, None])
    )
    extra = []
    for i, (h, budget) in enumerate(schedule):
        # The fourth dense pass reuses the third proposal.
        if refining or i < 3:
            q = proposal(model, single, high=refining or i > 0, extra=extra)
        rng_seed = seed + (901931 + 2 * i if refining else 104729 + 100 * i)
        left = integrate(model, single, q, rng_seed, h, budget)
        right = integrate(model, single, q, rng_seed + 1, h, budget)
        gap, loggap = gaps(left, right)
        if gap <= pip_limit and loggap <= log_limit:
            break
        extra = left[4] + right[4]

    result = pool(left, right, model.p)
    result.update(
        single=single, core=min(h, model.p), budget=budget if h < model.p else 0
    )
    return result
