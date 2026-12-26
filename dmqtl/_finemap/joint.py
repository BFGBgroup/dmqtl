"""Joint Bayesian model averaging over 0..3 labelled effects.

Enumerate a core. Integrate its complement by stratified importance sampling.
Under the prior each labelled active effect chooses a uniform SNP, including
repeated choices. Different orders and multiplicities are retained analytically.
"""

import itertools
import math

import numpy as np
from scipy.special import logsumexp, softmax


def evidence(model, rows):
    """Evaluate rows of one, two or three active variant indices."""
    if model.prior is None:
        return _gaussian_evidence(model, rows)
    from .adaptive import adaptive_evidence

    return adaptive_evidence(model, rows, _gaussian_evidence)


def _gaussian_evidence(model, rows):
    """Log marginal likelihood ratio under one N(0,.25/d I) per active label."""
    count, k = rows.shape
    d = model.d
    sd = 0.5 / math.sqrt(d)
    out = np.empty(count)
    chunk = max(16, min(1024, 1_000_000 // max(model.n, d * model.proj.shape[2])))
    for lo in range(0, count, chunk):
        ids = rows[lo : lo + chunk]
        u = model.u[ids].reshape(len(ids), -1) * sd
        cov = np.empty((len(ids), k * d, k * d))
        for i in range(k):
            si = slice(i * d, (i + 1) * d)
            cov[:, si, si] = model.diag[ids[:, i]]
            for j in range(i):
                sj = slice(j * d, (j + 1) * d)
                cross = model.cross(ids[:, i], ids[:, j])
                cov[:, si, sj] = cross
                cov[:, sj, si] = cross.transpose(0, 2, 1)
        cov *= sd**2
        cov += np.eye(k * d)
        sign, ld = np.linalg.slogdet(cov)
        if np.any(sign <= 0):
            raise ArithmeticError("nonpositive marginal precision")
        sol = np.linalg.solve(cov, u[..., None])[..., 0]
        out[lo : lo + len(ids)] = 0.5 * ((u * sol).sum(1) - ld)
    return out


def multisets(items, k):
    """Enumerate sorted tuples and log numbers of distinct permutations."""
    if k == 0:
        return np.empty((1, 0), int), np.zeros(1)
    arr = np.array(list(itertools.combinations_with_replacement(items, k)), int)
    logmult = np.zeros(len(arr))
    if k == 2:
        logmult = np.where(arr[:, 0] == arr[:, 1], 0.0, np.log(2.0))
    if k == 3:
        distinct = (arr[:, 0] != arr[:, 1]).astype(int) + (arr[:, 1] != arr[:, 2])
        logmult = np.log(np.array([1, 3, 6])[distinct])
    return arr, logmult


def select_core(model, single, h):
    if h >= model.p:
        return np.arange(model.p)
    ranked = np.argsort(-single, kind="stable")
    chosen = list(ranked[: max(2, h // 2)])
    # Conditional screens include marginally weak variants that become strong
    # after conditioning. The remaining variants retain full sampling support.
    ids = np.arange(model.p)
    for i in ranked[:2]:
        vals = evidence(model, np.column_stack([np.full_like(ids, i), ids]))
        order = np.argsort(-vals, kind="stable")
        chosen.extend(j for j in order[: max(2, h // 4)] if j not in chosen)
    for j in ranked:
        if len(chosen) >= h:
            break
        if j not in chosen:
            chosen.append(j)
    return np.sort(np.array(chosen[:h]))


def integrate(model, single, core, rng, budget, labels=3):
    """Enumerate all singletons and core combinations, sampling the remaining strata."""
    p = model.p
    rho = 1 - 0.5 ** (1 / labels)
    tail = np.setdiff1d(np.arange(p), core)
    if len(tail):
        q = 0.45 / len(tail) + 0.55 * softmax(0.55 * single[tail])
    states = []
    logs = []

    def keep(a, b):
        states.append(np.pad(a, ((0, 0), (0, labels - a.shape[1])), constant_values=-1))
        logs.append(b)

    keep(np.empty((1, 0), int), np.array([np.log(0.5)]))
    for k in range(1, labels + 1):
        prior = (
            np.log(math.comb(labels, k))
            + k * np.log(rho / p)
            + (labels - k) * np.log1p(-rho)
        )
        if k == 1:
            keep(np.arange(p)[:, None], single + prior)
            continue
        rows, mult = multisets(core, k)
        keep(rows, evidence(model, rows) + prior + mult)
        if not len(tail):
            continue
        for r in range(k):
            # r core slots, k-r tail slots. For each fixed core multiset,
            # average likelihood/proposal over independent ordered tail draws.
            prefix, logmult = multisets(core, r)
            rep = max(4, math.ceil(budget / len(prefix)))
            draws = rng.choice(len(tail), size=(rep * len(prefix), k - r), p=q)
            candidates = np.column_stack([np.repeat(prefix, rep, axis=0), tail[draws]])
            weights = (
                prior
                + np.log(math.comb(k, r))
                - np.log(rep)
                + np.repeat(logmult, rep)
                - np.log(q[draws]).sum(axis=1)
            )
            keep(candidates, evidence(model, candidates) + weights)
    states = np.vstack(states)
    logs = np.concatenate(logs)
    norm = logsumexp(logs)
    weights = np.exp(logs - norm)
    return states, weights, norm, marginal(states, weights, p)


def marginal(states, weights, p):
    """Count each variant once per state, even if several labels select it."""
    pip = np.zeros(p)
    for col, ids in enumerate(states.T):
        valid = (ids >= 0) & ~(states[:, :col] == ids[:, None]).any(1)
        pip += np.bincount(ids[valid], weights=weights[valid], minlength=p)
    return pip


def gaps(first, second):
    """Disagreement of independent integrations in PIPs and log normalizers."""
    return float(np.max(abs(first[3] - second[3]))), float(abs(first[2] - second[2]))


def pool(first, second, p):
    """Pool two independent estimates before normalizing the posterior."""
    if second is None:
        states, weights, _, pip = first
        gap = loggap = 0.0
    else:
        gap, loggap = gaps(first, second)
        mix = softmax([first[2], second[2]])
        states = np.vstack([first[0], second[0]])
        weights = np.r_[first[1] * mix[0], second[1] * mix[1]]
        pip = marginal(states, weights, p)
    if (
        not np.isfinite(weights).all()
        or abs(weights.sum() - 1) > 1e-7
        or not np.isfinite(pip).all()
        or pip.max() > 1 + 1e-8
    ):
        raise ArithmeticError("invalid posterior")
    return {
        "states": states,
        "weights": weights,
        "pip": pip,
        "pnull": weights[states[:, 0] < 0].sum(),
        "gap": gap,
        "loggap": loggap,
    }


def infer(model, seed, core_size=12, budget=192, exact=False):
    single = evidence(model, np.arange(model.p)[:, None])
    core = select_core(model, single, model.p if exact else core_size)
    first = integrate(model, single, core, np.random.default_rng(seed), budget)
    second = None
    if len(core) < model.p:
        second = integrate(model, single, core, np.random.default_rng(seed + 1), budget)
    result = pool(first, second, model.p)
    result.update(
        single=single, core=len(core), budget=budget if second is not None else 0
    )
    return result


def credible(model, result, level=0.95):
    """Disjoint LD-coherent sets with posterior P(any member active) >= level."""
    g = model.g / np.linalg.norm(model.g, axis=0)
    pip = result["pip"]
    s = result["states"]
    w = result["weights"]
    order = np.argsort(-pip, kind="stable")
    used = set()
    groups = []
    if 1 - result["pnull"] < level:
        return groups
    for lead in order:
        if pip.sum() - sum(pip[j] for j in used) < level - 1e-10:
            break
        if lead in used or pip[lead] < 1e-6:
            continue
        neighbors = order[(abs(g[:, lead] @ g)[order] >= 0.5)]
        if pip[neighbors].sum() < level:
            continue
        chosen = []
        active = np.zeros(len(w), bool)
        for j in neighbors:
            if j in used or (chosen and np.min(abs(g[:, j] @ g[:, chosen])) < 0.5):
                continue
            chosen.append(int(j))
            active |= (s == j).any(1)
            if w[active].sum() >= level:
                # Include perfectly linked alternatives; never split equivalent SNPs.
                twin = np.flatnonzero(
                    np.max(abs(g[:, chosen].T @ g), axis=0) > 1 - 1e-10
                )
                group = set(chosen) | set(map(int, twin))
                if not group.intersection(used):
                    groups.append(sorted(group))
                    used.update(group)
                break
    return groups
