"""Fixed GRACO support-plane search in the sensor frame."""

import numpy as np


class InsufficientSupport(ValueError):
    """The sweep has no acceptable background estimate."""


def fit_plane(points, prior):
    """Return the inverse plane vector a in x @ a = 1, and consensus size.

    The input already excludes rays outside the 45-degree fit cone. Candidate
    normals must additionally lie within 25 degrees of the training prior.
    """
    q = points.astype(float)
    if len(q) < 128:
        raise InsufficientSupport("fewer_than_128_valid_returns")

    rng = np.random.default_rng(42)
    q = q[rng.choice(len(q), min(4000, len(q)), replace=False)]
    ranges = np.linalg.norm(q, axis=1)
    rays = q / ranges[:, None]
    threshold = np.cos(np.radians(25))

    def admissible(a):
        norm = np.linalg.norm(a)
        return norm > 0 and 1 < 1 / norm < 100 and a @ prior / norm >= threshold

    best = None
    for index in range(512):
        ii = rng.choice(len(q), 3, replace=False)
        if np.linalg.cond(rays[ii]) > 100:
            continue
        a = np.linalg.solve(rays[ii], 1 / ranges[ii])
        if not admissible(a):
            continue
        inside = np.abs(q @ a - 1) < 0.04
        if inside.sum() < 128:
            continue
        for _ in range(3):
            a = np.linalg.lstsq(rays[inside], 1 / ranges[inside], rcond=None)[0]
            inside = np.abs(q @ a - 1) < 0.04
            if not admissible(a) or inside.sum() < 128:
                break
        else:
            # Prefer few returns behind the plane, then the largest consensus.
            support = int(inside.sum())
            key = (int((q @ a > 1.04).sum()), -support, index)
            if best is None or key < best[0]:
                best = (key, a, support)

    if best is None:
        raise InsufficientSupport("no_supported_prior_consistent_envelope_plane")
    return best[1], best[2]
