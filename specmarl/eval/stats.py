"""Statistics: hierarchical bootstrap confidence intervals (resample seeds,
then episodes within seeds) and Welch t-tests between methods."""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats as sps


def seed_means(per_seed: Sequence[Sequence[float]]) -> np.ndarray:
    return np.array([np.mean(s) for s in per_seed])


def hier_bootstrap_ci(per_seed: Sequence[Sequence[float]], n_boot: int = 5000, alpha: float = 0.05,
                      rng=None) -> Tuple[float, float, float]:
    """Two-level bootstrap (seeds, then episodes within seed), vectorised."""
    rng = rng or np.random.default_rng(0)
    per_seed = [np.asarray(s, dtype=float) for s in per_seed if len(s)]
    S = len(per_seed)
    mean = float(np.mean([s.mean() for s in per_seed]))
    # bootstrap means of every seed: [n_boot, S]
    seed_boot = np.stack([s[rng.integers(0, len(s), (n_boot, len(s)))].mean(1) for s in per_seed], 1)
    if S == 1:
        bs = seed_boot[:, 0]
    else:
        pick = rng.integers(0, S, (n_boot, S))
        bs = np.take_along_axis(seed_boot, pick, 1).mean(1)
    lo, hi = np.quantile(bs, [alpha / 2, 1 - alpha / 2])
    return mean, float(lo), float(hi)


def welch(a: Sequence[float], b: Sequence[float]) -> float:
    """p-value of Welch's t-test on seed means."""
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    return float(sps.ttest_ind(a, b, equal_var=False).pvalue)
