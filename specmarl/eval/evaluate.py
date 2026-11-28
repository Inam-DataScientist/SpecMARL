"""Held-out evaluation of trained policies and rule-based controllers.

Evaluation seeds are disjoint from every training seed (offset 10^6).  Traffic
variants test robustness: nominal, dense (+50% humans) and aggressive (50%
aggressive drivers).  All metrics are computed w.r.t. the reference TSD and
the *common* task reward, so returns are comparable across methods.
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, Optional

import numpy as np

from ..envs.highway_ma import make_scenario
from ..envs.spec_env import SpecEnv
from ..rl.methods import METHODS, Method
from ..shield.shield import shielded_select

EVAL_SEED_OFFSET = 1_000_000

VARIANTS = {
    'nominal': {},
    'dense': {'n_humans_scale': 1.5},
    'aggressive': {'frac_aggressive': 0.5},
}


def scenario_for(name: str, variant: str, scenario_kwargs: Optional[Dict] = None):
    kw = dict(VARIANTS[variant])
    scale = kw.pop('n_humans_scale', None)
    kw.update(scenario_kwargs or {})
    cfg = make_scenario(name, **kw)
    if scale:
        cfg = cfg.variant(n_humans=int(round(cfg.n_humans * scale)))
    return cfg


def run_episodes(scenario: str, method: Method, policy: Optional[Callable] = None, n_episodes: int = 200,
                 n_envs: int = 50, variant: str = 'nominal', shield: Optional[str] = None,
                 overrides: Optional[Dict[str, str]] = None, greedy: bool = True, seed0: int = 0,
                 scenario_kwargs: Optional[Dict] = None, noise: Optional[Dict] = None, margin: Optional[Dict] = None,
                 priority: str = 'index', comm_loss: float = 0.0, fallback: str = 'robust'):
    """policy(obs)->probs [B,N,A].  shield: override the method's shield mode
    (e.g. deploy a shield-trained policy without its shield).  noise/margin/priority/comm_loss/fallback:
    robustness conditions (see SpecEnv and shielded_select)."""
    cfg = scenario_for(scenario, variant, scenario_kwargs)
    env = SpecEnv(cfg, n_envs, seed=EVAL_SEED_OFFSET + seed0, use_aut_obs=method.aut_obs, overrides=overrides,
                  noise=noise, margin=margin)
    mode = method.shield if shield is None else shield
    rng = np.random.default_rng(EVAL_SEED_OFFSET + seed0)
    per_ep = {}
    rounds = int(np.ceil(n_episodes / n_envs))
    for k in range(rounds):
        obs, gs = env.reset(seed=EVAL_SEED_OFFSET + seed0 + 7919 * k)
        for t in range(cfg.horizon):
            scores = env.rule_based_scores() if method.rule_based else policy(obs)
            acts, _, _ = shielded_select(env, scores, mode, greedy=greedy or method.rule_based, rng=rng,
                                         priority=priority, comm_loss=comm_loss, fallback=fallback)
            obs, gs, r, done, info = env.step(acts)
        for key, val in env.episode_metrics().items():
            per_ep.setdefault(key, []).extend(np.asarray(val, dtype=float).tolist())
    return {k: v[:n_episodes] for k, v in per_ep.items()}


def summarize(per_ep: Dict[str, list]) -> Dict[str, float]:
    return {k: float(np.mean(v)) for k, v in per_ep.items()}
