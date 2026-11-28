"""Empirical check of Proposition 1: with the coordinated shield, a uniformly
random joint policy never violates a shieldable requirement; with independent
shields, conflicting simultaneous lane changes (C1) can occur."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from specmarl.envs.highway_ma import make_scenario
from specmarl.envs.spec_env import SpecEnv
from specmarl.shield.shield import shielded_select


def rollout(scen, mode, eps=4, seed=0):
    env = SpecEnv(make_scenario(scen), 32, seed=seed)
    rng = np.random.default_rng(seed)
    tot = {}
    for e in range(eps):
        env.reset(seed=seed * 100 + e)
        for _ in range(env.cfg.horizon):
            p = rng.dirichlet(np.ones(6) * 0.5, (env.B, env.N))
            a, _, _ = shielded_select(env, p, mode, rng=rng)
            env.step(a)
        for k, v in env.episode_metrics().items():
            if k.startswith('violcount_'):
                tot[k] = tot.get(k, 0) + v.sum()
    return env, tot


def test_coordinated_guarantee():
    for scen in ['highway', 'merge', 'stopgo']:
        env, tot = rollout(scen, 'coordinated')
        shieldable = {d['req'] for d in env.ctrl.describe() if d['shield_I'] or d['shield_J']}
        for rid in shieldable:
            assert tot[f'violcount_{rid}'] == 0, (scen, rid, tot)
        print(scen, 'coordinated', tot)


def test_independent_breaks_c1():
    env, tot = rollout('highway', 'independent', eps=6)
    print('highway independent', tot)
    assert tot['violcount_C1'] > 0


if __name__ == '__main__':
    test_coordinated_guarantee(); test_independent_breaks_c1(); print('ok')
