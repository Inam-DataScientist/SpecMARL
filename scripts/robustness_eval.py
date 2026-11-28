#!/usr/bin/env python
"""Evaluation-time robustness study of trained policies (no retraining):

  comm   : V2V message loss p in {0, .1, .3, .5} with 'robust' (forall) vs 'optimistic' fallback
  noise  : perception noise on human vehicles (position / speed noise, missed detections),
           with nominal atoms vs margin-inflated atoms
  prio   : fixed priority (agent index) vs a fresh random priority order every step

All metrics are w.r.t. the true state and the nominal reference TSD.
  python scripts/robustness_eval.py --runs runs --methods specmarl mappo_shield --seeds 0 1 2
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
from specmarl.eval.evaluate import run_episodes
from specmarl.rl.methods import METHODS
from specmarl.rl.mappo import load_agent

NOISE = {
    'n0': None,
    'n1': {'pos_std': 0.5, 'vel_std': 0.25, 'p_miss': 0.02},
    'n2': {'pos_std': 1.0, 'vel_std': 0.5, 'p_miss': 0.05},
    'n3': {'pos_std': 2.0, 'vel_std': 1.0, 'p_miss': 0.10},
}
# margin-inflated atoms: conservative thresholds for the perceived labels only
MARGIN = {'min_time_gap': 1.5, 'ttc_min': 3.5, 'blind_back': 16.0, 'blind_front': 9.0,
          'rss_b_max': 7.0, 'rss_rho': 0.75, 'near_pair': 30.0, 'pp_range': 90.0}

p = argparse.ArgumentParser()
p.add_argument('--runs', default='runs')
p.add_argument('--out', default='results/robust')
p.add_argument('--methods', nargs='+', default=['specmarl', 'mappo_shield'])
p.add_argument('--scenarios', nargs='+', default=['highway', 'merge', 'stopgo'])
p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
p.add_argument('--episodes', type=int, default=100)
p.add_argument('--studies', nargs='+', default=['comm', 'noise', 'prio'])
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

conds = []
if 'comm' in a.studies:
    for pl in [0.0, 0.1, 0.3, 0.5]:
        for fb in ['robust', 'optimistic']:
            if pl == 0.0 and fb == 'optimistic':
                continue
            conds.append((f'comm_p{pl}_{fb}', dict(comm_loss=pl, fallback=fb)))
if 'noise' in a.studies:
    for nk, nv in NOISE.items():
        for mg in [False, True]:
            conds.append((f'noise_{nk}_{"margin" if mg else "nominal"}', dict(noise=nv, margin=MARGIN if mg else None)))
if 'prio' in a.studies:
    conds.append(('prio_index', dict(priority='index')))
    conds.append(('prio_random', dict(priority='random')))

for scen in a.scenarios:
    for m in a.methods:
        for s in a.seeds:
            run = os.path.join(a.runs, f'{scen}_{m}_s{s}')
            if not os.path.exists(os.path.join(run, 'model.pt')):
                continue
            agent, cfgd = load_agent(run, dev)
            for name, kw in conds:
                out = os.path.join(a.out, f'{scen}_{m}_s{s}_{name}.json')
                if os.path.exists(out):
                    continue
                res = run_episodes(scen, METHODS[m], agent.act_probs, a.episodes, seed0=10_000 * s, **kw)
                json.dump({'scenario': scen, 'method': m, 'seed': s, 'condition': name, 'episodes': res}, open(out, 'w'))
                print(scen, m, s, name, {k: round(sum(v) / len(v), 3) for k, v in res.items()
                                         if k in ('collision', 'collision_atfault', 'viol_any', 'mean_speed', 'shield_rate')}, flush=True)
