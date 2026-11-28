#!/usr/bin/env python
"""Evaluate every trained run (and the rule-based controllers) on held-out
seeds and traffic variants.  Writes one JSON of per-episode metrics per
(run, variant[, deployment mode]) into results/eval/.

  python scripts/evaluate_all.py --runs runs --episodes 200
"""
import argparse, glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.eval.evaluate import VARIANTS, run_episodes
from specmarl.rl.methods import METHODS

p = argparse.ArgumentParser()
p.add_argument('--runs', default='runs')
p.add_argument('--out', default='results/eval')
p.add_argument('--episodes', type=int, default=200)
p.add_argument('--variants', nargs='+', default=list(VARIANTS))
p.add_argument('--scenarios', nargs='+', default=['highway', 'merge', 'stopgo'])
p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
p.add_argument('--skip_existing', action='store_true')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)


def save(name, data):
    with open(os.path.join(a.out, name + '.json'), 'w') as f:
        json.dump(data, f)


# rule-based controllers (no training; "seed" = disjoint evaluation seed block)
for scen in a.scenarios:
    for m in ['idm_mobil', 'idm_mobil_shield']:
        for s in a.seeds:
            for var in a.variants:
                name = f'{scen}_{m}_s{s}_{var}'
                if a.skip_existing and os.path.exists(os.path.join(a.out, name + '.json')):
                    continue
                res = run_episodes(scen, METHODS[m], None, a.episodes, variant=var, seed0=10_000 * s)
                save(name, {'scenario': scen, 'method': m, 'seed': s, 'variant': var, 'tag': '', 'deploy': 'native',
                            'episodes': res})
                print(name, {k: round(sum(v) / len(v), 3) for k, v in res.items() if k in ('collision', 'viol_any', 'mean_speed')})

# learned policies
try:
    import torch
    from specmarl.rl.mappo import load_agent
except ImportError:
    print('torch not available - only rule-based controllers were evaluated'); sys.exit(0)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
for run in sorted(glob.glob(os.path.join(a.runs, '*'))):
    if not os.path.exists(os.path.join(run, 'model.pt')):
        continue
    agent, cfgd = load_agent(run, dev)
    tr = cfgd['train']
    if tr['scenario'] not in a.scenarios:
        continue
    method = METHODS[tr['method']]
    deploys = ['native'] + (['noshield'] if method.shield != 'none' else [])
    for var in a.variants:
        for dep in deploys:
            name = f"{os.path.basename(run)}_{var}" + ('' if dep == 'native' else '_noshield')
            if a.skip_existing and os.path.exists(os.path.join(a.out, name + '.json')):
                continue
            res = run_episodes(tr['scenario'], method, agent.act_probs, a.episodes, variant=var,
                               shield=None if dep == 'native' else 'none', overrides=tr.get('overrides'),
                               seed0=10_000 * tr['seed'], scenario_kwargs=tr.get('scenario_kwargs') or {})
            save(name, {'scenario': tr['scenario'], 'method': tr['method'], 'seed': tr['seed'], 'variant': var,
                        'tag': tr.get('tag', ''), 'deploy': dep, 'episodes': res})
            print(name, {k: round(sum(v) / len(v), 3) for k, v in res.items() if k in ('collision', 'viol_any', 'mean_speed')})
