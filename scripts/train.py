#!/usr/bin/env python
"""Train one (scenario, method, seed).

  python scripts/train.py --scenario merge --method specmarl --seed 0
  python scripts/train.py --scenario highway --method specmarl --overrides nl2spec/out/bart_specs.json --tag bart
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.rl.mappo import TrainConfig, train

p = argparse.ArgumentParser()
p.add_argument('--scenario', default='highway', choices=['highway', 'merge', 'stopgo'])
p.add_argument('--method', default='specmarl')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--iterations', type=int, default=500)
p.add_argument('--n_envs', type=int, default=32)
p.add_argument('--out_dir', default='runs')
p.add_argument('--overrides', default=None, help='json {req_id: formula} from a translator')
p.add_argument('--tag', default='')
p.add_argument('--device', default='auto')
p.add_argument('--n_agents', type=int, default=None, help='scalability / penetration-rate study')
p.add_argument('--n_humans', type=int, default=None)
p.add_argument('--distill', type=float, default=None, help='override distillation weight (sensitivity)')
p.add_argument('--lag_budget', type=float, default=None, help='override cost budget beta (sensitivity)')
p.add_argument('--comfort', action='store_true', help='comfort study: add hard-brake and jerk penalties to the task reward')
a = p.parse_args()
ov = json.load(open(a.overrides)) if a.overrides else None
skw = {k: v for k, v in (('n_agents', a.n_agents), ('n_humans', a.n_humans)) if v is not None}
if a.comfort:
    skw.update(w_hardbrake=0.15, w_jerk=0.05)
extra = {}
if a.lag_budget is not None:
    extra['lag_budget'] = a.lag_budget
cfg = TrainConfig(scenario=a.scenario, method=a.method, seed=a.seed, iterations=a.iterations,
                  n_envs=a.n_envs, out_dir=a.out_dir, overrides=ov, tag=a.tag, device=a.device,
                  scenario_kwargs=skw, distill=a.distill, **extra)
print(train(cfg, log_fn=lambda m: print(m, flush=True)), flush=True)
