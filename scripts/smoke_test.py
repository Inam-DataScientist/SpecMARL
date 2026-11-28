#!/usr/bin/env python
"""2-minute end-to-end check on the GPU machine before launching run_all.sh.
Trains every learned method for 2 iterations on a tiny batch, evaluates, and
checks the shield guarantee (zero violations of shieldable requirements)."""
import os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.rl.methods import METHODS
from specmarl.rl.mappo import TrainConfig, train, load_agent
from specmarl.eval.evaluate import run_episodes

tmp = tempfile.mkdtemp()
try:
    for scen in ['highway', 'merge', 'stopgo']:
        for name, m in METHODS.items():
            if m.rule_based:
                continue
            if scen != 'merge' and name not in ('specmarl', 'mappo', 'ippo'):
                continue
            run = train(TrainConfig(scenario=scen, method=name, iterations=2, n_envs=4, out_dir=tmp), log_fn=lambda *a: None)
            agent, cfgd = load_agent(run)
            res = run_episodes(scen, m, agent.act_probs, n_episodes=4, n_envs=4)
            print(f'ok {scen:8s} {name:18s} coll={np.mean(res["collision"]):.2f} viol={np.mean(res["viol_any"]):.2f}')
            if m.shield == 'coordinated':
                shieldable = [s['req'] for s in cfgd['specs'] if s['shield_I'] or s['shield_J']]
                for rid in set(shieldable):
                    assert np.sum(res[f'violcount_{rid}']) == 0, (scen, name, rid)
    ov = {'R3': 'G | ! PP ! AI'}
    run = train(TrainConfig(scenario='highway', method='specmarl', iterations=1, n_envs=4, out_dir=tmp, overrides=ov, tag='ov'),
                log_fn=lambda *a: None)
    print('ok override run', run)
    print('SMOKE TEST PASSED')
finally:
    shutil.rmtree(tmp)
