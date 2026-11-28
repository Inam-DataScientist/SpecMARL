#!/usr/bin/env python
"""Learning curves (mean +- 95% CI over seeds) from runs/*/train_log.jsonl."""
import argparse, glob, json, os, re
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--runs', default='runs')
p.add_argument('--out', default='paper/figures')
p.add_argument('--methods', nargs='+', default=['mappo', 'mappo_rs_as', 'mappo_lag', 'mappo_shield', 'specmarl'])
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

curves = defaultdict(list)
for f in glob.glob(os.path.join(a.runs, '*', 'train_log.jsonl')):
    run = os.path.basename(os.path.dirname(f))
    m = re.match(r'(highway|merge|stopgo)_(.+)_s(\d+)$', run)
    if not m or m.group(2) not in a.methods:
        continue
    recs = [json.loads(l) for l in open(f)]
    curves[(m.group(1), m.group(2))].append(recs)

COLORS = ['#7f7f7f', '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
metrics = [('return', 'Task return'), ('collision', 'Collision rate'), ('viol_any', 'Violation rate'),
           ('mean_speed', 'Mean speed (m/s)')]
for scen in ['highway', 'merge', 'stopgo']:
    fig, axs = plt.subplots(1, len(metrics), figsize=(14, 3))
    for ci, meth in enumerate(a.methods):
        runs = curves.get((scen, meth))
        if not runs:
            continue
        L = min(len(r) for r in runs)
        x = np.array([r['agent_steps'] for r in runs[0][:L]]) / 1e6
        for ax, (key, lab) in zip(axs, metrics):
            y = np.array([[r[key] for r in run[:L]] for run in runs])
            k = 10   # moving average
            y = np.array([np.convolve(row, np.ones(k) / k, mode='valid') for row in y])
            xx = x[k - 1:]
            mu = y.mean(0); se = y.std(0, ddof=1) / np.sqrt(len(y)) if len(y) > 1 else 0 * mu
            ax.plot(xx, mu, color=COLORS[ci % len(COLORS)], label=meth, lw=1.4)
            ax.fill_between(xx, mu - 1.96 * se, mu + 1.96 * se, color=COLORS[ci % len(COLORS)], alpha=0.15)
            ax.set_xlabel('Agent steps (M)'); ax.set_title(lab, fontsize=9)
    axs[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f'curves_{scen}.pdf'))
    print('saved', scen)
