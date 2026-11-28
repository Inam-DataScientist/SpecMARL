#!/usr/bin/env python
"""Policy latent space (t-SNE of the actor's last hidden layer), coloured by the traffic situation the
specifications are about; black crosses mark decisions where the policy's own preferred action would have
been rejected by the shield.  Compares MAPPO+shield, SpecMARL without distillation and SpecMARL.

  python scripts/make_latent_figure.py --runs runs --scenario merge --seed 0
writes paper/figures/fig_latent.pdf (+ the raw embeddings in results/latent_<scenario>.npz)
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import torch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from specmarl.envs.highway_ma import make_scenario
from specmarl.envs.spec_env import SpecEnv
from specmarl.rl.mappo import load_agent
from specmarl.rl.methods import METHODS
from specmarl.shield.shield import shielded_select

BLUE, ORANGE, AQUA, YELLOW, MAGENTA = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
INK, INK2 = '#191919', '#666666'
plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'font.size': 8, 'axes.titlesize': 8,
                     'legend.fontsize': 7, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02})
CATS = [('free driving', '#c9c9c9'), ('short gap (R3/R6)', BLUE), ('critical TTC (R4)', ORANGE),
        ('side zone occupied (R1)', AQUA), ('on ramp (R5/C2)', YELLOW)]


def situation(env):
    L = env.local_true
    cat = np.zeros((env.B, env.N), dtype=int)
    cat[L['ONR']] = 4
    cat[(L['SOCL'] | L['SOCR']) & (cat == 0)] = 3
    cat[L['TTC<TTCM']] = 2
    cat[L['UG'] | L['TG<MTG']] = 1
    return cat


def collect(run, scen, dev, episodes=8, n_envs=16):
    agent, cfgd = load_agent(run, dev)
    method = METHODS[cfgd['train']['method']]
    skw = cfgd['train'].get('scenario_kwargs') or {}
    env = SpecEnv(make_scenario(scen, **skw), n_envs, seed=2_000_000, use_aut_obs=method.aut_obs)
    rng = np.random.default_rng(0)
    H, C, X = [], [], []
    net = agent.actor.net
    for e in range(episodes):
        obs, _ = env.reset(seed=2_000_000 + e)
        for t in range(env.cfg.horizon):
            o = torch.as_tensor(obs, device=dev)
            with torch.no_grad():
                h = net[:4](o).cpu().numpy()
                probs = torch.softmax(net[4:](net[:4](o)), -1).cpu().numpy().astype(np.float64)
            cat = situation(env)
            alive = env.sim.alive[:, :env.N].copy()
            acts, masks, interv = shielded_select(env, probs, 'coordinated', greedy=True, rng=rng)
            H.append(h[alive]); C.append(cat[alive]); X.append(interv[alive])
            obs, _, _, _, _ = env.step(acts)
    return np.concatenate(H), np.concatenate(C), np.concatenate(X)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='runs')
    ap.add_argument('--scenario', default='merge')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n', type=int, default=3500, help='points per method')
    ap.add_argument('--out', default='paper/figures')
    a = ap.parse_args()
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    methods = [('mappo_shield', 'MAPPO+shield'), ('specmarl_nodistill', 'SpecMARL w/o distillation'), ('specmarl', 'SpecMARL')]
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.55))
    store = {}
    for ax, (m, name) in zip(axs, methods):
        run = os.path.join(a.runs, f'{a.scenario}_{m}_s{a.seed}')
        H, C, X = collect(run, a.scenario, dev)
        rng = np.random.default_rng(0)
        # stratified subsample so that rare situations remain visible
        idx = []
        for k in range(len(CATS)):
            ik = np.nonzero(C == k)[0]
            if len(ik):
                idx.append(rng.choice(ik, min(len(ik), max(a.n // len(CATS), int(a.n * len(ik) / len(C)))), replace=False))
        idx = np.concatenate(idx)
        Z = TSNE(2, perplexity=40, init='pca', random_state=0).fit_transform(PCA(30, random_state=0).fit_transform(H[idx]))
        c, x = C[idx], X[idx]
        store[m] = dict(Z=Z, C=c, X=x)
        for k, (lab, col) in enumerate(CATS):
            sel = (c == k) & ~x
            ax.scatter(Z[sel, 0], Z[sel, 1], s=4.0, color=col, lw=0, alpha=0.85, label=lab, rasterized=True)
            sel = (c == k) & x            # overridden decisions: same colour, dark ring
            ax.scatter(Z[sel, 0], Z[sel, 1], s=6.0, color=col, edgecolors=INK, linewidths=0.35, alpha=0.9, rasterized=True)
        ax.scatter([], [], s=12, color='white', edgecolors=INK, linewidths=0.6, label='overridden by shield (ring)')
        ax.set_title(f'{name}\n{100 * X.mean():.1f}% of decisions overridden by the shield', fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color('#dddddd')
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.06), markerscale=2.5,
               handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, 'fig_latent.pdf'))
    os.makedirs('results', exist_ok=True)
    np.savez_compressed(f'results/latent_{a.scenario}.npz', **{f'{m}_{k}': v for m, d in store.items() for k, v in d.items()})
    print('wrote', os.path.join(a.out, 'fig_latent.pdf'))


if __name__ == '__main__':
    main()
