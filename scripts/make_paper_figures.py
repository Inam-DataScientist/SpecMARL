#!/usr/bin/env python
"""Publication figures (vector PDF) generated from the evaluation results.

  fig_scenarios.pdf  - bird's-eye snapshots of the three scenarios with the specification geometry
  fig_tradeoff.pdf   - safety vs. efficiency for every method (violations / at-fault collisions vs. speed)
  fig_robust.pdf     - perception noise (nominal vs. margin atoms) and V2V message loss
  fig_policy.pdf     - what the policy learned (shield removed) + effect of translation errors

Colour: categorical slots in fixed order (SpecMARL = slot 1 blue, MAPPO+shield = slot 2 orange,
MAPPO-Lagrangian = slot 3 aqua); all other methods recede in grey with direct labels.
  python scripts/make_paper_figures.py [--eval results/eval --robust results/robust --out paper/figures]
"""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Polygon
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647'
INK, INK2, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({
    'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'dejavuserif',
    'font.size': 8, 'axes.titlesize': 8.5, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'axes.edgecolor': INK2, 'axes.linewidth': 0.6, 'axes.labelcolor': INK,
    'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 150, 'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})
SCEN = [('highway', 'Highway'), ('merge', 'On-ramp merge'), ('stopgo', 'Stop-and-go')]
NAMES = {'idm_mobil': 'IDM/MOBIL', 'idm_mobil_shield': 'IDM/MOBIL+shield', 'ippo': 'IPPO', 'mappo': 'MAPPO',
         'mappo_rs': 'MAPPO+RS', 'mappo_as': 'MAPPO+AS', 'mappo_rs_as': 'MAPPO+RS+AS', 'mappo_lag': 'MAPPO-Lag',
         'mappo_shield': 'MAPPO+shield', 'specmarl': 'SpecMARL', 'specmarl_nodistill': 'w/o distillation'}
HL = {'specmarl': BLUE, 'mappo_shield': ORANGE, 'mappo_lag': AQUA}


def load(pattern, keyf):
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pattern):
        d = json.load(open(f))
        for m, v in d['episodes'].items():
            D[keyf(d)][m].append(np.mean(v))
    return D


def mci(vals, scale=1.0):
    v = np.asarray(vals) * scale
    if len(v) < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))


# --------------------------------------------------------------------------- 1) scenarios
def fig_scenarios(out):
    from specmarl.envs.highway_ma import LANE_W, make_scenario
    from specmarl.envs.spec_env import SpecEnv
    from specmarl.rl.methods import METHODS
    from specmarl.shield.shield import shielded_select
    fig, axs = plt.subplots(3, 1, figsize=(7.16, 3.9))
    for ax, (sc, title), steps in zip(axs, SCEN, [18, 22, 30]):
        env = SpecEnv(make_scenario(sc), 1, seed=7)
        env.reset(seed=11)
        for _ in range(steps):
            a, _, _ = shielded_select(env, env.rule_based_scores(), 'coordinated', greedy=True)
            env.step(a)
        s, c, N = env.sim, env.cfg, env.N
        ax_alive = np.nonzero(s.alive[0, :N])[0]
        xs_av = s.x[0, ax_alive]
        x0 = xs_av[0] + np.mean(s.dx(xs_av[0], xs_av)) if sc != 'merge' else c.ramp_end - 95
        W = 260.0
        dx = s.dx(x0, s.x[0])
        ax.set_xlim(-W / 2, W / 2)
        lanes = list(range(c.n_lanes))
        ax.set_ylim(-1.5 * LANE_W if c.ramp else -0.6 * LANE_W, (c.n_lanes - 0.4) * LANE_W)
        for l in lanes:
            ax.add_patch(Rectangle((-W / 2, (l - 0.5) * LANE_W), W, LANE_W, color='#f2f2f2', zorder=0, lw=0))
            if l > 0:
                ax.plot([-W / 2, W / 2], [(l - 0.5) * LANE_W] * 2, color='white', lw=1.0, ls=(0, (6, 6)), zorder=1)
        ax.plot([-W / 2, W / 2], [(c.n_lanes - 0.5) * LANE_W] * 2, color=INK2, lw=0.8, zorder=1)
        if c.ramp:
            r0, r1 = s.dx(x0, c.ramp_start), s.dx(x0, c.ramp_end)
            ax.add_patch(Rectangle((r0, -1.5 * LANE_W), r1 - r0, LANE_W, color='#e9e9e9', zorder=0, lw=0))
            ax.plot([r0, r1], [-0.5 * LANE_W] * 2, color='white', lw=1.0, ls=(0, (6, 6)), zorder=1)
            ax.plot([r1, r1], [-1.5 * LANE_W, -0.5 * LANE_W], color=INK, lw=1.6, zorder=3)
            ax.text(r1 + 2, -1.05 * LANE_W, 'ramp end', fontsize=6.5, color=INK2, va='center')
            ax.plot([-W / 2, r0], [-0.5 * LANE_W] * 2, color=INK2, lw=0.8)
            ax.plot([r1, W / 2], [-0.5 * LANE_W] * 2, color=INK2, lw=0.8)
        else:
            ax.plot([-W / 2, W / 2], [-0.5 * LANE_W] * 2, color=INK2, lw=0.8, zorder=1)
        # specification geometry for AV 0: blind-spot zones and RSS distance to its leader
        cand = [k for k in range(N) if s.alive[0, k] and s.lane[0, k] >= 0 and abs(dx[k]) < W / 2 - 25]
        i = min(cand, key=lambda k: abs(dx[k] + 30)) if cand else 0
        xi, yi = dx[i], s.y[0, i]
        if s.alive[0, i]:
            for side in (+1, -1):
                ly = yi + side * LANE_W
                if -0.5 * LANE_W - (LANE_W if c.ramp else 0) <= ly <= (c.n_lanes - 0.5) * LANE_W:
                    ax.add_patch(Rectangle((xi - c.blind_back - 2.5, ly - LANE_W / 2 + 0.3), c.blind_back + c.blind_front + 5,
                                           LANE_W - 0.6, color=BLUE, alpha=0.10, lw=0, zorder=1))
            v, = s.v[0, i:i + 1]
            d_rss = v * c.rss_rho + 0.5 * c.rss_a_acc * c.rss_rho ** 2 + (v + c.rss_rho * c.rss_a_acc) ** 2 / (2 * c.rss_b_min) - (0.9 * v) ** 2 / (2 * c.rss_b_max)
            d_rss = min(d_rss, W / 2 - xi - 8)
            ax.annotate('', xy=(xi + 2.5 + d_rss, yi), xytext=(xi + 2.5, yi),
                        arrowprops=dict(arrowstyle='->', color=BLUE, lw=0.9), zorder=4)
            ax.text(xi + 2.5 + d_rss / 2, yi + 0.42 * LANE_W, 'RSS distance', fontsize=6, color=BLUE, ha='center')
            ax.text(xi - c.blind_back / 2 - 2, yi + 0.62 * LANE_W, 'side zone', fontsize=6, color=BLUE, ha='center')
        for j in range(s.V):
            if not s.alive[0, j] or abs(dx[j]) > W / 2 - 6:
                continue
            L = s.length[0, j]
            if j < N:
                col, ec, z = BLUE, '#174f8f', 5
            else:
                t = s.driver_type[0, j]
                col = {0: '#b8b8b8', 1: ORANGE, 2: '#7a7a7a', 3: VIOLET}.get(int(t), '#b8b8b8')
                ec, z = 'white', 4
            ax.add_patch(FancyBboxPatch((dx[j] - L / 2, s.y[0, j] - 0.95), L, 1.9, boxstyle='round,pad=0,rounding_size=0.6',
                                        fc=col, ec=ec, lw=0.6, zorder=z))
            if j < N:
                ax.text(dx[j], s.y[0, j], f'{j}', color='white', fontsize=5.5, ha='center', va='center', zorder=6, weight='bold')
        ax.set_title(title, loc='left', fontsize=8, color=INK, pad=2)
        ax.set_yticks([]); ax.grid(False)
        for sp in ['left', 'bottom']:
            ax.spines[sp].set_visible(False)
        ax.set_xticks([])
        ax.set_aspect('auto')
    # legend
    hs = [Rectangle((0, 0), 1, 1, fc=BLUE), Rectangle((0, 0), 1, 1, fc='#b8b8b8'), Rectangle((0, 0), 1, 1, fc=ORANGE),
          Rectangle((0, 0), 1, 1, fc='#7a7a7a'), Rectangle((0, 0), 1, 1, fc=VIOLET)]
    fig.legend(hs, ['automated vehicle (id = priority)', 'human (normal)', 'human (aggressive)', 'truck', 'stop-and-go wave vehicle'],
               loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03), handlelength=1.2, columnspacing=1.2)
    axs[0].plot([80, 130], [3.15 * 4, 3.15 * 4], color=INK2, lw=0.9, clip_on=False)
    axs[0].text(102.5, 3.25 * 4, '50 m', fontsize=6, color=INK2, ha='center', va='bottom', clip_on=False)
    fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(out, 'fig_scenarios.pdf'))
    plt.close(fig)


# --------------------------------------------------------------------------- 2) trade-off
def fig_tradeoff(E, out, tag=''):
    methods = ['idm_mobil', 'ippo', 'mappo', 'mappo_rs', 'mappo_as', 'mappo_rs_as', 'mappo_lag', 'mappo_shield', 'specmarl']
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.1), sharex='col')
    for c, (sc, title) in enumerate(SCEN):
        for r, (metric, ylab) in enumerate([('viol_any', 'Episodes with a rule violation (%)'),
                                            ('collision_atfault', 'Episodes with an at-fault collision (%)')]):
            ax = axs[r, c]
            pts = []
            for m in methods:
                k = (sc, m, tag, 'nominal', 'native')
                if k not in E:
                    continue
                x, xe = mci(E[k]['mean_speed'])
                y, ye = mci(E[k][metric], 100)
                pts.append((m, x, y, xe, ye))
            GREYMK = {'idm_mobil': 's', 'ippo': '^', 'mappo': 'v', 'mappo_as': '<', 'mappo_rs': 'D', 'mappo_rs_as': 'P'}
            for m, x, y, xe, ye in pts:
                col = HL.get(m, '#8c8c8c')
                mk = GREYMK.get(m, 'o')
                big = m in HL
                ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, ms=7.5 if m == 'specmarl' else (6 if big else 5), color=col,
                            mec='white', mew=0.8, ecolor=col, elinewidth=0.6, capsize=0, alpha=1.0, zorder=5 if big else 3,
                            label=NAMES[m] if (r == 1 and c == 0) else None)
            OFF = {'specmarl': (-8, 8, 'right'), 'mappo_shield': (8, 8, 'left'), 'mappo_lag': (8, 19, 'left')}
            for m, x, y, xe, ye in pts:
                if m in OFF:
                    ox, oy, ha = OFF[m]
                    ax.annotate(NAMES[m], (x, y), xytext=(ox, oy), textcoords='offset points', fontsize=6.5, ha=ha, va='center',
                                color=HL[m], weight='bold', zorder=7)
            if r == 0:
                ax.set_title(title, loc='left')
                ax.set_ylim(-6, 108)
            else:
                ax.set_ylim(bottom=-0.8)
                ax.set_xlabel('Mean AV speed (m/s)')
            if c == 0:
                ax.set_ylabel(ylab, fontsize=7)
        axs[1, c].set_xlim(19.5, 32.5)
    h, l = axs[1, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=9, frameon=False, bbox_to_anchor=(0.5, -0.045), handletextpad=0.2, columnspacing=0.9)
    fig.tight_layout(w_pad=0.6, h_pad=0.6, rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(out, 'fig_tradeoff.pdf'))
    plt.close(fig)


# --------------------------------------------------------------------------- 3) robustness
def fig_robust(R, out):
    if not R:
        return
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.25))
    lv = ['n0', 'n1', 'n2', 'n3']; xl = ['0', 'N1', 'N2', 'N3']
    series = [('specmarl', 'margin', BLUE, '-', 'SpecMARL, margin atoms'), ('specmarl', 'nominal', BLUE, '--', 'SpecMARL, nominal'),
              ('mappo_shield', 'margin', ORANGE, '-', 'MAPPO+shield, margin'), ('mappo_shield', 'nominal', ORANGE, '--', 'MAPPO+shield, nominal')]
    for ax, metric, ttl in [(axs[0], 'viol_any', '(a) Rule violations vs. noise'),
                            (axs[1], 'collision_atfault', '(b) At-fault collisions vs. noise')]:
        for m, mg, col, ls, lab in series:
            ys, es = [], []
            for n in lv:
                vals = [v for sc in ('highway', 'stopgo') for v in R.get((sc, m, f'noise_{n}_{mg}'), {}).get(metric, [])]
                y, e = mci(vals, 100) if vals else (np.nan, 0)
                ys.append(y); es.append(e)
            ys, es = np.array(ys), np.array(es)
            ax.plot(range(4), ys, ls=ls, color=col, lw=1.6, marker='o', ms=4, mec='white', mew=0.6, label=lab)
            ax.fill_between(range(4), ys - es, ys + es, color=col, alpha=0.10, lw=0)
        ax.set_xticks(range(4)); ax.set_xticklabels(xl); ax.set_xlabel('Perception noise level')
        ax.set_title(ttl, loc='left'); ax.set_ylabel('% of episodes')
    axs[0].legend(frameon=False, loc='center right', fontsize=6)
    ax = axs[2]
    ps = [0.0, 0.1, 0.3, 0.5]
    for m, fb, col, ls, lab in [('mappo_shield', 'optimistic', ORANGE, '--', 'MAPPO+shield, optimistic'),
                                ('mappo_shield', 'robust', ORANGE, '-', 'MAPPO+shield, robust'),
                                ('specmarl', 'robust', BLUE, '-', 'SpecMARL, robust')]:
        ys = []
        for p in ps:
            cond = f'comm_p{p}_robust' if p == 0.0 else f'comm_p{p}_{fb}'
            vals = [v for sc in ('highway', 'stopgo') for v in R.get((sc, m, cond), {}).get('viol_any', [])]
            ys.append(np.mean(vals) * 100 if vals else np.nan)
        ax.plot(ps, ys, ls=ls, color=col, lw=1.6, marker='o', ms=4, mec='white', mew=0.6, label=lab)
    ax.set_xlabel('Message-loss probability $p$'); ax.set_ylabel('% of episodes')
    ax.set_title('(c) V2V message loss', loc='left'); ax.legend(frameon=False, fontsize=6, loc='upper left')
    ax.set_ylim(-0.5, None)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(os.path.join(out, 'fig_robust.pdf'))
    plt.close(fig)


# --------------------------------------------------------------------------- 4) policy + translation errors
def fig_policy(E, out):
    fig = plt.figure(figsize=(7.16, 2.5))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.25], wspace=0.35)
    ax = fig.add_subplot(gs[0])
    meths = [('mappo_shield', 'MAPPO+shield', ORANGE), ('specmarl_nodistill', 'SpecMARL w/o distillation', '#9a9a9a'),
             ('specmarl', 'SpecMARL', BLUE)]
    w = 0.26
    for i, (m, lab, col) in enumerate(meths):
        ys = [np.mean(E.get((sc, m, '', 'nominal', 'noshield'), {}).get('viol_any', [np.nan])) * 100 for sc, _ in SCEN]
        xs = np.arange(3) + (i - 1) * (w + 0.02)
        ax.bar(xs, ys, width=w, color=col, label=lab, zorder=3, edgecolor='white', linewidth=0.8)
        for x, y in zip(xs, ys):
            if np.isfinite(y):
                ax.text(x, y + 2, f'{y:.0f}' if y >= 10 else f'{y:.1f}', ha='center', fontsize=6, color=INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(['Highway', 'Merge', 'Stop&go'])
    ax.set_ylabel('% episodes with a violation'); ax.set_ylim(0, 112)
    ax.set_title('(a) Shield removed at deployment', loc='left', pad=16)
    ax.legend(frameon=False, fontsize=6, loc='lower left', ncol=3, bbox_to_anchor=(-0.02, 0.99), handlelength=1, columnspacing=0.8)
    ax.grid(axis='x', visible=False)
    # heatmap: translation error -> at-fault collisions
    ax = fig.add_subplot(gs[1])
    rows = [('', 'reference TSD'), ('bart', 'BART translation'), ('retrieval', 'retrieval translation'),
            ('mut_k1_r0', 'C1 weakened'), ('mut_k1_r1', 'R3: no acceleration'), ('mut_k1_r2', 'R1: G !SOC'),
            ('mut_k2_r0', 'R2 + C1 changed'), ('mut_k2_r1', 'R5 + C2 changed'), ('mut_k2_r2', 'R1 + R6 changed')]
    cols = [('viol_any', 'violations'), ('collision_atfault', 'at-fault coll.'), ('mean_speed', 'speed')]
    M = np.full((len(rows), 3 * len(SCEN)), np.nan)
    for i, (t, _) in enumerate(rows):
        for j, (sc, _) in enumerate(SCEN):
            k = (sc, 'specmarl', t, 'nominal', 'native')
            for c, (met, _) in enumerate(cols):
                if k in E:
                    M[i, j * 3 + c] = np.mean(E[k][met]) * (1 if met == 'mean_speed' else 100)
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list('seq', ['#ffffff', '#fde1d3', '#f9a77a', '#f47230', '#b4471a'])
    show = M.copy()
    for j in range(len(SCEN)):          # speed column: shade by speed loss relative to the reference
        ref = M[0, j * 3 + 2]
        show[:, j * 3 + 2] = np.clip((ref - M[:, j * 3 + 2]) / max(ref, 1) * 100, 0, 100)
    ax.imshow(np.clip(show, 0, 100), cmap=cm, vmin=0, vmax=100, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                v = M[i, j]
                ax.text(j, i, f'{v:.0f}' if v >= 10 or (j % 3 == 2) else f'{v:.1f}', ha='center', va='center', fontsize=5.5,
                        color='white' if show[i, j] > 60 else INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[1] for r in rows], fontsize=6)
    ax.set_xticks(range(3 * len(SCEN))); ax.set_xticklabels(['viol.', 'AF', 'speed'] * 3, fontsize=5.5)
    for j, t in enumerate(['Highway', 'Merge', 'Stop&go']):
        ax.text(j * 3 + 1, -0.95, t, ha='center', fontsize=6.5, color=INK)
    for j in range(1, len(SCEN)):
        ax.axvline(j * 3 - 0.5, color='white', lw=2)
    ax.axhline(2.5, color='white', lw=2)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0)
    ax.set_title('(b) Effect of specification errors on SpecMARL (%, speed in m/s)', loc='left', pad=14)
    fig.savefig(os.path.join(out, 'fig_policy.pdf'))
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--eval', default='results/eval')
    ap.add_argument('--robust', default='results/robust')
    ap.add_argument('--out', default='paper/figures')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    E = load(os.path.join(a.eval, '*.json'), lambda d: (d['scenario'], d['method'], d.get('tag', ''), d['variant'], d.get('deploy', 'native')))
    R = load(os.path.join(a.robust, '*.json'), lambda d: (d['scenario'], d['method'], d['condition']))
    fig_scenarios(a.out); print('fig_scenarios')
    fig_tradeoff(E, a.out); print('fig_tradeoff')
    fig_robust(R, a.out); print('fig_robust')
    fig_policy(E, a.out); print('fig_policy')
