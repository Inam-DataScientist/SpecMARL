#!/usr/bin/env python
"""Fig. 2 (c,d): the safety manifold of the car-following rules, computed exactly from the
labelling function and the shield (no learning involved).

(c) admissible-action map over (gap, closing speed) for an AV at 25 m/s in the initial automaton state,
    with the empirical state distribution of AVs overlaid;
(d) 3-D surface of the RSS safe distance (Shalev-Shwartz et al., 2017) over ego and leader speed, with the
    minimum-time-gap rule as a reference plane.
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.envs.highway_ma import make_scenario
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'make_paper_figures.py')).read().split('# ---------------------------------------------------------------------------')[0])

c = make_scenario('highway')


def rss(v, vl):
    vr = v + c.rss_rho * c.rss_a_acc
    return np.maximum(v * c.rss_rho + 0.5 * c.rss_a_acc * c.rss_rho ** 2 + vr ** 2 / (2 * c.rss_b_min) - vl ** 2 / (2 * c.rss_b_max), 0)


def admissible_level(gap, dv, v=25.0):
    """0 = all actions, 1 = no acceleration (R3), 2 = hard brake only (R6)."""
    vl = v - dv
    pp = gap < c.pp_range
    tg = pp & (gap / v < c.min_time_gap)
    ug = (gap < c.pp_range) & (gap < rss(v, vl))
    lvl = np.where(tg, 1, 0)
    return np.where(ug, 2, lvl)


def sample_states(n_eps=6):
    """Car-following states visited by AVs (IDM/MOBIL + shield, stop-and-go traffic)."""
    from specmarl.envs.spec_env import SpecEnv
    from specmarl.shield.shield import shielded_select
    env = SpecEnv(make_scenario('stopgo'), 16, seed=3)
    G, D = [], []
    for e in range(n_eps):
        env.reset(seed=100 + e)
        for t in range(80):
            s = env.sim
            own = s.leader_follower(s.lane)
            g, lv = own['lgap'][:, :env.N], own['lv'][:, :env.N]
            v = s.v[:, :env.N]
            m = (own['li'][:, :env.N] >= 0) & (g < 80) & s.alive[:, :env.N] & (np.abs(v - 25) < 4)
            G.append(g[m]); D.append((v - lv)[m])
            a, _, _ = shielded_select(env, env.rule_based_scores(), 'coordinated', greedy=True)
            env.step(a)
    return np.concatenate(G), np.concatenate(D)


def main(out='paper/figures'):
    fig = plt.figure(figsize=(7.16, 2.8))
    ax = fig.add_subplot(1, 2, 1)
    g = np.linspace(0, 80, 400); dv = np.linspace(-8, 12, 300)
    GG, DD = np.meshgrid(g, dv)
    L = admissible_level(GG, DD)
    cmap = ListedColormap(['#eaf2fc', '#9cc3f0', '#257de0'])
    ax.pcolormesh(GG, DD, L, cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), shading='auto', rasterized=True)
    # R4 hazard (TTC below threshold): the response deadline starts here
    ttc = np.where(DD > 0.1, GG / np.maximum(DD, 1e-3), np.inf)
    cs = ax.contour(GG, DD, ttc, levels=[c.ttc_min], colors=[ORANGE], linewidths=1.3, linestyles='--')
    try:
        gs, ds = sample_states()
        ax.scatter(gs, ds, s=1.0, color=INK, alpha=0.07, lw=0, rasterized=True, label='visited states')
    except Exception as ex:
        print('state sampling skipped:', ex)
    ax.set_xlim(0, 80); ax.set_ylim(-8, 12)
    ax.set_xlabel('Gap to preceding vehicle (m)'); ax.set_ylabel('Closing speed $v-v_\\mathrm{lead}$ (m/s)')
    ax.text(62, -4.6, 'all actions\nadmissible', fontsize=6.5, color=INK, ha='center')
    ax.text(26, -6.4, 'no acceleration\n(R3)', fontsize=6.5, color=INK, ha='center')
    ax.text(10.5, 8.5, 'hard brake\nonly (R6)', fontsize=6.5, color='white', ha='center', weight='bold')
    ax.text(25, 4.6, 'TTC = 3 s: R4 braking\ndeadline starts', fontsize=6, color='white', ha='center', rotation=0)
    ax.text(79, -7.5, 'dots: states visited by AVs', fontsize=5.5, color=INK2, ha='right')
    ax.set_title('(c) Shield-admissible actions (ego speed 25 m/s)', loc='left', pad=4)
    ax.grid(False)
    # ---- 3D manifold
    ax3 = fig.add_subplot(1, 2, 2, projection='3d')
    v = np.linspace(0, 35, 60); vl = np.linspace(0, 35, 60)
    V, VL = np.meshgrid(v, vl)
    Z = rss(V, VL)
    surf = ax3.plot_surface(V, VL, Z, cmap='Blues', vmin=-30, vmax=Z.max(), linewidth=0, antialiased=True, alpha=0.82, rcount=60, ccount=60)
    ax3.plot_wireframe(V, VL, c.min_time_gap * V, rstride=10, cstride=10, color=ORANGE, linewidth=0.5, alpha=0.8)
    ax3.contour(V, VL, Z, zdir='z', offset=0, levels=8, cmap='Blues', linewidths=0.6)
    ax3.set_xlabel('ego speed (m/s)', labelpad=-4, fontsize=6.5); ax3.set_ylabel('leader speed (m/s)', labelpad=-4, fontsize=6.5)
    ax3.set_zlabel('distance (m)', labelpad=-4, fontsize=6.5)
    ax3.tick_params(labelsize=5.5, pad=-2)
    ax3.view_init(elev=24, azim=-128)
    for setter in (ax3.set_xticks, ax3.set_yticks):
        setter([0, 10, 20, 30])
    ax3.set_zticks([0, 40, 80, 120])
    ax3.set_title('(d) RSS safe-distance manifold (R6) vs. 1.2 s time gap (R3)', loc='left', fontsize=7.5, pad=0)
    for a in (ax3.xaxis, ax3.yaxis, ax3.zaxis):
        a.pane.set_facecolor('white'); a.pane.set_edgecolor(GRID)
    ax3.text(33, 1, 1.2 * 33 + 7, '1.2 s time gap', color=ORANGE, fontsize=6)
    fig.tight_layout(w_pad=2.5)
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, 'fig_manifold.pdf'))
    print('wrote fig_manifold.pdf')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'paper/figures')
