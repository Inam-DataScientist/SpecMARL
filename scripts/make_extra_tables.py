#!/usr/bin/env python
"""Tables for the round-2 reviewer studies:
  robust_comm.tex, robust_noise.tex, priority.tex   (results/robust)
  scalability.tex                                    (results/eval, runs tagged N<k>)
  sensitivity.tex                                    (results/eval, runs tagged d<w> / b<beta>)
  externalities.tex                                  (human speed / hard braking, AV comfort)
  prob_improvement.tex                               (probability of improvement, IQM; Agarwal et al. 2021)
"""
import glob, json, os, re, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.eval.stats import hier_bootstrap_ci, seed_means

OUT = 'paper/tables'
os.makedirs(OUT, exist_ok=True)
SCEN = {'highway': 'Highway', 'merge': 'Merge', 'stopgo': 'Stop\\&go'}


def load(pattern, keyf):
    D = defaultdict(lambda: defaultdict(list))
    for f in glob.glob(pattern):
        d = json.load(open(f))
        k = keyf(d)
        for m, v in d['episodes'].items():
            D[k][m].append(v)
    return D


def mean(D, k, m, scale=100.0):
    if k not in D or m not in D[k]:
        return None
    return float(np.mean(seed_means(D[k][m]))) * scale


def fmt(x, f='{:.1f}'):
    return '--' if x is None else f.format(x)


def write(name, lines):
    open(os.path.join(OUT, name + '.tex'), 'w').write('\n'.join(lines))
    print('wrote', name)


# ------------------------------------------------------------------ robustness
R = load('results/robust/*.json', lambda d: (d['scenario'], d['method'], d['condition']))
if R:
    lines = ['\\begin{table}[t]\\centering\\caption{V2V message loss with probability $p$: violation / at-fault collision (\\%). '
             'Robust: the receiver assumes the partner may take any action (Proposition~\\ref{prop:robust}); optimistic: assumes it is passive. '
             'MAPPO + shield relies on the shield (high intervention rate) and therefore exposes the effect of the fallback.}\\label{tab:comm}',
             '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llccc}\\toprule Method & $p$ & Highway & Merge & Stop\\&go\\\\\\midrule']
    for m, mn in [('mappo_shield', 'MAPPO + shield'), ('specmarl', 'SpecMARL')]:
        for pl in ['0.0', '0.1', '0.3', '0.5']:
            for fb in (['robust'] if pl == '0.0' else ['robust', 'optimistic']):
                cells = [f"{fmt(mean(R, (sc, m, f'comm_p{pl}_{fb}'), 'viol_any'))} / "
                         f"{fmt(mean(R, (sc, m, f'comm_p{pl}_{fb}'), 'collision_atfault'))}" for sc in SCEN]
                lines.append(f'{mn} & {pl} {fb if pl != "0.0" else ""} & ' + ' & '.join(cells) + '\\\\')
        lines.append('\\midrule')
    lines[-1] = '\\bottomrule\\end{tabular}}\\end{table}'
    write('robust_comm', lines)

    lines = ['\\begin{table}[t]\\centering\\caption{Perception noise on human vehicles (position/speed std, missed-detection '
             'probability): violation / at-fault collision (\\%) of SpecMARL with nominal and margin-inflated atoms; '
             'speed in m/s, for SpecMARL and MAPPO + shield. N1: 0.5\\,m/0.25\\,m/s/2\\%, N2: 1/0.5/5\\%, N3: 2/1/10\\%.}\\label{tab:noise}',
             '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llccc}\\toprule Noise & Atoms & Highway & Merge & Stop\\&go\\\\\\midrule']
    for nk, mg, mm in [(n, g, x) for x in ['specmarl', 'mappo_shield'] for n in ['n0', 'n1', 'n2', 'n3'] for g in ['nominal', 'margin']]:
        if True:
            cells = []
            for sc in SCEN:
                k = (sc, mm, f'noise_{nk}_{mg}')
                cells.append(f"{fmt(mean(R, k, 'viol_any'))} / {fmt(mean(R, k, 'collision_atfault'))} / {fmt(mean(R, k, 'mean_speed', 1))}")
            lines.append(f"{'SpecMARL' if mm == 'specmarl' else 'MAPPO+sh.'} {nk.upper()} & {mg} & " + ' & '.join(cells) + '\\\\')
    lines.append('\\bottomrule\\end{tabular}}\\end{table}')
    write('robust_noise', lines)

    lines = ['\\begin{table}[t]\\centering\\caption{Fixed vs. random per-step priority order (SpecMARL): violation / at-fault '
             'collision (\\%) / speed (m/s).}\\label{tab:prio}',
             '\\footnotesize\\begin{tabular}{lccc}\\toprule Priority & Highway & Merge & Stop\\&go\\\\\\midrule']
    for pr in ['index', 'random']:
        cells = [f"{fmt(mean(R, (sc, 'specmarl', f'prio_{pr}'), 'viol_any'))} / {fmt(mean(R, (sc, 'specmarl', f'prio_{pr}'), 'collision_atfault'))}"
                 f" / {fmt(mean(R, (sc, 'specmarl', f'prio_{pr}'), 'mean_speed', 1))}" for sc in SCEN]
        lines.append(f'{pr} & ' + ' & '.join(cells) + '\\\\')
    # per-agent speed under fixed priority (fairness)
    lines.append('\\midrule \\multicolumn{4}{l}{Speed per priority rank (fixed order, rank 0 decides first):}\\\\')
    for sc in SCEN:
        k = (sc, 'specmarl', 'prio_index')
        if k in R:
            ranks = sorted([m for m in R[k] if m.startswith('speed_agent')], key=lambda x: int(x[11:]))
            lines.append(f"\\multicolumn{{4}}{{l}}{{{SCEN[sc]}: " + ', '.join(fmt(mean(R, k, r, 1)) for r in ranks) + '}\\\\')
    lines.append('\\bottomrule\\end{tabular}\\end{table}')
    write('priority', lines)

# ------------------------------------------------------------------ scalability / sensitivity / externalities
E = load('results/eval/*.json', lambda d: (d['scenario'], d['method'], d.get('tag', ''), d['variant'], d.get('deploy', 'native')))
scale_tags = sorted({k[2] for k in E if re.fullmatch(r'N\d+', k[2] or '')}, key=lambda t: int(t[1:]))
if scale_tags:
    lines = ['\\begin{table*}[t]\\centering\\caption{Scalability in the number of AVs $N$ (fixed number of human vehicles, i.e. '
             'increasing penetration rate): violation / at-fault collision (\\%) / speed (m/s) / shield time per step (ms).}\\label{tab:scale}',
             '\\footnotesize\\begin{tabular}{llccc}\\toprule $N$ & Method & Highway & Merge & Stop\\&go\\\\\\midrule']
    for t in ['N4'] + [x for x in scale_tags if x != 'N4']:
        for m in ['mappo_lag', 'mappo_shield', 'specmarl_indep', 'specmarl']:
            cells = []
            for sc in SCEN:
                k = (sc, m, '' if t == 'N4' else t, 'nominal', 'native')
                cells.append(f"{fmt(mean(E, k, 'viol_any'))} / {fmt(mean(E, k, 'collision_atfault'))} / "
                             f"{fmt(mean(E, k, 'mean_speed', 1))} / {fmt(mean(E, k, 'shield_ms', 1), '{:.2f}')}")
            lines.append(f"{t[1:]} & {m.replace('_', '-')} & " + ' & '.join(cells) + '\\\\')
        lines.append('\\midrule')
    lines[-1] = '\\bottomrule\\end{tabular}\\end{table*}'
    write('scalability', lines)

sens = sorted({k[2] for k in E if re.fullmatch(r'(d|b)[0-9.]+', k[2] or '')})
if sens:
    lines = ['\\begin{table}[t]\\centering\\caption{Sensitivity (merge, 3 seeds): distillation weight $\\eta_d$ (d) and cost budget '
             '$\\beta$ (b). Violation (\\%) with shield / without shield at deployment, return.}\\label{tab:sens}',
             '\\footnotesize\\begin{tabular}{lccc}\\toprule Setting & Viol. (shield) & Viol. (no shield) & Return\\\\\\midrule']
    for t in sens:
        k = ('merge', 'specmarl', t, 'nominal', 'native'); k2 = ('merge', 'specmarl', t, 'nominal', 'noshield')
        lines.append(f"{t} & {fmt(mean(E, k, 'viol_any'))} & {fmt(mean(E, k2, 'viol_any'))} & {fmt(mean(E, k, 'return', 1))}\\\\")
    lines.append('\\bottomrule\\end{tabular}\\end{table}')
    write('sensitivity', lines)

lines = ['\\begin{table*}[t]\\centering\\caption{Externalities and comfort (nominal): human mean speed (m/s), human hard-braking '
         'events ($<-4$\\,m/s$^2$) per 1000 human-steps, AV hard braking per 1000 AV-steps, AV standstill fraction (\\%), shield '
         'interventions (\\% of decisions).}\\label{tab:extern}',
         '\\footnotesize\\resizebox{\\textwidth}{!}{\\begin{tabular}{l' + 'ccccc' * 3 + '}\\toprule',
         ' & ' + ' & '.join('\\multicolumn{5}{c}{' + SCEN[s] + '}' for s in SCEN) + '\\\\',
         'Method & ' + ' & '.join(['H-spd & H-HB & AV-HB & Stand & Interv.'] * 3) + '\\\\\\midrule']
for m in ['idm_mobil', 'mappo', 'mappo_lag', 'mappo_shield', 'specmarl_nodistill', 'specmarl']:
    cells = []
    for sc in SCEN:
        k = (sc, m, '', 'nominal', 'native')
        cells += [fmt(mean(E, k, 'human_speed', 1)), fmt(mean(E, k, 'human_hardbrake', 1)), fmt(mean(E, k, 'av_hardbrake', 1)),
                  fmt(mean(E, k, 'av_standstill')), fmt(mean(E, k, 'shield_rate'))]
    lines.append(m.replace('_', '-') + ' & ' + ' & '.join(cells) + '\\\\')
lines.append('\\bottomrule\\end{tabular}}\\end{table*}')
write('externalities', lines)


# ------------------------------------------------------------------ probability of improvement + IQM
def prob_improve(a, b, lower_better=True):
    a, b = np.asarray(a), np.asarray(b)
    if not len(a) or not len(b):
        return None
    cmp = (a[:, None] < b[None, :]) if lower_better else (a[:, None] > b[None, :])
    ties = a[:, None] == b[None, :]
    return float((cmp + 0.5 * ties).mean())


def iqm(x):
    x = np.sort(np.asarray(x).ravel())
    n = len(x)
    return float(x[n // 4: n - n // 4].mean()) if n >= 4 else float(x.mean())


lines = ['\\begin{table}[t]\\centering\\caption{Probability that SpecMARL improves on each baseline (seed level, Agarwal et al. 2021) '
         'for violations and at-fault collisions (lower is better) and return (higher is better); IQM of episode return.}\\label{tab:poi}',
         '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llcccc}\\toprule Scen. & Baseline & P(viol.) & P(at-fault) & P(return) & IQM return\\\\\\midrule']
for sc in SCEN:
    ref = (sc, 'specmarl', '', 'nominal', 'native')
    if ref not in E:
        continue
    for m in ['mappo', 'mappo_rs_as', 'mappo_lag', 'mappo_shield', 'idm_mobil']:
        k = (sc, m, '', 'nominal', 'native')
        if k not in E:
            continue
        pv = prob_improve(seed_means(E[ref]['viol_any']), seed_means(E[k]['viol_any']))
        pc = prob_improve(seed_means(E[ref]['collision_atfault']), seed_means(E[k]['collision_atfault'])) if 'collision_atfault' in E[k] else None
        pr = prob_improve(seed_means(E[ref]['return']), seed_means(E[k]['return']), lower_better=False)
        lines.append(f"{SCEN[sc]} & {m.replace('_', '-')} & {fmt(pv, '{:.2f}')} & {fmt(pc, '{:.2f}')} & {fmt(pr, '{:.2f}')} & "
                     f"{iqm(np.concatenate([np.asarray(v) for v in E[k]['return']])):.1f}\\\\")
    lines.append(f"{SCEN[sc]} & \\textbf{{SpecMARL}} & & & & {iqm(np.concatenate([np.asarray(v) for v in E[ref]['return']])):.1f}\\\\\\midrule")
lines.append('\\bottomrule\\end{tabular}}\\end{table}')
write('prob_improvement', lines)

# ------------------------------------------------------------------ comfort study (tag cf)
if any(k[2] == 'cf' for k in E):
    lines = ['\\begin{table*}[t]\\centering\\caption{Comfort study: learned methods retrained with a hard-brake and jerk penalty in the '
             'common task reward (cf) compared with the original reward. Viol. / at-fault collision (\\%), speed (m/s), AV hard braking '
             'per 1000 AV-steps (HB) and mean $|\\Delta a|$ per step in m/s$^2$ (jerk).}\\label{tab:comfort}',
             '\\footnotesize\\resizebox{\\textwidth}{!}{\\begin{tabular}{ll' + 'cccc' * 3 + '}\\toprule',
             ' & & ' + ' & '.join('\\multicolumn{4}{c}{' + SCEN[s] + '}' for s in SCEN) + '\\\\',
             'Method & Reward & ' + ' & '.join(['Viol./AF & Speed & HB & Jerk'] * 3) + '\\\\\\midrule']
    for m in ['mappo', 'mappo_rs_as', 'mappo_lag', 'mappo_shield', 'specmarl']:
        for tag, tn in [('', 'original'), ('cf', 'comfort')]:
            cells = []
            for sc in SCEN:
                k = (sc, m, tag, 'nominal', 'native')
                cells += [f"{fmt(mean(E, k, 'viol_any'))} / {fmt(mean(E, k, 'collision_atfault'))}", fmt(mean(E, k, 'mean_speed', 1)),
                          fmt(mean(E, k, 'av_hardbrake', 1)), fmt(mean(E, k, 'av_jerk', 1), '{:.2f}')]
            lines.append(f"{m.replace('_', '-') if tag == '' else ''} & {tn} & " + ' & '.join(cells) + '\\\\')
    lines.append('\\bottomrule\\end{tabular}}\\end{table*}')
    write('comfort', lines)
