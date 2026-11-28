#!/usr/bin/env python
"""Aggregate results/eval/*.json into LaTeX tables (paper/tables/) and a CSV.
Values: mean over seeds with 95% hierarchical-bootstrap CI.  Nothing is typed
by hand - every number in the results section comes from this script."""
import argparse, glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.eval.stats import hier_bootstrap_ci, seed_means, welch
from specmarl.rl.methods import ABLATIONS, MAIN_METHODS
from specmarl.logic.spec_library import TSD

p = argparse.ArgumentParser()
p.add_argument('--eval', default='results/eval')
p.add_argument('--out', default='paper/tables')
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)

# data[(scen, method, tag, variant, deploy)][metric] = list over seeds of per-episode lists
data = defaultdict(lambda: defaultdict(list))
for f in glob.glob(os.path.join(a.eval, '*.json')):
    d = json.load(open(f))
    key = (d['scenario'], d['method'], d.get('tag', ''), d['variant'], d.get('deploy', 'native'))
    for m, v in d['episodes'].items():
        data[key][m].append(v)

PRETTY = {'idm_mobil': 'IDM/MOBIL', 'idm_mobil_shield': 'IDM/MOBIL + shield', 'ippo': 'IPPO', 'mappo': 'MAPPO',
          'mappo_rs': 'MAPPO + RS', 'mappo_as': 'MAPPO + AS', 'mappo_rs_as': 'MAPPO + RS + AS',
          'mappo_lag': 'MAPPO-Lag', 'mappo_shield': 'MAPPO + shield', 'specmarl': '\\textbf{SpecMARL (ours)}',
          'specmarl_noshield': '\\quad w/o shield', 'specmarl_indep': '\\quad independent shields',
          'specmarl_noshape': '\\quad w/o DFA shaping', 'specmarl_noas': '\\quad w/o automaton obs.',
          'specmarl_nolag': '\\quad w/o Lagrangian', 'specmarl_ippo': '\\quad decentralised critic',
          'specmarl_nodistill': '\\quad w/o shield distillation', 'llm_driver': 'LLM driver',
          'llm_driver_shield': 'LLM driver + shield'}
SCEN = {'highway': 'Highway', 'merge': 'Merge', 'stopgo': 'Stop\\&go'}


def cell(key, metric, scale=100.0, fmt='{:.1f}'):
    if key not in data or metric not in data[key]:
        return '--'
    m, lo, hi = hier_bootstrap_ci(data[key][metric], n_boot=2000)
    return fmt.format(m * scale) + ' {\\scriptsize[' + fmt.format(lo * scale) + ', ' + fmt.format(hi * scale) + ']}'


def write(name, s):
    open(os.path.join(a.out, name + '.tex'), 'w').write(s)
    print('wrote', name)


cols = [('collision', 'Coll.', 100, '{:.1f}'), ('collision_atfault', 'At-fault', 100, '{:.1f}'),
        ('viol_any', 'Viol.', 100, '{:.1f}'), ('mean_speed', 'Speed', 1, '{:.1f}'), ('return', 'Return', 1, '{:.1f}')]


def method_table(name, methods, caption, label, variant='nominal'):
    s = ['\\begin{table*}[t]\\centering\\caption{' + caption + '}\\label{' + label + '}',
         '\\footnotesize\\setlength{\\tabcolsep}{3pt}\\resizebox{\\textwidth}{!}{%',
         '\\begin{tabular}{l' + 'c' * (len(cols) * 3) + '}\\toprule']
    nc = len(cols)
    s.append(' & ' + ' & '.join('\\multicolumn{%d}{c}{' % nc + SCEN[sc] + '}' for sc in SCEN) + '\\\\')
    s.append(''.join('\\cmidrule(lr){%d-%d}' % (2 + k * nc, 1 + (k + 1) * nc) for k in range(3)))
    s.append('Method & ' + ' & '.join([c[1] for c in cols] * 3) + '\\\\\\midrule')
    for m in methods:
        row = [PRETTY.get(m, m)]
        for sc in SCEN:
            key = (sc, m, '', variant, 'native')
            row += [cell(key, c[0], c[2], c[3]) for c in cols]
        s.append(' & '.join(row) + '\\\\')
    s.append('\\bottomrule\\end{tabular}}\\end{table*}')
    write(name, '\n'.join(s))


method_table('main_results', MAIN_METHODS + [m for m in ['llm_driver', 'llm_driver_shield'] if any(k[1] == m for k in data)],
             'Held-out evaluation (nominal traffic, 5 training seeds $\\times$ 200 episodes, mean [95\\% CI]). '
             'Coll.: \\% episodes with any AV collision; At-fault: \\% episodes with a collision caused by an AV '
             '(lane changer or rear vehicle); Viol.: \\% episodes with any reference-TSD violation; Speed in m/s; '
             'Return: common task reward for all methods.', 'tab:main')
method_table('ablation_results', ABLATIONS, 'Ablation of SpecMARL components (nominal traffic).', 'tab:ablation')

# per-rule violation table (which traffic rules are violated)
reqs = [r.id for r in TSD]
s = ['\\begin{table*}[t]\\centering\\caption{Episodes (\\%) violating each requirement of the TSD '
     '(nominal traffic). Rule sources are listed in Table~\\ref{tab:tsd}.}\\label{tab:perrule}',
     '\\footnotesize\\resizebox{\\textwidth}{!}{\\begin{tabular}{ll' + 'c' * len(reqs) + '}\\toprule',
     'Scenario & Method & ' + ' & '.join(reqs) + '\\\\\\midrule']
for sc in SCEN:
    for m in ['idm_mobil', 'mappo', 'mappo_rs_as', 'mappo_lag', 'mappo_shield', 'specmarl']:
        key = (sc, m, '', 'nominal', 'native')
        s.append(SCEN[sc] + ' & ' + PRETTY[m] + ' & ' + ' & '.join(
            cell(key, f'viol_{r}', 100, '{:.1f}') if key in data and f'viol_{r}' in data[key] else 'n/a' for r in reqs) + '\\\\')
    s.append('\\midrule')
s[-1] = '\\bottomrule\\end{tabular}}\\end{table*}'
write('per_rule', '\n'.join(s))

# robustness across traffic variants
s = ['\\begin{table}[t]\\centering\\caption{Robustness to unseen traffic (collision / violation \\%).}\\label{tab:robust}',
     '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llccc}\\toprule',
     'Scen. & Method & Nominal & Dense & Aggressive\\\\\\midrule']
for sc in SCEN:
    for m in ['mappo', 'mappo_lag', 'mappo_shield', 'specmarl']:
        row = [SCEN[sc], PRETTY[m]]
        for var in ['nominal', 'dense', 'aggressive']:
            k = (sc, m, '', var, 'native')
            if k in data:
                c = np.mean(seed_means(data[k]['collision'])) * 100
                v = np.mean(seed_means(data[k]['viol_any'])) * 100
                row.append(f'{c:.1f} / {v:.1f}')
            else:
                row.append('--')
        s.append(' & '.join(row) + '\\\\')
s.append('\\bottomrule\\end{tabular}}\\end{table}')
write('robustness', '\n'.join(s))

# what did the policy learn? shield removed at deployment
s = ['\\begin{table}[t]\\centering\\caption{Shield-trained policies deployed with and without the shield '
     '(violation \\% / collision \\%).}\\label{tab:deploy}',
     '\\footnotesize\\begin{tabular}{llcc}\\toprule Scen. & Method & With shield & Shield removed\\\\\\midrule']
for sc in SCEN:
    for m in ['mappo_shield', 'specmarl_nodistill', 'specmarl']:
        row = [SCEN[sc], PRETTY[m]]
        for dep in ['native', 'noshield']:
            k = (sc, m, '', 'nominal', dep)
            if k in data:
                row.append(f"{np.mean(seed_means(data[k]['viol_any']))*100:.1f} / {np.mean(seed_means(data[k]['collision']))*100:.1f}")
            else:
                row.append('--')
        s.append(' & '.join(row) + '\\\\')
s.append('\\bottomrule\\end{tabular}\\end{table}')
write('deploy', '\n'.join(s))

# end-to-end: specification source used by the controller
tags = [''] + sorted({k[2] for k in data if k[1] == 'specmarl' and (k[2] in ('bart', 'retrieval') or k[2].startswith('mut_'))})
s = ['\\begin{table}[t]\\centering\\caption{End-to-end study: SpecMARL controlled by specifications from different '
     'sources; violations are measured against the reference TSD.}\\label{tab:e2e}',
     '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{llcccc}\\toprule Scen. & Spec. source & Viol. (\\%) & Coll. (\\%) & At-fault (\\%) & Speed\\\\\\midrule']
for sc in SCEN:
    for t in tags:
        k = (sc, 'specmarl', t, 'nominal', 'native')
        if k not in data:
            continue
        s.append(f"{SCEN[sc]} & {(t or 'reference').replace('_', '-')} & " + ' & '.join(
            cell(k, m, sc_, f) for m, sc_, f in [('viol_any', 100, '{:.1f}'), ('collision', 100, '{:.1f}'),
                                                 ('collision_atfault', 100, '{:.1f}'), ('mean_speed', 1, '{:.1f}')]) + '\\\\')
s.append('\\bottomrule\\end{tabular}}\\end{table}')
write('e2e', '\n'.join(s))

# significance: SpecMARL vs each baseline on viol_any and collision (Welch on seed means)
rows = []
for sc in SCEN:
    ref = (sc, 'specmarl', '', 'nominal', 'native')
    if ref not in data:
        continue
    for m in MAIN_METHODS:
        k = (sc, m, '', 'nominal', 'native')
        if m == 'specmarl' or k not in data:
            continue
        rows.append(f"{SCEN[sc]} & {PRETTY[m]} & {welch(seed_means(data[ref]['viol_any']), seed_means(data[k]['viol_any'])):.3g}"
                    f" & {welch(seed_means(data[ref]['collision']), seed_means(data[k]['collision'])):.3g}\\\\")
write('significance', '\\begin{table}[t]\\centering\\caption{Welch $t$-test $p$-values (seed means) of SpecMARL vs. baselines.}'
      '\\label{tab:sig}\\footnotesize\\begin{tabular}{llcc}\\toprule Scen. & Baseline & $p$(viol.) & $p$(coll.)\\\\\\midrule\n'
      + '\n'.join(rows) + '\n\\bottomrule\\end{tabular}\\end{table}')

# flat CSV for the authors
import csv
with open(os.path.join(a.out, 'all_results.csv'), 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['scenario', 'method', 'tag', 'variant', 'deploy', 'metric', 'mean', 'ci_lo', 'ci_hi', 'n_seeds'])
    for k, ms in sorted(data.items()):
        for m, v in ms.items():
            mu, lo, hi = hier_bootstrap_ci(v, n_boot=1000)
            w.writerow(list(k) + [m, mu, lo, hi, len(v)])
