#!/usr/bin/env python
"""Table for the closed-loop SUMO transfer experiment."""
import glob, json, os, re
import numpy as np
rows = {}
for f in glob.glob('results/sumo/*.json'):
    d = json.load(open(f))
    name = 'SUMO-native (Krauss/LC2013)' if d['native'] else re.sub(r'_s\d+$', '', os.path.basename(f)[:-5]).replace('highway_', '')
    eps = d['episodes']
    rows.setdefault(name, []).append({k: np.mean([e[k] for e in eps]) for k in eps[0]})
lines = ['\\begin{table}[t]\\centering\\caption{Closed-loop transfer to SUMO: policies trained in the in-house simulator '
         'drive the AVs in SUMO among Krauss/LC2013 traffic (lane-drop network, 30 episodes per seed).}\\label{tab:sumo}',
         '\\footnotesize\\begin{tabular}{lccc}\\toprule Controller & Coll. (\\%) & Viol. (\\%) & Speed (m/s)\\\\\\midrule']
for name, rs in sorted(rows.items()):
    m = lambda k: np.mean([r[k] for r in rs])
    lines.append(f"{name.replace('_', '-')} & {100*m('collision'):.1f} & {100*m('viol_any'):.1f} & {m('mean_speed'):.1f}\\\\")
lines.append('\\bottomrule\\end{tabular}\\end{table}')
os.makedirs('paper/tables', exist_ok=True)
open('paper/tables/sumo.tex', 'w').write('\n'.join(lines))
print('\n'.join(lines))
