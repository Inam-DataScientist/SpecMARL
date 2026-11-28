#!/usr/bin/env python
"""TSD table: requirement, NL text, reference formula, rule source, DFA size,
safety fragment, shieldability (computed, not typed)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.envs.spec_env import MonitorBank
from specmarl.logic.spec_library import TSD

rows = {}
for scen in ['highway', 'merge', 'stopgo']:
    for d in MonitorBank(scen, 4).describe():
        r = rows.setdefault(d['req'], {'states': set(), 'safety': True, 'shield': True, 'inst': 0})
        r['states'].add(d['n_states']); r['safety'] &= d['safety']
        r['shield'] &= (d['shield_I'] or d['shield_J'])
        r['inst'] = max(r['inst'], d['inst'] + 1)
esc = lambda s: s.replace('&', '\\&').replace('|', '$\\vee$').replace('!', '$\\neg$').replace('<', '$<$').replace('>', '$>$')
lines = ['\\begin{table*}[t]\\centering\\caption{Task specification document (TSD). Formulas are in canonical prefix form '
         'over abstract propositions; grounding instantiates them per direction / agent pair. $|Q|$: DFA states per instance; '
         'Shield: the safety game on the DFA is winnable by the responsible agent (computed).}\\label{tab:tsd}',
         '\\footnotesize\\begin{tabular}{p{0.5cm}p{6.2cm}p{4.2cm}ccp{3.4cm}}\\toprule',
         'ID & Requirement (NL) & Reference formula & $|Q|$ / inst. & Shield & Source\\\\\\midrule']
for r in TSD:
    x = rows[r.id]
    lines.append(f"{r.id} & {r.nl} & \\texttt{{{esc(r.formula)}}} & {'/'.join(map(str, sorted(x['states'])))} / {x['inst']} & "
                 f"{'yes' if x['shield'] else 'no (soft)'} & {esc(r.rule)}\\\\")
lines.append('\\bottomrule\\end{tabular}\\end{table*}')
os.makedirs('paper/tables', exist_ok=True)
open('paper/tables/tsd.tex', 'w').write('\n'.join(lines))
print('wrote paper/tables/tsd.tex')
