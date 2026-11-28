#!/usr/bin/env python
"""Corpus statistics (sizes, formulas, seen/unseen test partitions, lengths).
  python nl2spec/corpus_stats.py --data <path>/nl2ltl/datasets"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, load_split, try_parse, atoms

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', default='paper/tables/corpus_stats.tex')
a = p.parse_args()
rows = []
for sc in SCENARIOS:
    d = load_split(a.data, sc)
    tr, va, te = d['train'], d.get('val', []), d['test']
    forms = {r['canonical'] for r in tr + va + te}
    seen = sum(r['split'] == 'seen' for r in te); unseen = len(te) - seen
    unseen_f = len({r['canonical'] for r in te if r['split'] != 'seen'})
    unseen_p = sum(r['split'] == 'unseen_prop' for r in te)
    nl_len = np.mean([len(r['natural'].split()) for r in tr])
    f_len = np.mean([len(r['canonical'].split()) for r in tr])
    props = set().union(*[atoms(try_parse(f)) for f in forms if try_parse(f) is not None])
    rows.append((sc.replace('adas-', '').replace('-medium', ''), len(tr), len(va), seen, f'{unseen} ({unseen_p})', unseen_f,
                 len(forms), len(props), nl_len, f_len))
    print(rows[-1])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
with open(a.out, 'w') as f:
    f.write('\\begin{table}[t]\\centering\\caption{NL$\\to$LTL corpus statistics. Test pairs are split into '
            'paraphrases of formulas seen in training and pairs whose formula never occurs in training.}'
            '\\label{tab:corpus}\\footnotesize\\setlength{\\tabcolsep}{3pt}\\resizebox{\\columnwidth}{!}{'
            '\\begin{tabular}{lrrrrrrrrr}\\toprule Scenario & Train & Val & Test$_\\text{seen}$ & Test$_\\text{unseen}$ (new prop.) & '
            '\\#unseen $\\varphi$ & \\#$\\varphi$ & $|AP|$ & NL len & $\\varphi$ len\\\\\\midrule\n')
    for r in rows:
        f.write(f'{r[0]} & {r[1]} & {r[2]} & {r[3]} & {r[4]} & {r[5]} & {r[6]} & {r[7]} & {r[8]:.1f} & {r[9]:.1f}\\\\\n')
    f.write('\\bottomrule\\end{tabular}}\\end{table}\n')
print('wrote', a.out)
