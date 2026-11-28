#!/usr/bin/env python
"""Error categories of wrong translations (Reviewer 6, round 2).

For every test pair whose prediction is not semantically equivalent to the gold
formula, assign the first matching category:
  invalid      - prediction does not parse
  atoms        - the set of propositions differs (missing / extra / wrong atom)
  temporal     - same propositions, different temporal operators (G/F/X/U/R/deadline set)
  deadline     - same operators but a different bounded deadline F[k]
  structure    - same propositions and operators, different Boolean structure / negation / nesting
  python nl2spec/error_analysis.py --data <datasets> --systems bart-constrained=nl2spec/out/bart_canonical ...
"""
import argparse, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, load_jsonl, load_split
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.logic.ltl import atoms, equivalent, try_parse


def temporal_ops(f, acc=None):
    acc = acc if acc is not None else Counter()
    op = f[0]
    if op in ('G', 'Fe', 'X', 'U', 'R'):
        acc[op] += 1
    if op in ('Fb', 'Gb'):
        acc[op] += 1
        acc[f'{op}{f[1]}'] += 1
    kids = []
    if op in ('and', 'or'):
        kids = list(f[1])
    elif op in ('X', 'G', 'Fe', 'not'):
        kids = [f[1]]
    elif op in ('U', 'R'):
        kids = [f[1], f[2]]
    elif op in ('Fb', 'Gb'):
        kids = [f[2]]
    for k in kids:
        temporal_ops(k, acc)
    return acc


def categorize(gold, pred):
    g, p = try_parse(gold), try_parse(pred)
    if p is None:
        return 'invalid'
    if equivalent(g, p):
        return None
    if atoms(g) != atoms(p):
        return 'atoms'
    tg, tp = temporal_ops(g), temporal_ops(p)
    strip = lambda c: Counter({k: v for k, v in c.items() if not k[-1].isdigit()})
    if strip(tg) != strip(tp):
        return 'temporal'
    if tg != tp:
        return 'deadline'
    return 'structure'


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--systems', nargs='+', required=True)
    ap.add_argument('--out', default='paper/tables/nl2ltl_errors.tex')
    a = ap.parse_args()
    CATS = ['invalid', 'atoms', 'temporal', 'deadline', 'structure']
    rows = []
    for spec in a.systems:
        name, d = spec.split('=', 1)
        cnt = {'unseen_comp': Counter(), 'unseen_prop': Counter()}
        for sc in SCENARIOS:
            f = os.path.join(d, f'{sc}.jsonl')
            if not os.path.exists(f):
                continue
            split = {r['natural']: r['split'] for r in load_split(a.data, sc)['test']}
            for r in load_jsonl(f):
                sp = split.get(r['natural'], 'seen')
                if sp == 'seen':
                    continue
                c = categorize(r['gold'], r['pred'])
                cnt[sp][c or 'correct'] += 1
        for sp in cnt:
            rows.append((name, sp, cnt[sp]))
            print(name, sp, dict(cnt[sp]))
    lines = ['\\begin{table}[t]\\centering\\caption{Error categories of NL$\\to$LTL translations on unseen formulas '
             '(number of test pairs).}\\label{tab:nlerr}',
             '\\footnotesize\\resizebox{\\columnwidth}{!}{\\begin{tabular}{ll' + 'c' * (len(CATS) + 1) + '}\\toprule',
             'System & Split & correct & ' + ' & '.join(CATS) + '\\\\\\midrule']
    for name, sp, c in rows:
        lines.append(f"{name} & {sp.replace('_', '-')} & {c['correct']} & " + ' & '.join(str(c[k]) for k in CATS) + '\\\\')
    lines.append('\\bottomrule\\end{tabular}}\\end{table}')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    open(a.out, 'w').write('\n'.join(lines))
    print('wrote', a.out)
