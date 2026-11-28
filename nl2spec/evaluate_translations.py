#!/usr/bin/env python
"""Score translation systems on seen-formula vs unseen-formula test pairs.

Metrics: syntactic validity, proposition compliance (PCR, atoms within the
scenario whitelist), exact match (EM) and *semantic accuracy* (LTLf language
equivalence with the gold formula, decided exactly by the DFA product
construction in specmarl.logic.ltl.equivalent).  PCR alone does not imply
correctness - semantic accuracy is the primary metric.

Prediction files: <dir>/<scenario>.jsonl with fields natural, gold, pred.
  python nl2spec/evaluate_translations.py --data <datasets> \
      --systems retrieval=nl2spec/out/retrieval bart_canon=nl2spec/out/bart_canonical ...
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, load_jsonl, load_split, score, whitelist

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--systems', nargs='+', required=True, help='name=dir')
p.add_argument('--out', default='paper/tables/nl2ltl.tex')
p.add_argument('--json_out', default='results/nl2ltl_scores.json')
a = p.parse_args()

results = {}
for spec in a.systems:
    name, d = spec.split('=', 1)
    results[name] = {}
    for sc in SCENARIOS:
        f = os.path.join(d, f'{sc}.jsonl')
        if not os.path.exists(f):
            continue
        split = load_split(a.data, sc)
        wl = whitelist(split['train'] + split.get('val', []))
        gold_split = {r['natural']: r['split'] for r in split['test']}
        agg = {'seen': [], 'unseen_comp': [], 'unseen_prop': []}
        for r in load_jsonl(f):
            s = score(r['gold'], r['pred'], wl)
            agg[gold_split.get(r['natural'], 'seen')].append(s)
        results[name][sc] = {k: dict({m: float(np.mean([x[m] for x in v])) if v else float('nan')
                                      for m in ['valid', 'pcr', 'em', 'sem']}, n=len(v))
                             for k, v in agg.items()}
        print(name, sc, results[name][sc])

os.makedirs(os.path.dirname(a.json_out), exist_ok=True)
json.dump(results, open(a.json_out, 'w'), indent=1)
short = {s: s.replace('adas-', '').replace('-medium', '') for s in SCENARIOS}
GROUPS = [('seen', 'Seen'), ('unseen_comp', 'Unseen comp.'), ('unseen_prop', 'Unseen prop.')]
lines = ['\\begin{table*}[t]\\centering\\caption{NL$\\to$LTL semantic accuracy (\\%, exact LTLf equivalence with the reference) '
         'on paraphrases of seen formulas, on unseen formulas composed of seen propositions (Unseen comp.), and on unseen formulas '
         'that contain propositions absent from training (Unseen prop.); $n$ = number of test pairs. '
         'Exact match / validity in Supplementary results.}\\label{tab:nl2ltl}',
         '\\footnotesize\\setlength{\\tabcolsep}{3pt}\\begin{tabular}{l' + 'ccc' * len(SCENARIOS) + '}\\toprule',
         ' & ' + ' & '.join(f'\\multicolumn{{3}}{{c}}{{{short[s]}}}' for s in SCENARIOS) + '\\\\',
         ' & ' + ' & '.join('S & U-c & U-p' for _ in SCENARIOS) + '\\\\\\midrule']
any_rs = next(iter(results.values()), {})
lines.append('$n$ & ' + ' & '.join(str(any_rs.get(sc, {}).get(g, {}).get('n', 0)) for sc in SCENARIOS for g, _ in GROUPS) + '\\\\\\midrule')
for name, rs in results.items():
    row = [name.replace('_', '-')]
    for sc in SCENARIOS:
        for g, _ in GROUPS:
            v = rs.get(sc, {}).get(g)
            row.append('--' if not v or v['n'] == 0 else f"{100*v['sem']:.1f}")
    lines.append(' & '.join(row) + '\\\\')
lines.append('\\bottomrule\\end{tabular}\\end{table*}')
os.makedirs(os.path.dirname(a.out), exist_ok=True)
open(a.out, 'w').write('\n'.join(lines))
print('wrote', a.out)
