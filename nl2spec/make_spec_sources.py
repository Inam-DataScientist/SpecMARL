#!/usr/bin/env python
"""Specification sources for the end-to-end study (Reviewer 3: "state whether
RL uses model-generated or manually verified formulas, compare both and
analyse how translation errors affect policy behaviour").

Writes override files {req_id: formula} into nl2spec/out/spec_sources/:
  retrieval.json         TF-IDF retrieval translation of the official TSD sentences
  mut_k{K}_r{R}.json     reference TSD with K requirements replaced by a
                         semantics-changing mutation (controlled error injection)
plus a report of which overrides are semantically equivalent to the reference.
BART translations come from train_bart.py --with_tsd (tsd_specs.json).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from specmarl.logic.ltl import equivalent, mutate, parse, to_str, try_parse
from specmarl.logic.spec_library import TSD
from common import SCENARIOS, load_jsonl, load_split
from retrieval_baseline import Retriever

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', default='nl2spec/out/spec_sources')
p.add_argument('--n_mut_sets', type=int, default=3)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
here = os.path.dirname(os.path.abspath(__file__))
tsd_train = load_jsonl(os.path.join(here, 'out', 'tsd_corpus', 'train.jsonl'))
rows = tsd_train + [r for sc in SCENARIOS for r in load_split(a.data, sc)['train']]
ret = Retriever(rows)
preds = ret.predict([r.nl for r in TSD])
retr = {r.id: pr for r, pr in zip(TSD, preds)}
json.dump(retr, open(os.path.join(a.out, 'retrieval.json'), 'w'), indent=1)

report = {}


def check(name, ov):
    rep = {}
    for r in TSD:
        f = try_parse(ov.get(r.id, r.formula))
        rep[r.id] = bool(f is not None and equivalent(f, parse(r.formula)))
    report[name] = rep


check('retrieval', retr)
rng = np.random.default_rng(0)
for k in (1, 2):
    for rep_i in range(a.n_mut_sets):
        chosen = rng.choice(len(TSD), k, replace=False)
        ov = {}
        for ci in chosen:
            r = TSD[ci]
            for _ in range(20):
                m = mutate(parse(r.formula), rng)
                if not equivalent(m, parse(r.formula)):
                    break
            ov[r.id] = to_str(m)
        name = f'mut_k{k}_r{rep_i}'
        json.dump(ov, open(os.path.join(a.out, name + '.json'), 'w'), indent=1)
        check(name, ov)
bart = os.path.join(here, 'out', 'bart_canonical', 'tsd_specs.json')
if os.path.exists(bart):
    check('bart', json.load(open(bart)))
json.dump(report, open(os.path.join(a.out, 'equivalence_report.json'), 'w'), indent=1)
print(json.dumps(report, indent=1))
