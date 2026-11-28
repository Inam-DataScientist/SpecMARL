"""Shared helpers for the NL->LTL evaluation suite."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.logic.ltl import atoms, equivalent, try_parse  # noqa: E402

SCENARIOS = ['adas-lane-change-medium', 'adas-follow-medium', 'adas-overtake-medium', 'adas-park-medium']


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding='utf-8-sig') if l.strip()]


def load_split(data_root, name):
    d = os.path.join(data_root, name)
    out = {}
    for sp in ['train', 'val', 'test']:
        p = os.path.join(d, f'{sp}_seed.jsonl')
        if os.path.exists(p):
            out[sp] = load_jsonl(p)
    train_rows = out['train'] + out.get('val', [])
    train_f = {r['canonical'] for r in train_rows}
    train_ids = ident_tokens(train_rows)
    for r in out.get('test', []):
        if r['canonical'] in train_f:
            r['split'] = 'seen'
        elif ident_tokens([r]) <= train_ids:
            r['split'] = 'unseen_comp'      # new formula built only from propositions seen in training
        else:
            r['split'] = 'unseen_prop'      # formula uses propositions never seen in training
    return out


_OPS = {'!', 'G', 'F', 'X', '&', '|', 'U', 'R', '->', '<->', 'W', '<', '<=', '>', '>=', '==', '!=', '/', '*', '+', '-'}


def ident_tokens(rows):
    out = set()
    for r in rows:
        for t in r['canonical'].split():
            if t in _OPS or t.replace('.', '', 1).isdigit() or (t[:2] in ('F[', 'G[')):
                continue
            out.add(t)
    return out


def scenario_vocab(data_root, name):
    """Proposition identifiers of the scenario's TSD (canonical.json lists every formula of the scenario).
    This vocabulary is known a priori; formula structure is not."""
    import json as _j
    c = _j.load(open(os.path.join(data_root, name, 'canonical.json'), encoding='utf-8-sig'))
    forms = list(c) if isinstance(c, dict) else c
    return ident_tokens([{'canonical': f} for f in forms if isinstance(f, str)])


def whitelist(rows):
    s = set()
    for r in rows:
        f = try_parse(r['canonical'])
        if f is not None:
            s |= atoms(f)
    return s


def score(gold: str, pred: str, wl: set) -> dict:
    g = try_parse(gold)
    p = try_parse(pred)
    valid = p is not None
    pcr = valid and atoms(p) <= wl
    em = ' '.join(gold.split()) == ' '.join(pred.split())
    sem = False
    if valid and g is not None:
        try:
            sem = equivalent(g, p)
        except RuntimeError:
            sem = False
    return {'valid': float(valid), 'pcr': float(pcr), 'em': float(em), 'sem': float(sem)}
