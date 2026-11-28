#!/usr/bin/env python
"""Fine-tune BART on NL->canonical LTL with grammar-constrained decoding.

Every formula token (operator, proposition, number) is added to the tokenizer
as one token, so the incremental grammar (nl2spec/grammar.py) can mask the
decoder exactly.  ``--no_constraint`` gives the unconstrained ablation.

  python nl2spec/train_bart.py --data <datasets> --out nl2spec/out/bart_canonical
  python nl2spec/train_bart.py --data <datasets> --out nl2spec/out/bart_free --no_constraint
Also writes <out>/tsd_specs.json (translations of the official TSD sentences)
for the end-to-end experiment when --with_tsd is given.
"""
import argparse, json, os, random, sys
import numpy as np
import torch
from transformers import AddedToken, AutoTokenizer, BartForConditionalGeneration, get_linear_schedule_with_warmup
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, load_jsonl, load_split, whitelist
from grammar import EOS, Grammar

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--model', default='facebook/bart-base')
p.add_argument('--epochs', type=int, default=15)
p.add_argument('--bs', type=int, default=32)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--beams', type=int, default=4)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--no_constraint', action='store_true')
p.add_argument('--with_tsd', action='store_true', help='add the multi-agent TSD corpus (gen_ma_corpus.py)')
p.add_argument('--predict_only', action='store_true', help='load <out>/model and only regenerate predictions')
a = p.parse_args()
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
os.makedirs(a.out, exist_ok=True)

splits = {sc: load_split(a.data, sc) for sc in SCENARIOS}
train = [dict(r, scen=sc) for sc in SCENARIOS for r in splits[sc]['train']]
val = [dict(r, scen=sc) for sc in SCENARIOS for r in splits[sc].get('val', [])]
tsd_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'tsd_corpus')
if a.with_tsd:
    train += [dict(r, scen='tsd') for r in load_jsonl(os.path.join(tsd_dir, 'train.jsonl'))]
from grammar import ARITH, BINARY, CMP, UNARY, bounded_ops
_OPS = set(UNARY) | set(BINARY) | set(CMP) | set(ARITH) | set(bounded_ops())


def ident_tokens(rows):
    # identifier tokens as they appear in canonical strings (e.g. 'TG', 'MTG', not the fused atom 'TG<MTG')
    out = set()
    for r in rows:
        for t in r['canonical'].split():
            if t not in _OPS and not t.replace('.', '', 1).isdigit():
                out.add(t)
    return out


from common import scenario_vocab
# decoder whitelist = the scenario's proposition vocabulary from its TSD (known a priori), not only propositions seen in training
wl = {sc: scenario_vocab(a.data, sc) | ident_tokens(splits[sc]['train'] + splits[sc].get('val', [])) for sc in SCENARIOS}
if a.with_tsd:
    wl['tsd'] = ident_tokens(load_jsonl(os.path.join(tsd_dir, 'train.jsonl')))
all_props = set().union(*wl.values())
numbers = sorted({t for r in train for t in r['canonical'].split() if t.replace('.', '', 1).isdigit()})
grammar_all = Grammar(all_props, numbers)

src = os.path.join(a.out, 'model') if a.predict_only else a.model
tok = AutoTokenizer.from_pretrained(src)
ftoks = grammar_all.vocab()
vocab0 = tok.get_vocab()
tok.add_tokens([AddedToken(t, single_word=True) for t in ftoks if t not in vocab0])
tid = {t: tok.convert_tokens_to_ids(t) for t in ftoks}
id2t = {v: k for k, v in tid.items()}
model = BartForConditionalGeneration.from_pretrained(src).to(dev)
model.resize_token_embeddings(len(tok))
model.generation_config.forced_bos_token_id = None
model.config.forced_bos_token_id = None
for _cfg in (model.generation_config, model.config):
    _cfg.no_repeat_ngram_size = 0
    _cfg.early_stopping = False
    _cfg.length_penalty = 1.0
    _cfg.min_length = 0


def encode_target(canon):
    return [tid[t] for t in canon.split()] + [tok.eos_token_id]


def batches(rows, bs, shuffle):
    idx = list(range(len(rows)))
    if shuffle:
        random.shuffle(idx)
    for s in range(0, len(idx), bs):
        yield [rows[i] for i in idx[s:s + bs]]


opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
steps = a.epochs * (len(train) + a.bs - 1) // a.bs
sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)


def generate(rows, scen_of):
    model.eval()
    out = []
    for b in batches(rows, 64, False):
        enc = tok([r['natural'] for r in b], return_tensors='pt', padding=True, truncation=True, max_length=96).to(dev)
        grams = [Grammar(wl[scen_of(r)], numbers) for r in b]
        beams = a.beams

        def allowed_fn(batch_id, input_ids):
            g = grams[batch_id // beams]
            prefix = [id2t[i] for i in input_ids.tolist() if i in id2t]
            nxt = g.allowed(prefix)
            ids = [tid[t] for t in nxt if t in tid]
            if EOS in nxt:
                ids.append(tok.eos_token_id)
            return ids or [tok.eos_token_id]
        with torch.no_grad():
            gen = model.generate(**enc, num_beams=beams, max_new_tokens=48, no_repeat_ngram_size=0,
                                 prefix_allowed_tokens_fn=None if a.no_constraint else allowed_fn)
        for r, g in zip(b, gen.tolist()):
            toks = []
            for i in g:
                if i in id2t:
                    toks.append(id2t[i])
                elif i == tok.eos_token_id and toks:
                    break
            out.append(' '.join(toks))
    model.train()
    return out


best, best_state = -1, None
for ep in range(0 if a.predict_only else a.epochs):
    model.train()
    tot = 0
    for b in batches(train, a.bs, True):
        enc = tok([r['natural'] for r in b], return_tensors='pt', padding=True, truncation=True, max_length=96).to(dev)
        tg = [encode_target(r['canonical']) for r in b]
        L = max(map(len, tg))
        labels = torch.full((len(b), L), -100, dtype=torch.long)
        for i, t in enumerate(tg):
            labels[i, :len(t)] = torch.tensor(t)
        loss = model(**enc, labels=labels.to(dev)).loss
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); tot += loss.item()
    vs = val[:400]
    preds = generate(vs, lambda r: r['scen'])
    acc = np.mean([' '.join(p.split()) == r['canonical'] for p, r in zip(preds, vs)])
    print(f'epoch {ep} loss {tot:.2f} val_em {acc:.3f}', flush=True)
    if acc >= best:
        best = acc
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
if not a.predict_only:
    model.load_state_dict(best_state)
    model.save_pretrained(os.path.join(a.out, 'model')); tok.save_pretrained(os.path.join(a.out, 'model'))
for sc in SCENARIOS:
    te = splits[sc]['test']
    preds = generate(te, lambda r, sc=sc: sc)
    with open(os.path.join(a.out, f'{sc}.jsonl'), 'w') as f:
        for r, pr in zip(te, preds):
            f.write(json.dumps({'natural': r['natural'], 'gold': r['canonical'], 'pred': pr}) + '\n')
    print('wrote', sc)
if a.with_tsd:
    te = load_jsonl(os.path.join(tsd_dir, 'test.jsonl'))
    preds = generate(te, lambda r: 'tsd')
    json.dump({r['req']: pr for r, pr in zip(te, preds)}, open(os.path.join(a.out, 'tsd_specs.json'), 'w'), indent=1)
    print('TSD translations:', {r['req']: (pr, pr == r['canonical']) for r, pr in zip(te, preds)})
