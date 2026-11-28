#!/usr/bin/env python
"""Zero-/few-shot LLM translation with *matched* output constraints
(Reviewer 3): the LLM receives the same proposition whitelist and grammar
description the fine-tuned model is constrained to, k retrieved training
examples, and its output is accepted only if it parses and is whitelist-
compliant (up to n sampled candidates, first valid one is kept).

  python nl2spec/llm_translate.py --data <datasets> --model Qwen/Qwen2.5-7B-Instruct --shots 8 \
       --out nl2spec/out/llm_qwen7b_8shot
"""
import argparse, json, os, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, atoms, load_split, try_parse, whitelist
from retrieval_baseline import Retriever

GRAMMAR = ("Output a single LTL formula in PREFIX notation, tokens separated by spaces. Operators: "
           "G (always), F (eventually), X (next), F[k] (within k steps), ! (not), & (and), | (or), U (until). "
           "Binary operators precede their two operands, e.g. 'G | ! A B' means always (not A or B). "
           "Comparisons are written infix inside an atom, e.g. 'TG < MTG'. Use only the listed propositions.")

p = argparse.ArgumentParser()
p.add_argument('--data', required=True)
p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
p.add_argument('--shots', type=int, default=8)
p.add_argument('--candidates', type=int, default=5)
p.add_argument('--out', required=True)
a = p.parse_args()
tok = AutoTokenizer.from_pretrained(a.model); tok.padding_side = 'left'
model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map='auto')
os.makedirs(a.out, exist_ok=True)
for sc in SCENARIOS:
    d = load_split(a.data, sc)
    pool = d['train'] + d.get('val', [])
    wl = whitelist(pool)
    ret = Retriever(pool)
    rows = d['test']
    with open(os.path.join(a.out, f'{sc}.jsonl'), 'w') as f:
        for r in rows:
            # k nearest examples (same information a retrieval-augmented system gets)
            Q = ret.vec.transform([r['natural']]); sims = (Q @ ret.X.T).toarray()[0]
            ex = [pool[i] for i in sims.argsort()[::-1][:a.shots]]
            shots = '\n'.join(f"Sentence: {e['natural']}\nFormula: {e['canonical']}" for e in ex)
            prompt = (f"{GRAMMAR}\nPropositions: {', '.join(sorted(wl))}\n\n{shots}\n\nSentence: {r['natural']}\nFormula:")
            msg = tok.apply_chat_template([{'role': 'user', 'content': prompt}], tokenize=False, add_generation_prompt=True)
            enc = tok([msg], return_tensors='pt').to(model.device)
            pred = ''
            with torch.no_grad():
                outs = model.generate(**enc, max_new_tokens=48, do_sample=a.candidates > 1, temperature=0.7,
                                      num_return_sequences=a.candidates)
            for o in tok.batch_decode(outs[:, enc['input_ids'].shape[1]:], skip_special_tokens=True):
                cand = o.strip().split('\n')[0].replace('Formula:', '').strip()
                fm = try_parse(cand)
                if fm is not None and atoms(fm) <= wl:
                    pred = cand; break
                pred = pred or cand
            f.write(json.dumps({'natural': r['natural'], 'gold': r['canonical'], 'pred': pred}) + '\n')
    print('done', sc, flush=True)
