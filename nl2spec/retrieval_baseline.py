#!/usr/bin/env python
"""Template-retrieval baseline (requested by Reviewer 3): TF-IDF nearest
neighbour over training sentences, output the neighbour's formula.  By
construction it can only produce formulas seen in training, so it isolates
paraphrase recognition from generalisation to unseen formulas.

  python nl2spec/retrieval_baseline.py --data <datasets> --out nl2spec/out/retrieval
"""
import argparse, json, os, sys
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import SCENARIOS, load_split


class Retriever:
    def __init__(self, rows):
        self.vec = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5), sublinear_tf=True)
        self.X = normalize(self.vec.fit_transform([r['natural'] for r in rows]))
        self.y = [r['canonical'] for r in rows]

    def predict(self, sentences):
        Q = normalize(self.vec.transform(sentences))
        sims = (Q @ self.X.T).toarray()
        return [self.y[i] for i in sims.argmax(1)]


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', default='nl2spec/out/retrieval')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for sc in SCENARIOS:
        d = load_split(a.data, sc)
        r = Retriever(d['train'] + d.get('val', []))
        preds = r.predict([x['natural'] for x in d['test']])
        with open(os.path.join(a.out, f'{sc}.jsonl'), 'w') as f:
            for x, pr in zip(d['test'], preds):
                f.write(json.dumps({'natural': x['natural'], 'gold': x['canonical'], 'pred': pr}) + '\n')
        print('wrote', sc)
