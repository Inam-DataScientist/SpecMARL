#!/usr/bin/env python
"""Pack trained checkpoints for a GitHub Release (run on the training server, from the repo root).

    python scripts/pack_release.py            # -> checkpoints.zip   (runs/*/model.pt + config.json + train_log.jsonl)
    python scripts/pack_release.py --bart     # -> bart_translator.zip (fine-tuned BART, optional)

GitHub limits a single release asset to 2 GB; the script splits into parts if needed.
"""
import argparse, glob, os, zipfile

p = argparse.ArgumentParser()
p.add_argument('--bart', action='store_true')
p.add_argument('--max_gb', type=float, default=1.9)
a = p.parse_args()

if a.bart:
    files = [f for f in glob.glob('nl2spec/out/bart_canonical/**/*', recursive=True) if os.path.isfile(f)]
    base = 'bart_translator'
else:
    files = [f for d in sorted(glob.glob('runs/*')) for f in
             (os.path.join(d, 'model.pt'), os.path.join(d, 'config.json'), os.path.join(d, 'train_log.jsonl'))
             if os.path.isfile(f)]
    base = 'checkpoints'

limit, part, size, z = a.max_gb * 1e9, 0, 0, None
def new_zip(k):
    name = f'{base}.zip' if k == 0 else f'{base}_part{k + 1}.zip'
    return zipfile.ZipFile(name, 'w', zipfile.ZIP_DEFLATED), name
z, name = new_zip(0)
for f in files:
    s = os.path.getsize(f)
    if size + s > limit and size > 0:
        z.close(); print('wrote', name); part += 1; size = 0; z, name = new_zip(part)
    z.write(f, f); size += s
z.close(); print('wrote', name, f'({len(files)} files)')
