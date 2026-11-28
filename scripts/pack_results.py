#!/usr/bin/env python
"""Pack everything needed for the paper (no model weights) into results_pack.zip,
keeping the folder structure."""
import glob, os, zipfile
files = (glob.glob('paper/tables/*') + glob.glob('paper/figures/*') + glob.glob('results/**/*.json', recursive=True)
         + glob.glob('runs/*/train_log.jsonl') + glob.glob('runs/*/config.json') + glob.glob('nl2spec/out/spec_sources/*')
         + glob.glob('nl2spec/out/*/tsd_specs.json') + ['logs_run_all.txt'])
with zipfile.ZipFile('results_pack.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if os.path.isfile(f):
            z.write(f, f)
print(len(files), 'files ->', os.path.abspath('results_pack.zip'), round(os.path.getsize('results_pack.zip') / 1e6, 1), 'MB')
