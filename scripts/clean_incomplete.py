import glob, json, os, shutil
done = bad = 0
for d in sorted(glob.glob('runs/*')):
    log, cfg = os.path.join(d, 'train_log.jsonl'), os.path.join(d, 'config.json')
    try:
        iters = json.load(open(cfg))['train']['iterations']
        last = json.loads(open(log).read().strip().splitlines()[-1])['iter']
        complete = last >= iters - 1 and os.path.exists(os.path.join(d, 'model.pt'))
    except Exception:
        complete = False
    if complete:
        done += 1
    else:
        bad += 1; shutil.rmtree(d)
print(f'complete runs kept: {done}, incomplete runs removed: {bad}')
