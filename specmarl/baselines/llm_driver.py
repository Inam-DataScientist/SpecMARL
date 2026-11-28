#!/usr/bin/env python
"""LLM-as-driver baseline (Reviewer 1): a local instruction-tuned LLM picks a
meta-action for every AV from a textual scene description, in the spirit of
DiLu / LanguageMPC-style zero-shot driving agents.  The traffic rules (TSD
sentences) are given in the prompt; optionally the specification shield is
applied on top (``--shield coordinated``).  Expensive: run on few episodes.

  python -m specmarl.baselines.llm_driver --scenario highway --model Qwen/Qwen2.5-7B-Instruct \
        --episodes 20 --out results/eval_llm/highway_llm.json
"""
import argparse, json, os, re
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..envs.highway_ma import ACTION_NAMES, LANE_W
from ..envs.spec_env import SpecEnv
from ..eval.evaluate import EVAL_SEED_OFFSET, scenario_for
from ..logic.spec_library import requirements_for
from ..rl.methods import Method
from ..shield.shield import shielded_select


def describe(env: SpecEnv, k: int) -> str:
    s, c = env.sim, env.cfg
    b = env._b
    lane = s.lane[b, k]
    lines = [f'You drive automated vehicle AV{k} on a {c.n_lanes}-lane road (lane 0 = rightmost'
             + (', lane -1 = on-ramp' if c.ramp else '') + f'). Speed limit {c.speed_limit:.0f} m/s.',
             f'Your lane: {lane}, speed {s.v[b, k]:.1f} m/s.' + (f' Ramp ends in {c.ramp_end - s.x[b, k]:.0f} m.' if lane == -1 else '')]
    dx = s.dx(s.x[b, k], s.x[b])
    near = [j for j in np.argsort(np.abs(dx)) if j != k and s.alive[b, j] and abs(dx[j]) < 60][:6]
    for j in near:
        rel = 'ahead' if dx[j] > 0 else 'behind'
        who = f'AV{j}' if j < env.N else 'car'
        lines.append(f'- {who} in lane {s.lane[b, j]}, {abs(dx[j]):.0f} m {rel}, speed {s.v[b, j]:.1f} m/s')
    lines.append('Traffic rules: ' + ' '.join(r.nl for r in requirements_for(c.name)))
    lines.append('Choose exactly one action from: ' + ', '.join(ACTION_NAMES) + '. Answer with the action name only.')
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--scenario', default='highway')
    p.add_argument('--model', default='Qwen/Qwen2.5-7B-Instruct')
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--n_envs', type=int, default=10)
    p.add_argument('--shield', default='none')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = 'left'
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, device_map='auto')
    cfg = scenario_for(a.scenario, 'nominal')
    env = SpecEnv(cfg, a.n_envs, seed=EVAL_SEED_OFFSET, use_aut_obs=False)
    per_ep = {}
    pat = re.compile('|'.join(sorted(ACTION_NAMES, key=len, reverse=True)))
    for rnd in range(int(np.ceil(a.episodes / a.n_envs))):
        env.reset(seed=EVAL_SEED_OFFSET + 7919 * rnd)
        for t in range(cfg.horizon):
            prompts, idx = [], []
            for b in range(env.B):
                env._b = b
                for k in range(env.N):
                    if env.sim.alive[b, k]:
                        msg = [{'role': 'user', 'content': describe(env, k)}]
                        prompts.append(tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
                        idx.append((b, k))
            scores = np.zeros((env.B, env.N, len(ACTION_NAMES)))
            scores[..., 0] = 1e-3
            if prompts:
                enc = tok(prompts, return_tensors='pt', padding=True).to(model.device)
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=8, do_sample=False)
                texts = tok.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)
                for (b, k), txt in zip(idx, texts):
                    m = pat.search(txt.upper().replace(' ', '_'))
                    scores[b, k, ACTION_NAMES.index(m.group(0)) if m else 0] = 1.0
            acts, _, _ = shielded_select(env, scores, a.shield, greedy=True)
            env.step(acts)
        for key, val in env.episode_metrics().items():
            per_ep.setdefault(key, []).extend(np.asarray(val, float).tolist())
        print(rnd, {k: float(np.mean(v)) for k, v in per_ep.items() if k in ('collision', 'viol_any', 'mean_speed')}, flush=True)
    os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
    name = 'llm_driver' + ('_shield' if a.shield != 'none' else '')
    json.dump({'scenario': a.scenario, 'method': name, 'seed': 0, 'variant': 'nominal', 'tag': '', 'deploy': 'native',
               'model': a.model, 'episodes': per_ep}, open(a.out, 'w'))


if __name__ == '__main__':
    main()
