"""MAPPO / IPPO with optional PPO-Lagrangian, DFA potential shaping,
automaton-augmented observations and a (coordinated) specification shield.

Parameter sharing across agents; centralised critic over the global product
state (all agents' observations incl. automaton features + alive mask + agent
id); one reward head and one cost head per requirement.  Actions are sampled
from the policy restricted to the shield's allowed set, and the PPO ratio uses
the *masked* distribution, so the update is on-policy w.r.t. what is executed.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..envs.highway_ma import N_ACTIONS, make_scenario
from ..envs.spec_env import SpecEnv
from ..shield.shield import shielded_select
from .methods import METHODS, Method


@dataclass
class TrainConfig:
    scenario: str = 'highway'
    method: str = 'specmarl'
    seed: int = 0
    n_envs: int = 32
    iterations: int = 500
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 5
    minibatches: int = 4
    lr_actor: float = 3e-4
    lr_critic: float = 5e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    hidden: int = 256
    lag_lr: float = 0.05
    lag_budget: float = 0.02         # tolerated violations per agent-episode per requirement
    lag_max: float = 20.0
    overrides: Optional[Dict[str, str]] = None   # translated formulas (end-to-end study)
    out_dir: str = 'runs'
    tag: str = ''
    device: str = 'auto'
    scenario_kwargs: Dict = field(default_factory=dict)
    distill: Optional[float] = None           # override the method's distillation weight (sensitivity study)

    @property
    def run_name(self):
        t = f'_{self.tag}' if self.tag else ''
        return f'{self.scenario}_{self.method}{t}_s{self.seed}'


def mlp(i, h, o, n=2):
    layers, d = [], i
    for _ in range(n):
        layers += [nn.Linear(d, h), nn.Tanh()]
        d = h
    layers.append(nn.Linear(d, o))
    return nn.Sequential(*layers)


class Actor(nn.Module):
    def __init__(self, obs_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, hidden, N_ACTIONS)
        nn.init.orthogonal_(self.net[-1].weight, 0.01)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs):
        return self.net(obs)


class Critic(nn.Module):
    def __init__(self, in_dim, hidden, n_heads):
        super().__init__()
        self.net = mlp(in_dim, hidden, n_heads)

    def forward(self, x):
        return self.net(x)


def masked_logp_ent(logits, mask, actions):
    logits = logits.masked_fill(~mask, -1e9)
    logp_all = F.log_softmax(logits, -1)
    logp = logp_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    p = logp_all.exp()
    ent = -(p * logp_all.masked_fill(~mask, 0.0)).sum(-1)
    return logp, ent


class Agent:
    """Policy + critic wrapper used for training and evaluation."""

    def __init__(self, obs_dim, gdim, n_agents, n_costs, method: Method, hidden=256, device='cpu'):
        self.method = method
        self.N = n_agents
        self.K = n_costs
        self.device = device
        self.actor = Actor(obs_dim, hidden).to(device)
        cin = (gdim + n_agents) if method.central_critic else obs_dim
        self.critic = Critic(cin, hidden, 1 + n_costs).to(device)

    def critic_input(self, obs_t, gs_t):
        if not self.method.central_critic:
            return obs_t
        B = obs_t.shape[0]
        eye = torch.eye(self.N, device=obs_t.device).unsqueeze(0).expand(B, -1, -1)
        g = gs_t.unsqueeze(1).expand(-1, self.N, -1)
        return torch.cat([g, eye], -1)

    @torch.no_grad()
    def act_probs(self, obs: np.ndarray) -> np.ndarray:
        o = torch.as_tensor(obs, device=self.device)
        return F.softmax(self.actor(o), -1).cpu().numpy().astype(np.float64)

    def state_dict(self):
        return {'actor': self.actor.state_dict(), 'critic': self.critic.state_dict()}

    def load_state_dict(self, d):
        self.actor.load_state_dict(d['actor'])
        if 'critic' in d:
            self.critic.load_state_dict(d['critic'])


def _device(cfg: TrainConfig):
    if cfg.device != 'auto':
        return cfg.device
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def gae(rew, val, last_val, alive_b, alive_a, gamma, lam):
    """rew/val/alive: [T,B,N]; last_val [B,N].  Death => no bootstrap;
    horizon truncation => bootstrap with V(s_T)."""
    T = rew.shape[0]
    adv = np.zeros_like(rew)
    nxt_adv = np.zeros_like(rew[0])
    for t in reversed(range(T)):
        nv = last_val if t == T - 1 else val[t + 1]
        cont = alive_a[t]
        delta = rew[t] + gamma * nv * cont - val[t]
        nxt_adv = delta + gamma * lam * cont * nxt_adv
        nxt_adv = nxt_adv * alive_b[t]
        adv[t] = nxt_adv
    return adv


def train(cfg: TrainConfig, log_fn=print):
    method = METHODS[cfg.method]
    if cfg.distill is not None:
        from dataclasses import replace as _replace
        method = _replace(method, distill=cfg.distill)
    assert not method.rule_based, 'rule-based methods are evaluated, not trained'
    dev = _device(cfg)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    scen = make_scenario(cfg.scenario, **(cfg.scenario_kwargs or {}))
    env = SpecEnv(scen, cfg.n_envs, seed=cfg.seed, use_aut_obs=method.aut_obs, overrides=cfg.overrides)
    obs, gs = env.reset(seed=cfg.seed * 100_003)
    req_ids = [r.id for r in env.ctrl.reqs]
    K = len(req_ids)
    agent = Agent(obs.shape[-1], gs.shape[-1], env.N, K, method, cfg.hidden, dev)
    opt_a = torch.optim.Adam(agent.actor.parameters(), lr=cfg.lr_actor, eps=1e-5)
    opt_c = torch.optim.Adam(agent.critic.parameters(), lr=cfg.lr_critic, eps=1e-5)
    lam = np.zeros(K, dtype=np.float32)
    run_dir = os.path.join(cfg.out_dir, cfg.run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.json'), 'w') as f:
        json.dump({'train': asdict(cfg), 'method': method.to_dict(), 'req_ids': req_ids,
                   'obs_dim': int(obs.shape[-1]), 'gdim': int(gs.shape[-1]),
                   'specs': env.ctrl.describe(), 'compile_errors': env.ctrl.compile_errors}, f, indent=1)
    logf = open(os.path.join(run_dir, 'train_log.jsonl'), 'w')
    T, B, N = scen.horizon, cfg.n_envs, env.N
    total_steps = 0
    t0 = time.time()
    for it in range(cfg.iterations):
        obs, gs = env.reset(seed=cfg.seed * 100_003 + it + 1)
        buf = {k: [] for k in ['obs', 'gs', 'act', 'mask', 'logp', 'val', 'rew', 'cost', 'ab', 'aa']}
        for t in range(T):
            o_t = torch.as_tensor(obs, device=dev)
            g_t = torch.as_tensor(gs, device=dev)
            with torch.no_grad():
                logits = agent.actor(o_t)
                probs = F.softmax(logits, -1).cpu().numpy().astype(np.float64)
                v = agent.critic(agent.critic_input(o_t, g_t)).cpu().numpy()
            acts, masks, _ = shielded_select(env, probs, method.shield, greedy=False, rng=rng)
            with torch.no_grad():
                lp, _ = masked_logp_ent(logits, torch.as_tensor(masks, device=dev),
                                        torch.as_tensor(acts, device=dev))
            nobs, ngs, r, done, info = env.step(acts)
            cost = np.stack([info['costs'][rid] for rid in req_ids], -1)        # [B,N,K]
            rew = r.copy()
            if method.shaping:
                rew += method.shaping * (cfg.gamma * info['phi1'] - info['phi0'])
            if method.penalty:
                rew -= method.penalty * cost.sum(-1)
            buf['obs'].append(obs); buf['gs'].append(gs); buf['act'].append(acts); buf['mask'].append(masks)
            buf['logp'].append(lp.cpu().numpy()); buf['val'].append(v); buf['rew'].append(rew)
            buf['cost'].append(cost); buf['ab'].append(info['alive_before']); buf['aa'].append(info['alive'])
            obs, gs = nobs, ngs
        ep_metrics = env.episode_metrics()
        with torch.no_grad():
            lv = agent.critic(agent.critic_input(torch.as_tensor(obs, device=dev),
                                                 torch.as_tensor(gs, device=dev))).cpu().numpy()
        val = np.stack(buf['val']).astype(np.float32)           # [T,B,N,1+K]
        rew = np.stack(buf['rew']).astype(np.float32)
        cost = np.stack(buf['cost']).astype(np.float32)          # [T,B,N,K]
        ab = np.stack(buf['ab']).astype(np.float32)
        aa = np.stack(buf['aa']).astype(np.float32)
        adv_r = gae(rew, val[..., 0], lv[..., 0], ab, aa, cfg.gamma, cfg.gae_lambda)
        ret_r = adv_r + val[..., 0]
        adv_c = np.stack([gae(cost[..., k], val[..., 1 + k], lv[..., 1 + k], ab, aa, cfg.gamma, cfg.gae_lambda)
                          for k in range(K)], -1) if K else np.zeros(rew.shape + (0,), np.float32)
        ret_c = adv_c + val[..., 1:]
        # ----- Lagrange multipliers (dual ascent on per-agent episode cost)
        ep_cost = (cost.sum(0).sum(1) / np.maximum(ab[0].sum(1, keepdims=True), 1)).mean(0)   # [K]
        if method.lagrangian:
            lam = np.clip(lam + cfg.lag_lr * (ep_cost - cfg.lag_budget), 0.0, cfg.lag_max)
            adv = (adv_r - (adv_c * lam).sum(-1)) / (1.0 + lam.sum())
        else:
            adv = adv_r
        # ----- flatten valid samples
        valid = ab.reshape(-1) > 0
        def flat(x, *tail):
            return np.asarray(x).reshape((-1,) + tail)[valid]
        D = obs.shape[-1]
        O = flat(np.stack(buf['obs']), D)
        G = np.repeat(np.stack(buf['gs'])[:, :, None, :], N, 2).reshape(-1, gs.shape[-1])[valid]
        AID = np.tile(np.arange(N), T * B)[valid]
        A = flat(np.stack(buf['act']))
        M = flat(np.stack(buf['mask']), N_ACTIONS)
        LP = flat(np.stack(buf['logp']))
        ADV = flat(adv)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        RET = np.concatenate([flat(ret_r)[:, None], flat(ret_c, K)], 1)
        n = len(A)
        to = lambda x, dt=torch.float32: torch.as_tensor(x, device=dev, dtype=dt)
        O_t, G_t, A_t, M_t = to(O), to(G), to(A, torch.long), to(M, torch.bool)
        LP_t, ADV_t, RET_t, AID_t = to(LP), to(ADV), to(RET), to(AID, torch.long)
        mb = max(n // cfg.minibatches, 1)
        stats = []
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=dev)
            for s in range(0, n, mb):
                idx = perm[s:s + mb]
                logits = agent.actor(O_t[idx])
                lp, ent = masked_logp_ent(logits, M_t[idx], A_t[idx])
                ratio = torch.exp(lp - LP_t[idx])
                a = ADV_t[idx]
                pl = -torch.min(ratio * a, torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * a).mean()
                loss_a = pl - cfg.ent_coef * ent.mean()
                if method.distill:
                    # shield distillation: maximise the policy's own probability mass on shield-allowed
                    # actions, so the policy itself learns the shield and stays safe if the shield is removed
                    lp_all = F.log_softmax(logits, -1)
                    mass = torch.logsumexp(lp_all.masked_fill(~M_t[idx], -1e9), -1)
                    loss_a = loss_a - method.distill * mass.mean()
                opt_a.zero_grad(); loss_a.backward()
                nn.utils.clip_grad_norm_(agent.actor.parameters(), cfg.max_grad_norm); opt_a.step()
                if method.central_critic:
                    cin = torch.cat([G_t[idx], F.one_hot(AID_t[idx], N).float()], -1)
                else:
                    cin = O_t[idx]
                vpred = agent.critic(cin)
                loss_v = cfg.vf_coef * F.mse_loss(vpred, RET_t[idx])
                opt_c.zero_grad(); loss_v.backward()
                nn.utils.clip_grad_norm_(agent.critic.parameters(), cfg.max_grad_norm); opt_c.step()
                stats.append((pl.item(), loss_v.item(), ent.mean().item(),
                              ((ratio - 1).abs() > cfg.clip).float().mean().item()))
        total_steps += int(ab.sum())
        st = np.mean(stats, 0)
        rec = {'iter': it, 'agent_steps': total_steps, 'time': time.time() - t0,
               'pi_loss': st[0], 'v_loss': st[1], 'entropy': st[2], 'clipfrac': st[3],
               'lambda': {rid: float(l) for rid, l in zip(req_ids, lam)},
               'ep_cost': {rid: float(c) for rid, c in zip(req_ids, ep_cost)}}
        rec.update({k: float(v.mean()) for k, v in ep_metrics.items()})
        logf.write(json.dumps(rec) + '\n'); logf.flush()
        if it % 10 == 0 or it == cfg.iterations - 1:
            log_fn(f"[{cfg.run_name}] it {it} steps {total_steps} ret {rec['return']:.2f} "
                   f"col {rec['collision']:.3f} viol {rec['viol_any']:.3f} speed {rec['mean_speed']:.1f} "
                   f"ent {st[2]:.2f} {time.time() - t0:.0f}s")
        if (it + 1) % 100 == 0 or it == cfg.iterations - 1:
            torch.save({'agent': agent.state_dict(), 'lambda': lam, 'iter': it},
                       os.path.join(run_dir, 'model.pt'))
    logf.close()
    return run_dir


# --------------------------------------------------------------------------- evaluation

def load_agent(run_dir: str, device='cpu'):
    cfgd = json.load(open(os.path.join(run_dir, 'config.json')))
    method = METHODS[cfgd['train']['method']]
    skw = cfgd['train'].get('scenario_kwargs') or {}
    agent = Agent(cfgd['obs_dim'], cfgd['gdim'], make_scenario(cfgd['train']['scenario'], **skw).n_agents,
                  len(cfgd['req_ids']), method, cfgd['train']['hidden'], device)
    ck = torch.load(os.path.join(run_dir, 'model.pt'), map_location=device, weights_only=False)
    agent.load_state_dict(ck['agent'])
    return agent, cfgd
