"""Priority-ordered, communication-based specification shield.

For every grounded instance the safety game on its DFA is solved offline
(``winning_region``).  At run time the agents decide sequentially in a
priority order and broadcast their committed action (one V2V message per
agent and step).  Agent k may only choose actions a such that, for every
instance it is *responsible* for, the successor automaton state under the
letter (L(s_t), a, committed actions of higher-priority agents) stays in the
winning region.  Responsibility for a pair instance lies with the
lowest-priority role whose action atoms occur in the formula.

Modes
  'none'         - no shield (only the validity mask)
  'independent'  - every agent shields itself but assumes partners do nothing
                   (no communication) - ablation of the coordination
  'coordinated'  - the full mechanism (Proposition 1)

Robustness options (reviewer round 2)
  priority  : 'index' (fixed agent index) | 'random' (fresh random total order
              every step; Proposition 1 holds for any per-step total order)
  comm_loss : probability that a committed-action message is lost
  fallback  : what the receiver assumes for a lost message:
              'robust'     - the partner may have taken *any* action (forall);
                             keeps the guarantee, costs permissiveness
              'optimistic' - the partner is passive (no action atoms true);
                             cheaper, but the guarantee can break
"""
from __future__ import annotations

import time

import numpy as np

from ..envs.highway_ma import BRAKE, N_ACTIONS


def _responsible(ins, i, j, rank):
    roles = ins.roles_with_actions
    if not roles:
        return None
    if len(roles) == 1:
        return roles[0]
    return 'J' if rank[j] > rank[i] else 'I'


def shielded_select(env, probs: np.ndarray, mode: str = 'coordinated', greedy: bool = False,
                    rng: np.random.Generator = None, priority: str = 'index', comm_loss: float = 0.0,
                    fallback: str = 'robust'):
    """probs: [B,N,A] policy probabilities (or scores for greedy controllers).
    Returns actions [B,N], masks [B,N,A] (allowed set), intervened [B,N]."""
    t0 = time.perf_counter()
    rng = rng or np.random.default_rng()
    bank = env.ctrl
    B, N = env.B, env.N
    valid = env.valid_mask()
    alive = env.sim.alive[:, :N]
    actions = np.zeros((B, N), dtype=np.int64)
    masks = np.zeros((B, N, N_ACTIONS), dtype=bool)
    interv = np.zeros((B, N), dtype=bool)
    order = rng.permutation(N) if priority == 'random' else np.arange(N)
    rank = np.empty(N, dtype=int)
    rank[order] = np.arange(N)
    sbits = [bank._state_bits(ins, env.local, env.pair) for ins in bank.instances] if mode != 'none' else None
    tabs = [{r: bank._act_bits_table(ins, r) for r in ('I', 'J')} for ins in bank.instances]
    ar = np.arange(B)
    all_acts = np.arange(N_ACTIONS)
    for k in order:
        allowed = valid[:, k, :].copy()
        if mode != 'none':
            for n, ins in enumerate(bank.instances):
                q = bank.q[n]
                if not ins.pair:
                    if not ins.shieldable['I']:
                        continue
                    letters = sbits[n][:, k, None] + tabs[n]['I'][None, :]
                    nq = ins.delta[q[:, k][:, None], letters]
                    allowed &= ins.W['I'][nq] | ~alive[:, k, None]
                    continue
                for j in range(N):
                    if j == k:
                        continue
                    for role, i, jj in (('I', k, j), ('J', j, k)):
                        if ins.req.symmetric and not i < jj:
                            continue
                        if mode == 'coordinated':
                            if _responsible(ins, i, jj, rank) != role:
                                continue
                        elif role not in ins.roles_with_actions:
                            continue
                        if not ins.shieldable[role]:
                            continue
                        other_role = 'J' if role == 'I' else 'I'
                        other = jj if role == 'I' else i
                        own = tabs[n][role][None, :]                       # [1,A]
                        base = sbits[n][:, i, jj][:, None] + own           # [B,A]
                        qq = q[:, i, jj][:, None]
                        act = alive[:, i] & alive[:, jj]
                        has_other_atoms = tabs[n][other_role].any()
                        committed = mode == 'coordinated' and rank[other] < rank[k]
                        if not has_other_atoms:
                            ok = ins.W[role][ins.delta[qq, base]]
                        elif committed:
                            ob = tabs[n][other_role][actions[:, other]]
                            ok_known = ins.W[role][ins.delta[qq, base + ob[:, None]]]
                            if comm_loss > 0:
                                lost = rng.random(B) < comm_loss
                                if fallback == 'robust':      # safe for every possible partner action
                                    ok_any = np.ones_like(ok_known)
                                    for ao in all_acts:
                                        ok_any &= ins.W[role][ins.delta[qq, base + tabs[n][other_role][ao]]]
                                else:                          # assume passive partner
                                    ok_any = ins.W[role][ins.delta[qq, base]]
                                ok = np.where(lost[:, None], ok_any, ok_known)
                            else:
                                ok = ok_known
                        else:
                            ok = ins.W[role][ins.delta[qq, base]]           # unknown / assumed passive
                        allowed &= ok | ~act[:, None]
        empty = ~allowed.any(1)
        if empty.any():                      # cannot happen for compatible TSDs; keep a safe fallback
            allowed[empty, BRAKE] = True
        p = probs[:, k, :] * allowed
        top = probs[:, k, :].argmax(1)
        interv[:, k] = ~allowed[ar, top] & alive[:, k]
        if greedy:
            actions[:, k] = np.where(allowed, probs[:, k, :] + 1e-9, -np.inf).argmax(1)
        else:
            s = p.sum(1, keepdims=True)
            p = np.where(s > 0, p / np.maximum(s, 1e-12), allowed / allowed.sum(1, keepdims=True))
            cdf = p.cumsum(1)
            u = rng.random((B, 1))
            actions[:, k] = np.minimum((u > cdf).sum(1), N_ACTIONS - 1)
            bad = ~allowed[ar, actions[:, k]]
            if bad.any():
                actions[bad, k] = np.where(allowed[bad], p[bad], -1).argmax(1)
        masks[:, k] = allowed
    env.ep['shield_interv'] += interv
    env.ep['shield_time'] = env.ep.get('shield_time', 0.0) + (time.perf_counter() - t0)
    env.ep['shield_calls'] = env.ep.get('shield_calls', 0) + 1
    env.last_rank = rank
    return actions, masks, interv
