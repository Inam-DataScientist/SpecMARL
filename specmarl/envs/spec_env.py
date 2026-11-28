"""Specification layer on top of the simulator.

* ``label_state``  - labelling function L(s_t): state atoms (local and pair).
* ``MonitorBank``  - grounded DFA monitors for every requirement instance,
                     vectorised over envs x agents (x agents).
* ``SpecEnv``      - simulator + monitors + product observations, costs,
                     potentials, and the (coordinated) shield.

Letter semantics: the letter read by every automaton at decision step t is
(L(s_t), a_t): state atoms are evaluated on the state the agent observes
when it decides, action atoms on the action it commits.  Hence a shield that
knows q_t and L(s_t) can decide exactly which actions keep the automaton in
its winning region (Proposition 1 in the paper).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..logic.ltl import compile_dfa, winning_region, to_str
from ..logic.spec_library import (ACTION_ATOMS, LOCAL_STATE_ATOMS, PAIR_STATE_ATOMS,
                                  Requirement, requirements_for, substitute)
from .highway_ma import (BRAKE, FASTER, IDLE, LANE_W, LEFT, N_ACTIONS, RIGHT, SLOWER,
                         MultiAgentHighway, ScenarioConfig)

ACT_TABLE = {   # action atom -> truth value for each of the 6 actions
    'AI': np.array([0, 1, 0, 0, 0, 0], dtype=bool),
    'BR': np.array([0, 0, 1, 1, 0, 0], dtype=bool),
    'HB': np.array([0, 0, 0, 1, 0, 0], dtype=bool),      # hard brake (RSS proper response)
    'SLCL': np.array([0, 0, 0, 0, 1, 0], dtype=bool),
    'SLCR': np.array([0, 0, 0, 0, 0, 1], dtype=bool),
}
K_NEIGH = 8
N_SLOTS = 4      # ramp + up to 3 main lanes (fixed so feature sizes match across scenarios)


# ---------------------------------------------------------------------------
# labelling
# ---------------------------------------------------------------------------

def label_state(env: MultiAgentHighway) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    c, N = env.cfg, env.N
    dxm = env._pair_dx()
    occ = env._occupancy()
    own = env.leader_follower(env.lane, dxm, occ)
    gap, lv, li = own['lgap'], own['lv'], own['li']
    inlc = env.lc_rem > 0
    if inlc.any():
        tg = env.leader_follower(env.tgt, dxm, occ)
        use = inlc & (tg['lgap'] < gap)
        gap = np.where(use, tg['lgap'], gap); lv = np.where(use, tg['lv'], lv); li = np.where(use, tg['li'], li)
    v = env.v
    gap, lv, li, v = gap[:, :N], lv[:, :N], li[:, :N], v[:, :N]
    pp = (li >= 0) & (gap < c.pp_range)
    tg_low = pp & (gap / np.maximum(v, 0.1) < c.min_time_gap)
    closing = v - lv
    has_obst = (gap < c.pp_range) & ((li >= 0) | (gap < BIG_GAP))
    ttc_low = has_obst & (closing > 0.1) & (gap / np.maximum(closing, 1e-3) < c.ttc_min)
    os_ts = v > c.speed_limit
    # RSS minimum safe longitudinal distance
    vr = v + c.rss_rho * c.rss_a_acc
    d_rss = v * c.rss_rho + 0.5 * c.rss_a_acc * c.rss_rho ** 2 + vr ** 2 / (2 * c.rss_b_min) - lv ** 2 / (2 * c.rss_b_max)
    ug = (gap < c.pp_range) & (gap < np.maximum(d_rss, 0.0))
    # blind-spot zones on both sides
    half = (env.length[:, :N, None] + env.length[:, None, :]) / 2
    d = dxm[:, :N, :]
    zone = (d >= -(c.blind_back + half)) & (d <= c.blind_front + half)
    zone &= ~np.eye(N, env.V, dtype=bool)[None]
    lane_i = env.lane[:, :N]
    bidx = np.arange(env.B)[:, None, None]
    vidx = np.arange(env.V)[None, None, :]

    def occupied(slot):
        ok = (slot >= 0) & (slot <= c.n_lanes)
        s = np.clip(slot, 0, c.n_lanes)
        o = occ[bidx, vidx, s[:, :, None]]
        return (o & zone).any(-1) & ok
    socl = occupied(lane_i + 2)          # slot = lane+1, left lane = lane+1
    socr = occupied(lane_i)              # right lane slot = lane-1+1

    # dynamic part of the side zone: RSS safe distance to the leader and follower in the target lane
    def rss(v_rear, v_front):
        vr_ = v_rear + c.rss_rho * c.rss_a_acc
        return np.maximum(v_rear * c.rss_rho + 0.5 * c.rss_a_acc * c.rss_rho ** 2 + vr_ ** 2 / (2 * c.rss_b_min)
                          - v_front ** 2 / (2 * c.rss_b_max), 0.0)

    def unsafe_side(d):
        tl = env.lane + d
        nb = env.leader_follower(tl, dxm, occ)
        vv = env.v
        bad_front = nb['has_l'] & (nb['lgap'] < rss(vv, nb['lv']))
        bad_rear = nb['has_f'] & (nb['fgap'] < rss(nb['fv'], vv))
        exists = (tl >= 0) & (tl <= c.n_lanes - 1)
        return ((bad_front | bad_rear) & exists)[:, :N]
    socl = socl | unsafe_side(1)
    socr = socr | unsafe_side(-1)
    onr = lane_i == -1
    ren = onr & (c.ramp_end - env.x[:, :N] < c.ramp_end_near) if c.ramp else np.zeros_like(onr)
    mrq = onr.copy()
    alive = env.alive[:, :N]
    local = {'PP': pp, 'TG<MTG': tg_low, 'TTC<TTCM': ttc_low, 'OS>TS': os_ts, 'SOCL': socl,
             'SOCR': socr, 'ONR': onr, 'REN': ren, 'MRQ': mrq, 'UG': ug}
    local = {k: val & alive for k, val in local.items()}
    # pair atoms [b,i,j] with dx = x_j - x_i (agents only)
    dxa = dxm[:, :N, :N]
    li_, lj_ = lane_i[:, :, None], lane_i[:, None, :]
    near = np.abs(dxa) < c.near_pair
    both = alive[:, :, None] & alive[:, None, :] & ~np.eye(N, dtype=bool)[None]
    vi = v[:, :, None]
    pair = {
        'SLN': (li_ == lj_) & near,
        'J2L': (lj_ == li_ + 2) & near,
        'J2R': (lj_ == li_ - 2) & near,
        'LAG': (li_ == 0) & (env.lc_rem[:, :N, None] == 0) & (dxa >= -5.0) & (dxa <= c.lag_back),
        'GOK': ((dxa - 5.0) >= np.maximum(8.0, 0.8 * vi)) | ((-dxa - 5.0) >= 10.0),
    }
    pair = {k: val & both for k, val in pair.items()}
    return local, pair


BIG_GAP = 500.0


# ---------------------------------------------------------------------------
# monitors
# ---------------------------------------------------------------------------

@dataclass
class Instance:
    req: Requirement
    idx: int                          # index within the requirement's grounding
    formula: tuple
    dfa: object
    delta: np.ndarray                 # [nq, 2^na]
    dist: np.ndarray                  # [nq]
    reject: int
    atoms: List[Tuple[str, str, str]]  # (kind, base, role) kind in ls|la|ps, role in ''|I|J
    roles_with_actions: List[str]
    W: Dict[str, np.ndarray]          # role -> winning region (bool[nq])
    shieldable: Dict[str, bool]

    @property
    def pair(self):
        return self.req.scope == 'pair'


def _resolve_atom(name: str, scope: str):
    if '@' in name:
        base, role = name.split('@')
        if scope != 'pair' or role not in ('I', 'J'):
            raise ValueError(f'bad role atom {name}')
    else:
        base, role = name, ''
    if base in ACTION_ATOMS:
        return ('la', base, role or 'I')
    if base in LOCAL_STATE_ATOMS:
        return ('ls', base, role or 'I')
    if base in PAIR_STATE_ATOMS and scope == 'pair':
        return ('ps', base, '')
    raise ValueError(f'atom {name!r} is not in the TSD proposition whitelist')


class MonitorBank:
    def __init__(self, scenario: str, n_agents: int, overrides: Optional[Dict[str, str]] = None):
        self.N = n_agents
        self.instances: List[Instance] = []
        self.reqs = requirements_for(scenario)
        self.compile_errors: Dict[str, str] = {}
        for r in self.reqs:
            formula = (overrides or {}).get(r.id, r.formula)
            for gi, g in enumerate(r.grounding):
                try:
                    f = substitute(formula, g)
                    from ..logic.ltl import atoms as atoms_of
                    names = sorted(atoms_of(f))
                    res = [_resolve_atom(a, r.scope) for a in names]
                    dfa = compile_dfa(f, names)
                except Exception as e:  # unparsable / non-whitelisted -> requirement rejected
                    self.compile_errors[r.id] = str(e)
                    continue
                delta = np.array(dfa.delta, dtype=np.int64)
                dist = np.array([min(d, 99) for d in dfa.dist_to_violation], dtype=np.float32)
                roles = sorted({role for k, b, role in res if k == 'la'})
                W, sh = {}, {}
                for role in ('I', 'J'):
                    ctrl = [names[i] for i, (k, b, rr) in enumerate(res) if k == 'la' and rr == role]
                    w = np.array(winning_region(dfa, ctrl), dtype=bool)
                    W[role] = w
                    sh[role] = bool(ctrl) and bool(w[dfa.init])
                rej = dfa.reject_sink if dfa.reject_sink is not None else -1
                self.instances.append(Instance(r, gi, f, dfa, delta, dist, rej, res, roles, W, sh))
        self.reset(1)

    # ------------------------------------------------------------------
    def reset(self, B: int):
        self.B = B
        self.q = []
        for ins in self.instances:
            shape = (B, self.N, self.N) if ins.pair else (B, self.N)
            self.q.append(np.zeros(shape, dtype=np.int64))
        self.ep_viol = {r.id: np.zeros((B, self.N), dtype=np.int64) for r in self.reqs}

    def _state_bits(self, ins: Instance, local, pair):
        B, N = self.B, self.N
        bits = np.zeros((B, N, N) if ins.pair else (B, N), dtype=np.int64)
        for bi, (kind, base, role) in enumerate(ins.atoms):
            if kind == 'ls':
                arr = local[base]
                if ins.pair:
                    arr = arr[:, :, None] if role == 'I' else arr[:, None, :]
                bits = bits + (arr.astype(np.int64) << bi)
            elif kind == 'ps':
                bits = bits + (pair[base].astype(np.int64) << bi)
        return bits

    def _act_bits_table(self, ins: Instance, role: str) -> np.ndarray:
        t = np.zeros(N_ACTIONS, dtype=np.int64)
        for bi, (kind, base, rr) in enumerate(ins.atoms):
            if kind == 'la' and rr == role:
                t += ACT_TABLE[base].astype(np.int64) << bi
        return t

    def pair_mask(self, ins: Instance, alive):
        m = alive[:, :, None] & alive[:, None, :] & ~np.eye(self.N, dtype=bool)[None]
        if ins.req.symmetric:
            m &= np.triu(np.ones((self.N, self.N), dtype=bool), 1)[None]
        return m

    def step(self, local, pair, actions, alive):
        """Advance all monitors with letter (L(s_t), a_t).  Returns per-agent
        cost arrays {req_id: [B,N]} (violation events, restart semantics)."""
        costs = {r.id: np.zeros((self.B, self.N), dtype=np.float32) for r in self.reqs}
        for k, ins in enumerate(self.instances):
            sb = self._state_bits(ins, local, pair)
            if ins.pair:
                ai = self._act_bits_table(ins, 'I')[actions][:, :, None]
                aj = self._act_bits_table(ins, 'J')[actions][:, None, :]
                letter = sb + ai + aj
                active = self.pair_mask(ins, alive)
            else:
                letter = sb + self._act_bits_table(ins, 'I')[actions]
                active = alive
            q = self.q[k]
            nq = np.take_along_axis(ins.delta[q.reshape(-1)], letter.reshape(-1, 1), 1).reshape(q.shape)
            nq = np.where(active, nq, q)
            viol = (nq == ins.reject) & active
            nq = np.where(viol, ins.dfa.init, nq)
            self.q[k] = nq
            if ins.pair:
                blame = ins.roles_with_actions or ['I', 'J']
                c = np.zeros((self.B, self.N), dtype=np.float32)
                if 'I' in blame:
                    c += viol.sum(2)
                if 'J' in blame:
                    c += viol.sum(1)
            else:
                c = viol.astype(np.float32)
            costs[ins.req.id] += c
            self.ep_viol[ins.req.id] += c.astype(np.int64)
        return costs

    def pending(self):
        """Per agent: number of instances with an open (non-initial) obligation."""
        out = np.zeros((self.B, self.N), dtype=np.int64)
        for k, ins in enumerate(self.instances):
            p = self.q[k] != ins.dfa.init
            out += (p.sum(2) + p.sum(1)) if ins.pair else p
        return out

    def potential(self, alive):
        """Phi_k = -sum_instances (1/dist(q) - 1/dist(q0)); 0 in the initial state."""
        phi = np.zeros((self.B, self.N), dtype=np.float32)
        for k, ins in enumerate(self.instances):
            inv = 1.0 / np.maximum(ins.dist, 1.0)
            val = inv[self.q[k]] - inv[ins.dfa.init]
            if ins.pair:
                m = self.pair_mask(ins, alive)
                val = val * m
                phi -= val.sum(2) + val.sum(1)
            else:
                phi -= val
        return phi * alive

    def features(self) -> np.ndarray:
        feats = []
        for k, ins in enumerate(self.instances):
            nq = ins.dfa.n_states
            q = self.q[k]
            if ins.pair:
                pend = q != ins.dfa.init
                inv = (1.0 / np.maximum(ins.dist, 1.0))[q]
                feats += [pend.any(2), pend.any(1), (inv * pend).max(2), (inv * pend).max(1)]
            else:
                oh = np.zeros(q.shape + (nq,), dtype=np.float32)
                np.put_along_axis(oh, q[..., None], 1.0, -1)
                feats.append(oh)
        feats = [f[..., None] if f.ndim == 2 else f for f in feats]
        if not feats:
            return np.zeros((self.B, self.N, 0), dtype=np.float32)
        return np.concatenate([f.astype(np.float32) for f in feats], -1)

    def describe(self) -> List[dict]:
        rows = []
        for ins in self.instances:
            rows.append(dict(req=ins.req.id, inst=ins.idx, formula=to_str(ins.formula),
                             n_states=ins.dfa.n_states, n_atoms=len(ins.atoms),
                             safety=ins.dfa.is_safety(), deterministic=ins.dfa.check_deterministic(),
                             shield_I=ins.shieldable['I'], shield_J=ins.shieldable['J'],
                             responsible=self.responsible_role(ins, 0, 1)))
        return rows

    @staticmethod
    def responsible_role(ins: Instance, i: int, j: int) -> Optional[str]:
        """Lowest-priority role among the roles whose action atoms occur.
        Priority = agent index (smaller index decides first)."""
        roles = ins.roles_with_actions
        if not roles:
            return None
        if len(roles) == 1:
            return roles[0]
        return 'J' if j > i else 'I'


# ---------------------------------------------------------------------------
# environment wrapper
# ---------------------------------------------------------------------------

class SpecEnv:
    """Product environment.  Observations include the automaton features when
    ``use_aut_obs`` is set.  Every method reports metrics with respect to the
    *reference* TSD, even if the controller uses translated specifications."""

    def __init__(self, cfg: ScenarioConfig, n_envs: int = 16, seed: int = 0,
                 use_aut_obs: bool = True, overrides: Optional[Dict[str, str]] = None,
                 noise: Optional[Dict[str, float]] = None, margin: Optional[Dict[str, float]] = None):
        """noise : perception noise on *human* vehicles seen by the AVs
                   {'pos_std': m, 'vel_std': m/s, 'p_miss': prob. a human is not detected}
                   (AV states are exchanged over V2V and assumed exact).
        margin: threshold overrides used only for the *perceived* labels that drive the
                shield, the controller monitors and the observations (margin-inflated atoms).
        Reference monitors always use the true state and the nominal thresholds."""
        self.cfg = cfg
        self.sim = MultiAgentHighway(cfg, n_envs, seed)
        self.B, self.N = n_envs, cfg.n_agents
        self.use_aut_obs = use_aut_obs
        self.noise = {k: v for k, v in (noise or {}).items() if v}
        self.margin_cfg = cfg.variant(**margin) if margin else None
        self.perturbed = bool(self.noise) or self.margin_cfg is not None
        self.noise_rng = np.random.default_rng(seed + 424242)
        self.ctrl = MonitorBank(cfg.name, self.N, overrides)
        self.ref = self.ctrl if not (overrides or self.perturbed) else MonitorBank(cfg.name, self.N, None)
        self.req_ids = [r.id for r in self.ref.reqs]
        self._seed = seed

    # -------------------------------------------------------------- perception
    def _perceive(self):
        """Sets true labels (self.local_true/pair_true), perceived labels (self.local/pair)
        and returns the observation computed from the perceived state."""
        self.local_true, self.pair_true = label_state(self.sim)
        if not self.perturbed:
            self.local, self.pair = self.local_true, self.pair_true
            return self._obs()
        s, N = self.sim, self.N
        bak = (s.x, s.v, s.alive, s.cfg)
        try:
            x, v, alive = s.x.copy(), s.v.copy(), s.alive.copy()
            r = self.noise_rng
            if self.noise.get('pos_std'):
                x[:, N:] = (x[:, N:] + r.normal(0, self.noise['pos_std'], x[:, N:].shape)) % self.cfg.road_len
            if self.noise.get('vel_std'):
                v[:, N:] = np.clip(v[:, N:] + r.normal(0, self.noise['vel_std'], v[:, N:].shape), 0, None)
            if self.noise.get('p_miss'):
                miss = r.random(alive[:, N:].shape) < self.noise['p_miss']
                if self.margin_cfg is not None and getattr(self, '_trk', None) is not None:
                    # robust perception: a missed vehicle is kept at its constant-velocity track prediction
                    tx, tv = self._trk
                    pred_x = (tx + tv * self.cfg.dt) % self.cfg.road_len
                    x[:, N:] = np.where(miss, pred_x, x[:, N:]); v[:, N:] = np.where(miss, tv, v[:, N:])
                else:
                    alive[:, N:] &= ~miss
            if self.margin_cfg is not None:
                self._trk = (x[:, N:].copy(), v[:, N:].copy())
            s.x, s.v, s.alive = x, v, alive
            if self.margin_cfg is not None:
                s.cfg = self.margin_cfg
            self.local, self.pair = label_state(s)
            obs = self._obs()
        finally:
            s.x, s.v, s.alive, s.cfg = bak
        return obs

    # -------------------------------------------------------------- obs
    def _obs(self):
        s, c, N = self.sim, self.cfg, self.N
        B = self.B
        v = s.v[:, :N]
        lane = s.lane[:, :N]
        lane_oh = np.zeros((B, N, N_SLOTS), dtype=np.float32)
        np.put_along_axis(lane_oh, np.clip(lane + 1, 0, N_SLOTS - 1)[..., None], 1.0, -1)
        on_r = (lane == -1).astype(np.float32)
        d_end = np.where(lane == -1, np.clip((c.ramp_end - s.x[:, :N]) / 200.0, 0, 1), 1.0) if c.ramp else np.ones((B, N))
        ego = np.concatenate([
            (v / c.v_max)[..., None], ((s.y[:, :N] - lane * LANE_W) / LANE_W)[..., None], lane_oh,
            s.lc_dir[:, :N, None].astype(np.float32), (s.lc_rem[:, :N] / c.lc_steps)[..., None],
            on_r[..., None], d_end[..., None], (v > c.speed_limit)[..., None].astype(np.float32),
            (lane[..., None] >= c.n_lanes - 1).astype(np.float32),     # leftmost lane flag
        ], -1)
        atoms = np.stack([self.local[a] for a in LOCAL_STATE_ATOMS], -1).astype(np.float32)
        # K nearest neighbours (by |dx|) within 100 m
        dxm = s._pair_dx()[:, :N, :]
        dist = np.abs(dxm) + np.abs(s.y[:, None, :] - s.y[:, :N, None]) * 0.5
        dist = np.where(s.alive[:, None, :], dist, 1e9)
        dist[:, np.arange(N), np.arange(N)] = 1e9
        idx = np.argsort(dist, -1)[:, :, :K_NEIGH]
        g = lambda arr: np.take_along_axis(np.broadcast_to(arr[:, None, :], (B, N, s.V)), idx, -1)
        dsel = np.take_along_axis(dist, idx, -1)
        present = (dsel < 100.0).astype(np.float32)
        nb = np.stack([
            present,
            np.take_along_axis(dxm, idx, -1) / 100.0,
            (g(s.y) - s.y[:, :N, None]) / (2 * LANE_W),
            (g(s.v) - v[..., None]) / 10.0,
            g(np.broadcast_to(s.is_av[None].astype(np.float32), (B, s.V))),
            g(s.lc_dir.astype(np.float32)),
            (g(s.lane) == -1).astype(np.float32),
            g(s.length) / 12.0,
        ], -1) * present[..., None]
        parts = [ego, atoms, nb.reshape(B, N, -1)]
        if self.use_aut_obs:
            parts.append(self.ctrl.features())
        obs = np.concatenate(parts, -1).astype(np.float32)
        obs *= s.alive[:, :N, None]
        return obs

    def global_state(self, obs):
        alive = self.sim.alive[:, :self.N].astype(np.float32)
        return np.concatenate([obs.reshape(self.B, -1), alive], -1)

    # -------------------------------------------------------------- api
    def reset(self, seed: Optional[int] = None):
        self.sim.reset(seed)
        self.ctrl.reset(self.B)
        if self.ref is not self.ctrl:
            self.ref.reset(self.B)
        self.ep = dict(shield_interv=np.zeros((self.B, self.N)), steps_alive=np.zeros((self.B, self.N)),
                       speed_sum=np.zeros((self.B, self.N)), ret=np.zeros((self.B, self.N)))
        self._trk = None
        obs = self._perceive()
        return obs, self.global_state(obs)

    def valid_mask(self):
        return self.sim.valid_action_mask()

    def step(self, actions: np.ndarray):
        alive_before = self.sim.alive[:, :self.N].copy()
        phi0 = self.ctrl.potential(alive_before)
        # automata read (L(s_t), a_t); effective actions = after validity check
        valid = self.sim.valid_action_mask()
        eff = np.where(np.take_along_axis(valid, actions[..., None], -1)[..., 0], actions, IDLE)
        costs = self.ctrl.step(self.local, self.pair, eff, alive_before)
        ref_costs = costs if self.ref is self.ctrl else self.ref.step(self.local_true, self.pair_true, eff, alive_before)
        _, r, done, info = self.sim.step(eff)
        alive_after = self.sim.alive[:, :self.N]
        obs = self._perceive()
        phi1 = self.ctrl.potential(alive_after)
        self.ep['steps_alive'] += alive_before
        self.ep['speed_sum'] += self.sim.v[:, :self.N] * alive_before
        self.ep['ret'] += r
        info.update(costs=costs, ref_costs=ref_costs, phi0=phi0, phi1=phi1,
                    alive=alive_after.copy(), alive_before=alive_before)
        return obs, self.global_state(obs), r, done, info

    def episode_metrics(self) -> Dict[str, np.ndarray]:
        """Per-environment episode metrics (call at the end of an episode)."""
        s = self.sim
        m = {}
        m['collision'] = s.ep_crash.any(1).astype(np.float32)           # any AV crashed
        m['crash_rate_agent'] = s.ep_crash.mean(1)
        m['collision_atfault'] = s.ep_fault.any(1).astype(np.float32)    # an AV caused a collision
        any_v = np.zeros(self.B, dtype=bool)
        for rid in self.req_ids:
            cnt = self.ref.ep_viol[rid]
            m[f'viol_{rid}'] = (cnt.sum(1) > 0).astype(np.float32)
            m[f'violcount_{rid}'] = cnt.sum(1).astype(np.float32)
            any_v |= cnt.sum(1) > 0
        m['viol_any'] = any_v.astype(np.float32)
        steps = np.maximum(self.ep['steps_alive'], 1)
        m['mean_speed'] = (self.ep['speed_sum'] / steps).mean(1)
        m['distance'] = s.ep_dist.mean(1)
        m['return'] = self.ep['ret'].mean(1)                              # common task return
        m['shield_rate'] = (self.ep['shield_interv'] / steps).mean(1)
        m['pending_end'] = self.ref.pending().sum(1).astype(np.float32)
        m['human_speed'] = s.ep_h_speed / np.maximum(s.ep_h_steps, 1)
        m['human_hardbrake'] = 1000.0 * s.ep_h_hardbrake / np.maximum(s.ep_h_steps, 1)    # per 1000 human-steps
        m['av_hardbrake'] = 1000.0 * (s.ep_av_hardbrake.sum(1) / np.maximum(self.ep['steps_alive'].sum(1), 1))
        m['av_jerk'] = s.ep_av_jerk.sum(1) / np.maximum(self.ep['steps_alive'].sum(1), 1)   # mean |delta a| per AV-step
        m['av_standstill'] = s.ep_av_stand.sum(1) / np.maximum(self.ep['steps_alive'].sum(1), 1)
        for k in range(self.N):                      # per agent index (= priority rank under 'index' priority)
            m[f'speed_agent{k}'] = self.ep['speed_sum'][:, k] / np.maximum(self.ep['steps_alive'][:, k], 1)
        m['shield_ms'] = np.full(self.B, 1000.0 * self.ep.get('shield_time', 0.0) / max(self.ep.get('shield_calls', 1), 1))
        if self.cfg.ramp and self.cfg.n_ramp_agents > 0:
            ra = slice(0, self.cfg.n_ramp_agents)
            merged = (s.lane[:, ra] >= 0) & s.alive[:, ra]
            m['merge_success'] = merged.mean(1)
        return m

    # -------------------------------------------------------------- rule-based AV controller
    def rule_based_scores(self) -> np.ndarray:
        """IDM + MOBIL controller for the AVs, expressed as action scores."""
        s, N = self.sim, self.N
        dxm = s._pair_dx(); occ = s._occupancy()
        own = s.leader_follower(s.lane, dxm, occ)
        a = s.idm(s.v, own['lv'], own['lgap'], s.v0, np.full_like(s.v, 1.5), np.full_like(s.v, 1.6),
                  np.full_like(s.v, 2.0))[:, :N]
        polite_bak = s.polite[:, :N].copy(); s.polite[:, :N] = 0.5
        cool_bak = s.lc_cool[:, :N].copy(); s.lc_cool[:, :N] = 0
        rng_state = s.rng.bit_generator.state
        left, right = s._mobil(own, dxm, occ, s.idm(s.v, own['lv'], own['lgap'], s.v0, s.T, s.amax, s.bcomf))
        s.rng.bit_generator.state = rng_state
        s.polite[:, :N] = polite_bak; s.lc_cool[:, :N] = cool_bak
        sc = np.zeros((self.B, N, N_ACTIONS))
        lon = np.where(a >= 0.8, FASTER, np.where(a <= -3.5, BRAKE, np.where(a <= -0.8, SLOWER, IDLE)))
        np.put_along_axis(sc, lon[..., None], 1.0, -1)
        sc[..., LEFT] = left[:, :N] * 2.0
        sc[..., RIGHT] = right[:, :N] * 1.5
        sc[..., BRAKE] += 0.1
        sc[..., IDLE] += 0.05
        return sc
