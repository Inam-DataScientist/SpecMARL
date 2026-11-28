"""Vectorised multi-agent highway simulator (numpy).

B parallel environments, each with N controlled automated vehicles (AVs) and
H human-driven vehicles.  Humans follow IDM (longitudinal) + MOBIL (lateral)
with heterogeneous driver profiles; the scenario determines road layout and
special behaviour:

* ``highway``  - 3-lane ring road, dense mixed traffic, lane changes/overtaking.
* ``merge``    - 2-lane ring with an on-ramp (lane -1) of finite length; some
                 AVs start on the ramp and must merge, others drive on the
                 main road and may have to yield (cooperative merging).
* ``stopgo``   - 3-lane ring with scripted "wave" vehicles that produce
                 stop-and-go oscillations and random hard-braking events.

All quantities are SI (m, s, m/s).  Lane 0 is the rightmost main lane; lane
indices increase to the left; the ramp is lane -1.  Decision step dt=0.5 s,
integrated with ``substeps`` sub-steps for collision detection.

The physical state is exposed through plain arrays (x, y, v, lane, ...) so
that the same observation / labelling code can be driven by SUMO via TraCI
(see ``sumo/closed_loop.py``).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Optional

import numpy as np

# action ids (shared by every component)
IDLE, FASTER, SLOWER, BRAKE, LEFT, RIGHT = range(6)
N_ACTIONS = 6
ACTION_NAMES = ['IDLE', 'FASTER', 'SLOWER', 'BRAKE', 'LANE_LEFT', 'LANE_RIGHT']
ACTION_ACC = np.array([0.0, 2.0, -2.0, -5.0, 0.0, 0.0])

LANE_W = 4.0
WIDTH = 2.0
BIG = 1e3


@dataclass
class ScenarioConfig:
    name: str = 'highway'
    n_agents: int = 4
    n_humans: int = 16
    n_lanes: int = 3
    road_len: float = 800.0
    dt: float = 0.5
    substeps: int = 2
    horizon: int = 80
    v_max: float = 35.0
    speed_limit: float = 30.0           # TS in the specifications
    lc_steps: int = 3                   # lane change duration (decision steps)
    ramp: bool = False
    ramp_start: float = 250.0
    ramp_end: float = 450.0
    n_ramp_agents: int = 0
    ramp_humans_target: int = 2
    waves: bool = False
    frac_aggressive: float = 0.2
    frac_truck: float = 0.15
    human_noise: float = 0.3
    av_spawn_window: float = 220.0
    # reward
    w_speed: float = 1.0
    crash_penalty: float = 10.0
    lc_cost: float = 0.02
    team_mix: float = 0.5               # r_i <- (1-a) r_i + a mean_j r_j
    w_hardbrake: float = 0.0            # comfort study: penalty per hard-brake action (0 = original reward)
    w_jerk: float = 0.0                 # comfort study: penalty per |delta a| / 7 m/s^2
    # thresholds used by the labelling function (TSD grounding)
    pp_range: float = 80.0              # PP: preceding vehicle within (m)
    min_time_gap: float = 1.2           # MTG (s)
    ttc_min: float = 3.0                # TTCM (s)
    blind_back: float = 12.0            # blind-spot zone behind (m)
    blind_front: float = 6.0            # blind-spot zone ahead (m)
    near_pair: float = 25.0             # NEAR for conflicting lane changes (m)
    ramp_end_near: float = 30.0         # REN (m)
    lag_back: float = 30.0              # LAG zone for cooperative merging (m)
    # RSS longitudinal safe distance (Shalev-Shwartz et al., 2017) used by requirement R6
    rss_rho: float = 0.5                # response time = one decision step (s)
    rss_a_acc: float = 2.0              # max acceleration during response (m/s^2)
    rss_b_min: float = 5.0              # ego braking it can always apply (BRAKE action)
    rss_b_max: float = 6.0              # assumed max braking of the leader

    def variant(self, **kw) -> 'ScenarioConfig':
        return replace(self, **kw)


def make_scenario(name: str, **kw) -> ScenarioConfig:
    if name == 'highway':
        cfg = ScenarioConfig(name='highway')
    elif name == 'merge':
        cfg = ScenarioConfig(name='merge', n_lanes=2, road_len=1000.0, n_humans=14, ramp=True,
                             n_ramp_agents=2, av_spawn_window=200.0)
    elif name == 'stopgo':
        cfg = ScenarioConfig(name='stopgo', waves=True, n_humans=16)
    else:
        raise ValueError(name)
    return cfg.variant(**kw) if kw else cfg


class MultiAgentHighway:
    """Batched simulator.  ``reset`` -> obs dict, ``step(actions)``."""

    def __init__(self, cfg: ScenarioConfig, n_envs: int = 16, seed: int = 0):
        self.cfg = cfg
        self.B = n_envs
        self.N = cfg.n_agents
        self.H = cfg.n_humans
        self.V = self.N + self.H
        self.rng = np.random.default_rng(seed)
        self.is_av = np.zeros(self.V, dtype=bool)
        self.is_av[:self.N] = True
        self.t = 0

    # ------------------------------------------------------------------ utils
    def dx(self, xi, xj):
        L = self.cfg.road_len
        return (xj - xi + L / 2) % L - L / 2

    def _occupancy(self):
        """occ[b, v, slot] where slot = lane + 1 (slot 0 = ramp)."""
        S = self.cfg.n_lanes + 1
        occ = np.zeros((self.B, self.V, S), dtype=bool)
        b, v = np.nonzero(self.alive)
        occ[b, v, self.lane[b, v] + 1] = True
        b2, v2 = np.nonzero(self.alive & (self.lc_rem > 0))
        occ[b2, v2, self.tgt[b2, v2] + 1] = True
        return occ

    def _pair_dx(self):
        return self.dx(self.x[:, :, None], self.x[:, None, :])   # [b,i,j] = x_j - x_i

    def leader_follower(self, qlane, dxm=None, occ=None):
        """For every vehicle i and query lane qlane[b,i]: gap/speed/index of the
        nearest vehicle ahead and behind occupying that lane."""
        if dxm is None:
            dxm = self._pair_dx()
        if occ is None:
            occ = self._occupancy()
        slot = np.clip(qlane + 1, 0, self.cfg.n_lanes)
        # inlane[b,i,j]: vehicle j occupies the query lane of vehicle i
        inlane = occ[np.arange(self.B)[:, None, None], np.arange(self.V)[None, None, :], slot[:, :, None]]
        eye = np.eye(self.V, dtype=bool)[None]
        inlane = inlane & ~eye
        half = (self.length[:, :, None] + self.length[:, None, :]) / 2
        gap = dxm - half
        ahead = inlane & (dxm >= 0)
        behind = inlane & (dxm < 0)
        gap_a = np.where(ahead, gap, BIG)
        gap_b = np.where(behind, -dxm - half, BIG)
        li = gap_a.argmin(-1)
        fi = gap_b.argmin(-1)
        lgap = np.take_along_axis(gap_a, li[..., None], -1)[..., 0]
        fgap = np.take_along_axis(gap_b, fi[..., None], -1)[..., 0]
        lv = np.take_along_axis(self.v, li, -1)
        fv = np.take_along_axis(self.v, fi, -1)
        has_l = lgap < BIG / 2
        has_f = fgap < BIG / 2
        lv = np.where(has_l, lv, self.cfg.v_max)
        fv = np.where(has_f, fv, 0.0)
        if self.cfg.ramp:   # end of ramp acts as a standing obstacle
            on_r = qlane == -1
            d_end = self.cfg.ramp_end - self.x - self.length / 2
            use = on_r & (d_end < lgap)
            lgap = np.where(use, d_end, lgap)
            lv = np.where(use, 0.0, lv)
            has_l = has_l | use
            li = np.where(use, -1, li)
        return dict(lgap=lgap, lv=lv, li=np.where(has_l, li, -1), has_l=has_l,
                    fgap=fgap, fv=fv, fi=np.where(has_f, fi, -1), has_f=has_f)

    def idm(self, v, v_lead, gap, v0, T, a, b, s0=2.0):
        gap = np.maximum(gap, 0.1)
        s_star = s0 + np.maximum(0.0, v * T + v * (v - v_lead) / (2 * np.sqrt(a * b)))
        return a * (1 - (v / np.maximum(v0, 1e-3)) ** 4 - (s_star / gap) ** 2)

    # ------------------------------------------------------------------ reset
    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        c, B, V, N = self.cfg, self.B, self.V, self.N
        rng = self.rng
        self.t = 0
        self.x = np.zeros((B, V)); self.y = np.zeros((B, V)); self.v = np.zeros((B, V))
        self.lane = np.zeros((B, V), dtype=int); self.tgt = np.zeros((B, V), dtype=int)
        self.lc_rem = np.zeros((B, V), dtype=int); self.lc_dir = np.zeros((B, V), dtype=int)
        self.lc_cool = np.zeros((B, V), dtype=int)
        self.alive = np.ones((B, V), dtype=bool)
        self.length = np.full((B, V), 5.0)
        # --- human driver profiles (documented in the paper, Table 'traffic')
        u = rng.random((B, V))
        aggressive = u < c.frac_aggressive
        truck = (u >= c.frac_aggressive) & (u < c.frac_aggressive + c.frac_truck)
        self.v0 = np.where(aggressive, rng.uniform(31, 34, (B, V)), rng.uniform(24, 30, (B, V)))
        self.v0 = np.where(truck, rng.uniform(20, 24, (B, V)), self.v0)
        self.T = np.where(aggressive, rng.uniform(0.6, 0.9, (B, V)), rng.uniform(1.2, 1.8, (B, V)))
        self.T = np.where(truck, rng.uniform(1.6, 2.2, (B, V)), self.T)
        self.amax = np.where(aggressive, 2.5, np.where(truck, 1.0, 1.6)) * np.ones((B, V))
        self.bcomf = np.where(aggressive, 3.0, 2.0) * np.ones((B, V))
        self.polite = np.where(aggressive, 0.0, rng.uniform(0.2, 0.6, (B, V)))
        self.length = np.where(truck, 12.0, 5.0)
        self.length[:, :N] = 5.0
        self.driver_type = np.where(aggressive, 1, np.where(truck, 2, 0))
        self.driver_type[:, :N] = -1
        # --- placement on a slot grid (no initial overlap)
        spacing = 25.0
        nslot = int(c.road_len // spacing)
        lanes = list(range(c.n_lanes))
        for b in range(B):
            slots = [(l, k) for l in lanes for k in range(nslot)]
            av_slots = [s for s in slots if s[1] * spacing < c.av_spawn_window]
            n_main_av = N - c.n_ramp_agents
            pick = rng.choice(len(av_slots), n_main_av, replace=False)
            chosen = [av_slots[i] for i in pick]
            rest = [s for s in slots if s not in chosen]
            hp = rng.choice(len(rest), self.H, replace=False)
            chosen += [rest[i] for i in hp]
            for idx, vid in enumerate(list(range(c.n_ramp_agents, N)) + list(range(N, V))):
                l, k = chosen[idx]
                self.x[b, vid] = k * spacing + rng.uniform(-3, 3)
                self.lane[b, vid] = l
            for r in range(c.n_ramp_agents):   # ramp AVs, staggered
                self.x[b, r] = c.ramp_start + 10 + 30 * r + rng.uniform(-3, 3)
                self.lane[b, r] = -1
                # main-road AVs are placed upstream of the ramp so they interact
            if c.ramp:
                for vid in range(c.n_ramp_agents, N):
                    self.x[b, vid] = (c.ramp_start - 80 + rng.uniform(0, 120)) % c.road_len
                    self.lane[b, vid] = rng.integers(0, c.n_lanes)
                self._fix_overlaps(b)
        self.tgt[:] = self.lane
        self.y = self.lane * LANE_W
        self.v = np.where(self.is_av[None], rng.uniform(20, 26, (B, V)), self.v0 * rng.uniform(0.8, 1.0, (B, V)))
        self.v[self.lane == -1] = np.minimum(self.v[self.lane == -1], 22.0)
        self.v0[:, :N] = c.speed_limit
        if c.waves:
            self.wave_ids = np.arange(N, N + c.n_lanes)       # one wave vehicle per lane
            self.wave_phase = rng.uniform(0, 2 * np.pi, (B, c.n_lanes))
            self.wave_brake_t = rng.integers(10, c.horizon, (B, c.n_lanes))
            for li, vid in enumerate(self.wave_ids):
                self.lane[:, vid] = li; self.tgt[:, vid] = li; self.y[:, vid] = li * LANE_W
                self.length[:, vid] = 5.0
                self.v0[:, vid] = 28.0; self.T[:, vid] = 1.4; self.driver_type[:, vid] = 3
            for b in range(B):
                self._fix_overlaps(b)
        self.ep_crash = np.zeros((B, N), dtype=bool)
        self.ep_fault = np.zeros((B, N), dtype=bool)
        # externalities / comfort statistics (reviewer request A4)
        self.ep_h_speed = np.zeros(B); self.ep_h_steps = np.zeros(B); self.ep_h_hardbrake = np.zeros(B)
        self.ep_av_hardbrake = np.zeros((B, N)); self.ep_av_stand = np.zeros((B, N))
        self.ep_av_jerk = np.zeros((B, N)); self.prev_av_acc = np.zeros((B, N))
        self.ep_dist = np.zeros((B, N))
        self.last_eff_action = np.zeros((B, N), dtype=int)
        self.cache_valid = False
        return self.state()

    def _fix_overlaps(self, b):
        """Nudge vehicles forward until no two overlap in the same lane."""
        for _ in range(50):
            moved = False
            for l in range(-1, self.cfg.n_lanes):
                ids = np.nonzero(self.lane[b] == l)[0]
                if len(ids) < 2:
                    continue
                order = ids[np.argsort(self.x[b, ids])]
                for a, c2 in zip(order[:-1], order[1:]):
                    if self.x[b, c2] - self.x[b, a] < 15:
                        self.x[b, c2] = (self.x[b, a] + 15) % self.cfg.road_len
                        moved = True
            if not moved:
                break

    # ------------------------------------------------------------------ actions
    def valid_action_mask(self):
        c, N = self.cfg, self.N
        m = np.ones((self.B, N, N_ACTIONS), dtype=bool)
        lane = self.lane[:, :N]
        free = self.lc_rem[:, :N] == 0
        m[:, :, LEFT] = free & (lane + 1 <= c.n_lanes - 1)
        m[:, :, RIGHT] = free & (lane - 1 >= 0)
        dead = ~self.alive[:, :N]
        m[dead] = False
        m[dead, IDLE] = True
        return m

    # ------------------------------------------------------------------ step
    def step(self, actions: np.ndarray):
        """actions: int array [B, N].  Invalid actions execute as IDLE."""
        c, B, N, V = self.cfg, self.B, self.N, self.V
        rng = self.rng
        valid = self.valid_action_mask()
        a = np.where(np.take_along_axis(valid, actions[..., None], -1)[..., 0], actions, IDLE)
        self.last_eff_action = a.copy()
        # ---------------- AV decisions
        acc = np.zeros((B, V))
        acc[:, :N] = ACTION_ACC[a]
        start_left = (a == LEFT) & self.alive[:, :N]
        start_right = (a == RIGHT) & self.alive[:, :N]
        # ---------------- human decisions: IDM + MOBIL
        occ = self._occupancy()
        dxm = self._pair_dx()
        own = self.leader_follower(self.lane, dxm, occ)
        lgap, lv = own['lgap'], own['lv']
        inlc = self.lc_rem > 0
        if inlc.any():   # conservative: also respect leader in target lane
            tg = self.leader_follower(self.tgt, dxm, occ)
            use = inlc & (tg['lgap'] < lgap)
            lgap = np.where(use, tg['lgap'], lgap); lv = np.where(use, tg['lv'], lv)
        h_acc = self.idm(self.v, lv, lgap, self.v0, self.T, self.amax, self.bcomf)
        h_acc += c.human_noise * rng.standard_normal((B, V))
        if c.waves:
            tt = self.t * c.dt
            for li, vid in enumerate(self.wave_ids):
                vref = 19 + 9 * np.sin(2 * np.pi * tt / 24.0 + self.wave_phase[:, li])
                hard = (self.t >= self.wave_brake_t[:, li]) & (self.t < self.wave_brake_t[:, li] + 6)
                vref = np.where(hard, 4.0, vref)
                a_w = np.clip(0.8 * (vref - self.v[:, vid]), -6.0, 2.0)
                h_acc[:, vid] = np.minimum(a_w, h_acc[:, vid])
        h_acc = np.clip(h_acc, -8.0, self.amax)
        acc[:, N:] = h_acc[:, N:]
        h_alive = self.alive[:, N:]
        self.ep_h_hardbrake += ((h_acc[:, N:] < -4.0) & h_alive).sum(1)
        self.ep_h_speed += (self.v[:, N:] * h_alive).sum(1)
        self.ep_h_steps += h_alive.sum(1)
        self.ep_av_hardbrake += (a == BRAKE) & self.alive[:, :N]
        self.ep_av_stand += (self.v[:, :N] < 1.0) & self.alive[:, :N]
        h_left, h_right = self._mobil(own, dxm, occ, h_acc)
        # ---------------- start lane changes
        sl = np.zeros((B, V), dtype=bool); sr = np.zeros((B, V), dtype=bool)
        sl[:, :N] = start_left; sr[:, :N] = start_right
        sl[:, N:] = h_left[:, N:]; sr[:, N:] = h_right[:, N:] & ~h_left[:, N:]
        if c.waves:
            sl[:, self.wave_ids] = False; sr[:, self.wave_ids] = False
        st = (sl | sr) & (self.lc_rem == 0) & self.alive
        d = np.where(sl, 1, -1)
        self.tgt = np.where(st, self.lane + d, self.tgt)
        self.lc_dir = np.where(st, d, self.lc_dir)
        self.lc_rem = np.where(st, c.lc_steps, self.lc_rem)
        self.lc_cool = np.where(st, 6, np.maximum(self.lc_cool - 1, 0))
        # ---------------- integrate
        h = c.dt / c.substeps
        crashed_now = np.zeros((B, V), dtype=bool)
        fault_now = np.zeros((B, V), dtype=bool)
        x_before = self.x.copy()
        for _ in range(c.substeps):
            self.v = np.clip(self.v + acc * h, 0.0, c.v_max) * self.alive
            self.x = (self.x + self.v * h) % c.road_len
            moving = self.lc_rem > 0
            self.y = np.where(moving, self.y + self.lc_dir * LANE_W / (c.lc_steps * c.substeps), self.y)
            hit, fault = self._collisions()
            barrier = self._ramp_barrier()
            fault_now |= (fault | barrier) & self.alive & ~crashed_now
            crashed_now |= hit | barrier
            newly = crashed_now & self.alive
            self.alive &= ~newly
        self.lc_rem = np.where(self.lc_rem > 0, self.lc_rem - 1, 0)
        done_lc = (self.lc_rem == 0) & (self.lc_dir != 0)
        self.lane = np.where(done_lc, self.tgt, self.lane)
        self.y = np.where(done_lc, self.lane * LANE_W, self.y)
        self.lc_dir = np.where(done_lc, 0, self.lc_dir)
        self.tgt = np.where(self.lc_rem == 0, self.lane, self.tgt)
        if c.ramp:
            self._ramp_respawn()
        # ---------------- rewards (common task reward for every method)
        av_crash = crashed_now[:, :N]
        was_alive = ~self.ep_crash
        prog = self.dx(x_before[:, :N], self.x[:, :N]).clip(min=0)
        self.ep_dist += prog * was_alive
        r = c.w_speed * (self.v[:, :N] / c.v_max) * self.alive[:, :N]
        r -= c.crash_penalty * av_crash
        r -= c.lc_cost * (start_left | start_right)
        av_acc = ACTION_ACC[a] * self.alive[:, :N]
        jerk = np.abs(av_acc - self.prev_av_acc) * was_alive
        self.ep_av_jerk += jerk
        self.prev_av_acc = av_acc
        if c.w_hardbrake or c.w_jerk:
            r -= c.w_hardbrake * (a == BRAKE) + c.w_jerk * jerk / 7.0
        r = r * was_alive
        n_alive = np.maximum(was_alive.sum(1, keepdims=True), 1)
        team = (r.sum(1, keepdims=True) / n_alive)
        r = ((1 - c.team_mix) * r + c.team_mix * team) * was_alive
        self.ep_crash |= av_crash
        self.ep_fault |= fault_now[:, :N] & av_crash
        self.t += 1
        done = self.t >= c.horizon
        info = dict(crash=av_crash, eff_action=a, start_lc=start_left | start_right,
                    human_crash=crashed_now[:, N:].sum(1))
        return self.state(), r.astype(np.float32), done, info

    def _mobil(self, own, dxm, occ, acc_cur):
        c = self.cfg
        res = []
        for d in (1, -1):
            tl = self.lane + d
            ok = (self.lc_rem == 0) & (self.lc_cool == 0) & self.alive & (tl <= c.n_lanes - 1) & (tl >= 0)
            if not ok[:, self.N:].any():
                res.append(np.zeros_like(ok)); continue
            nb = self.leader_follower(tl, dxm, occ)
            a_new = self.idm(self.v, nb['lv'], nb['lgap'], self.v0, self.T, self.amax, self.bcomf)
            fi = np.maximum(nb['fi'], 0)
            g = lambda arr: np.take_along_axis(arr, fi, -1)
            a_f_new = self.idm(g(self.v), self.v, nb['fgap'], g(self.v0), g(self.T), g(self.amax), g(self.bcomf))
            # follower's current acceleration (its leader would be i's new leader)
            a_f_old = self.idm(g(self.v), nb['lv'], nb['fgap'] + nb['lgap'] + self.length,
                               g(self.v0), g(self.T), g(self.amax), g(self.bcomf))
            a_f_new = np.where(nb['has_f'], a_f_new, 0.0)
            a_f_old = np.where(nb['has_f'], a_f_old, 0.0)
            safe = (nb['lgap'] > 2.0) & (nb['fgap'] > 2.0) & (a_f_new > -4.0)
            bias = 0.1 if d == -1 else -0.1                 # keep-right rule
            incentive = a_new - acc_cur + self.polite * (a_f_new - a_f_old) + bias
            thr = 0.3
            if c.ramp and d == 1:
                on_r = self.lane == -1
                urgency = np.clip(1 - (c.ramp_end - self.x) / (c.ramp_end - c.ramp_start), 0, 1)
                incentive = np.where(on_r, incentive + 1.0 + 4.0 * urgency, incentive)
            go = ok & safe & (incentive > thr) & (self.rng.random(ok.shape) < 0.5)
            res.append(go)
        return res[0], res[1]

    def _collisions(self):
        """Returns (crashed[b,v], at_fault[b,v]).  Fault (RSS-style): the vehicle
        that is changing lanes into the other is at fault; otherwise the rear
        vehicle is at fault."""
        dxm = self._pair_dx()
        half = (self.length[:, :, None] + self.length[:, None, :]) / 2
        dy = np.abs(self.y[:, :, None] - self.y[:, None, :])
        both = self.alive[:, :, None] & self.alive[:, None, :]
        hit = (np.abs(dxm) < half) & (dy < WIDTH) & both
        hit &= ~np.eye(self.V, dtype=bool)[None]
        lc_i = (self.lc_rem > 0)[:, :, None]
        lc_j = (self.lc_rem > 0)[:, None, :]
        rear_i = dxm > 0                                   # j is ahead of i -> i is the rear vehicle
        fault_ij = (lc_i & ~lc_j) | (~(lc_i ^ lc_j) & rear_i)
        return hit.any(-1), (hit & fault_ij).any(-1)

    def _ramp_barrier(self):
        if not self.cfg.ramp:
            return np.zeros((self.B, self.V), dtype=bool)
        on_r = (self.lane == -1) & (self.lc_rem == 0)
        past = self.x + self.length / 2 >= self.cfg.ramp_end
        out = on_r & past & self.alive
        # humans stop at the end instead of crashing (IDM obstacle), clamp position
        hum = out & ~self.is_av[None]
        self.x = np.where(hum, self.cfg.ramp_end - self.length / 2 - 0.01, self.x)
        self.v = np.where(hum, 0.0, self.v)
        return out & self.is_av[None]

    def _ramp_respawn(self):
        c = self.cfg
        on_ramp = (self.lane == -1) & self.alive & ~self.is_av[None]
        for b in range(self.B):
            if on_ramp[b].sum() >= c.ramp_humans_target:
                continue
            entry_free = not np.any(self.alive[b] & (self.lane[b] == -1) &
                                    (np.abs(self.dx(c.ramp_start + 5, self.x[b])) < 20))
            if not entry_free:
                continue
            far = np.abs(self.dx(self.x[b, :self.N].mean(), self.x[b])) > 200
            cand = np.nonzero(far & (self.lane[b] == 0) & (self.lc_rem[b] == 0) & self.alive[b] & ~self.is_av)[0]
            if c.waves:
                cand = cand[~np.isin(cand, self.wave_ids)]
            if len(cand) == 0:
                continue
            vid = self.rng.choice(cand)
            self.x[b, vid] = c.ramp_start + 5; self.lane[b, vid] = -1; self.tgt[b, vid] = -1
            self.y[b, vid] = -LANE_W; self.v[b, vid] = 18.0

    # ------------------------------------------------------------------ state export
    def state(self) -> Dict[str, np.ndarray]:
        """Physical state arrays consumed by labelling / observation builders."""
        return dict(x=self.x, y=self.y, v=self.v, lane=self.lane, tgt=self.tgt, lc_rem=self.lc_rem,
                    lc_dir=self.lc_dir, alive=self.alive, length=self.length, is_av=self.is_av,
                    t=self.t)
