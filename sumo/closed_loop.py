#!/usr/bin/env python
"""Closed-loop SUMO evaluation of a trained policy (sim-to-sim transfer).

The learned policy *drives* the AVs in SUMO through TraCI (speed and lane
commands every 0.5 s; SUMO safety checks and autonomous lane changes are
disabled for the AVs so that the policy - not SUMO - is responsible for
safety).  Background traffic is SUMO's own Krauss/LC2013 model with the
vehicle types of highway.rou.xml (aggressive / cautious / trucks), i.e. a
different human-driver model than the one used for training.

The physical state read from TraCI is written into the same array layout as
the training simulator, so observations, labelling, monitors and the shield
are *identical code*.

Network: highway.net.xml (4 lanes -> 3 lanes lane drop at x=400 m).  The
dropping lane (section1_0) is mapped to lane -1 ("ramp"), the remaining lanes
to 0..2.

  python sumo/closed_loop.py --run runs/highway_specmarl_s0 --sumo_dir <path>/simulation/highwayenv \
       --episodes 50 --out results/sumo/highway_specmarl_s0.json
  python sumo/closed_loop.py --native --sumo_dir ... --out results/sumo/native.json   # SUMO-driven AVs (monitoring only)
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import traci  # noqa: E402

from specmarl.envs.highway_ma import LANE_W, LEFT, RIGHT, ACTION_ACC, make_scenario
from specmarl.envs.spec_env import SpecEnv, label_state
from specmarl.rl.methods import METHODS
from specmarl.shield.shield import shielded_select

DECISION = 0.5
STEP_LEN = 0.1
LANE_DROP_X = 400.0


def to_track(edge, lane_idx, pos):
    if edge == 'section1':
        return pos, lane_idx - 1
    if edge == 'section2':
        return LANE_DROP_X + pos, lane_idx
    return None, None


class SumoBridge:
    def __init__(self, sumo_dir, n_agents, n_humans, seed, gui=False, use_aut_obs=True):
        cfg = make_scenario('highway', n_agents=n_agents, n_humans=n_humans, ramp=True, ramp_start=-1e4,
                            ramp_end=LANE_DROP_X, road_len=1e6, horizon=60)
        self.cfg = cfg
        self.env = SpecEnv(cfg, 1, seed=seed, use_aut_obs=use_aut_obs)
        self.env.reset(seed)
        self.N, self.H = n_agents, n_humans
        self.sumo_dir, self.gui, self.seed = sumo_dir, gui, seed
        self.av_ids = [f'av{i}' for i in range(n_agents)]
        self.lc_rem = np.zeros(n_agents, dtype=int)

    def start(self, warmup=90.0):
        binary = 'sumo-gui' if self.gui else 'sumo'
        traci.start([binary, '-c', os.path.join(self.sumo_dir, 'highway.sumocfg'), '--step-length', str(STEP_LEN),
                     '--seed', str(self.seed), '--collision.action', 'warn', '--collision.check-junctions', 'true',
                     '--no-step-log', 'true', '--no-warnings', 'true'])
        while traci.simulation.getTime() < warmup:
            traci.simulationStep()
        if 'av' not in traci.vehicletype.getIDList():
            traci.vehicletype.copy('DEFAULT_VEHTYPE', 'av')
            traci.vehicletype.setLength('av', 5.0); traci.vehicletype.setMaxSpeed('av', self.cfg.v_max)
            traci.vehicletype.setAccel('av', 2.5); traci.vehicletype.setDecel('av', 6.0)
            traci.vehicletype.setColor('av', (255, 255, 0, 255))
        rng = np.random.default_rng(self.seed)
        for i, vid in enumerate(self.av_ids):
            lane = 1 + (i % 3)
            traci.vehicle.add(vid, 'r_main', typeID='av', departLane=str(lane),
                              departPos=str(40 + 35 * (i // 3) + rng.uniform(0, 5)), departSpeed='22')
        for _ in range(int(2.0 / STEP_LEN)):
            traci.simulationStep()
        for vid in self.av_ids:
            if vid in traci.vehicle.getIDList():
                traci.vehicle.setSpeedMode(vid, 0)       # policy is responsible for longitudinal safety
                traci.vehicle.setLaneChangeMode(vid, 0)  # no autonomous lane changes
        self.crashed = set()

    def read_state(self):
        s = self.env.sim
        V = self.N + self.H
        ids = traci.vehicle.getIDList()
        rows = {}
        for vid in ids:
            x, lane = to_track(traci.vehicle.getRoadID(vid), traci.vehicle.getLaneIndex(vid), traci.vehicle.getLanePosition(vid))
            if x is None:
                continue
            rows[vid] = (x, lane, traci.vehicle.getSpeed(vid), traci.vehicle.getLength(vid),
                         traci.vehicle.getLateralLanePosition(vid))
        s.alive[:] = False
        for i, vid in enumerate(self.av_ids):
            if vid in rows and vid not in self.crashed:
                x, lane, v, L, lat = rows[vid]
                s.x[0, i], s.lane[0, i], s.v[0, i], s.length[0, i] = x, lane, v, L
                s.y[0, i] = lane * LANE_W + lat
                s.alive[0, i] = True
                s.lc_rem[0, i] = self.lc_rem[i]
                s.tgt[0, i] = lane
        ax = np.array([rows[v][0] for v in self.av_ids if v in rows] or [0.0])
        humans = [v for v in rows if v not in self.av_ids]
        humans.sort(key=lambda h: np.min(np.abs(rows[h][0] - ax)))
        for k, vid in enumerate(humans[:self.H]):
            j = self.N + k
            x, lane, v, L, lat = rows[vid]
            s.x[0, j], s.lane[0, j], s.v[0, j], s.length[0, j] = x, lane, v, L
            s.y[0, j] = lane * LANE_W + lat; s.tgt[0, j] = lane; s.lc_rem[0, j] = 0; s.alive[0, j] = True
        s.lc_dir[:] = 0
        self.env.local, self.env.pair = label_state(s)
        self.env.local_true, self.env.pair_true = self.env.local, self.env.pair
        return self.env._obs()

    def apply(self, actions):
        s = self.env.sim
        for i, vid in enumerate(self.av_ids):
            if not s.alive[0, i] or vid not in traci.vehicle.getIDList():
                continue
            a = int(actions[0, i])
            v_new = float(np.clip(s.v[0, i] + ACTION_ACC[a] * DECISION, 0.0, self.cfg.v_max))
            traci.vehicle.setSpeed(vid, v_new)
            if a in (LEFT, RIGHT) and self.lc_rem[i] == 0:
                cur = traci.vehicle.getLaneIndex(vid)
                tgt = cur + (1 if a == LEFT else -1)
                nl = traci.edge.getLaneNumber(traci.vehicle.getRoadID(vid))
                if 0 <= tgt < nl:
                    traci.vehicle.changeLane(vid, tgt, 1.5)
                    self.lc_rem[i] = self.cfg.lc_steps
        self.lc_rem = np.maximum(self.lc_rem - 1, 0)

    def advance(self):
        col = set()
        for _ in range(int(DECISION / STEP_LEN)):
            traci.simulationStep()
            col |= set(traci.simulation.getCollidingVehiclesIDList())
        new = {v for v in col if v in self.av_ids} - self.crashed
        for v in new:
            if v in traci.vehicle.getIDList():
                traci.vehicle.remove(v)
        self.crashed |= new
        return new


def run(args):
    native = args.native
    if not native:
        import torch
        from specmarl.rl.mappo import load_agent
        agent, cfgd = load_agent(args.run, 'cuda' if torch.cuda.is_available() else 'cpu')
        method = METHODS[cfgd['train']['method']]
    else:
        method = METHODS['idm_mobil']
    results = []
    for ep in range(args.episodes):
        br = SumoBridge(args.sumo_dir, args.n_agents, args.n_humans, seed=1000 + ep, gui=args.gui,
                        use_aut_obs=method.aut_obs)
        br.start(args.warmup)
        env = br.env
        env.ctrl.reset(1)
        env.ep = dict(shield_interv=np.zeros((1, br.N)), steps_alive=np.zeros((1, br.N)),
                      speed_sum=np.zeros((1, br.N)), ret=np.zeros((1, br.N)))
        speeds = []
        steps = 0
        prev_lane = None
        for t in range(br.cfg.horizon):
            obs = br.read_state()
            alive = env.sim.alive[:, :br.N].copy()
            if not alive.any():
                break
            if native:
                acts = np.zeros((1, br.N), dtype=int)         # SUMO drives; we only monitor
                for i, vid in enumerate(br.av_ids):
                    if alive[0, i]:
                        traci.vehicle.setSpeedMode(vid, 31); traci.vehicle.setLaneChangeMode(vid, 1621)
                        acc = traci.vehicle.getAcceleration(vid)
                        acts[0, i] = 1 if acc > 0.8 else (3 if acc < -3.5 else (2 if acc < -0.8 else 0))
                        if prev_lane is not None and env.sim.lane[0, i] != prev_lane[i]:   # SUMO lane change observed
                            acts[0, i] = LEFT if env.sim.lane[0, i] > prev_lane[i] else RIGHT
                prev_lane = env.sim.lane[0, :br.N].copy()
            else:
                probs = agent.act_probs(obs)
                mode = method.shield if args.shield is None else args.shield
                acts, _, _ = shielded_select(env, probs, mode, greedy=True)
                br.apply(acts)
            env.ctrl.step(env.local, env.pair, acts, alive)
            speeds.append(env.sim.v[0, :br.N][alive[0]].mean())
            br.advance()
            steps += 1
            if np.all(env.sim.x[0, :br.N][alive[0]] > 760):
                break
        rec = {'collision': float(len(br.crashed) > 0), 'n_crashed': len(br.crashed), 'steps': steps,
               'mean_speed': float(np.mean(speeds)) if speeds else 0.0}
        for rid, cnt in env.ctrl.ep_viol.items():
            rec[f'viol_{rid}'] = float(cnt.sum() > 0)
        rec['viol_any'] = float(any(rec[k] for k in rec if k.startswith('viol_')))
        results.append(rec)
        traci.close()
        print(ep, rec, flush=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    json.dump({'run': args.run, 'native': native, 'episodes': results}, open(args.out, 'w'), indent=1)
    keys = results[0].keys()
    print({k: float(np.mean([r[k] for r in results])) for k in keys})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--run', default=None)
    p.add_argument('--native', action='store_true')
    p.add_argument('--sumo_dir', required=True)
    p.add_argument('--episodes', type=int, default=50)
    p.add_argument('--n_agents', type=int, default=4)
    p.add_argument('--n_humans', type=int, default=16)
    p.add_argument('--warmup', type=float, default=90.0)
    p.add_argument('--shield', default=None)
    p.add_argument('--gui', action='store_true')
    p.add_argument('--out', required=True)
    run(p.parse_args())
