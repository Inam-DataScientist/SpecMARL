"""Method presets.  Every learned method shares the same network sizes, PPO
hyper-parameters, training budget and the same *task* reward; methods differ
only in how the specification enters learning/execution.  This is the
ablation grid requested by the reviewers (reward shaping alone, automaton
state alone, both, constrained RL, shielded RL, and the full method)."""
from dataclasses import dataclass, asdict, replace


@dataclass(frozen=True)
class Method:
    name: str
    central_critic: bool = True      # MAPPO (True) vs IPPO (False)
    aut_obs: bool = False            # automaton states in the observation (AS)
    penalty: float = 0.0             # fixed reward penalty per violation (RS)
    shaping: float = 0.0             # DFA potential-based shaping coefficient
    lagrangian: bool = False         # PPO-Lagrangian on per-requirement costs
    shield: str = 'none'             # none | independent | coordinated
    rule_based: bool = False         # IDM/MOBIL controller (no learning)
    distill: float = 0.0             # shield distillation: push policy mass onto shield-allowed actions

    def to_dict(self):
        return asdict(self)


METHODS = {m.name: m for m in [
    # classical control
    Method('idm_mobil', rule_based=True),
    Method('idm_mobil_shield', rule_based=True, shield='coordinated'),
    # unconstrained MARL
    Method('ippo', central_critic=False),
    Method('mappo'),
    # existing ways of injecting specifications (prior work, multi-agent versions)
    Method('mappo_rs', penalty=1.0),                                   # reward shaping only
    Method('mappo_as', aut_obs=True),                                  # automaton state only
    Method('mappo_rs_as', aut_obs=True, penalty=1.0),                  # = TVT LC-POPM, multi-agent
    Method('mappo_lag', lagrangian=True),                              # constrained MARL
    Method('mappo_shield', shield='coordinated'),                      # shielded MARL
    # full method and ablations
    Method('specmarl', aut_obs=True, shaping=1.0, lagrangian=True, shield='coordinated', distill=0.5),
    Method('specmarl_nodistill', aut_obs=True, shaping=1.0, lagrangian=True, shield='coordinated'),
    Method('specmarl_noshield', aut_obs=True, shaping=1.0, lagrangian=True),
    Method('specmarl_indep', aut_obs=True, shaping=1.0, lagrangian=True, shield='independent', distill=0.5),
    Method('specmarl_noshape', aut_obs=True, lagrangian=True, shield='coordinated', distill=0.5),
    Method('specmarl_noas', shaping=1.0, lagrangian=True, shield='coordinated', distill=0.5),
    Method('specmarl_nolag', aut_obs=True, shaping=1.0, shield='coordinated', distill=0.5),
    Method('specmarl_ippo', central_critic=False, aut_obs=True, shaping=1.0, lagrangian=True,
           shield='coordinated', distill=0.5),
]}

MAIN_METHODS = ['idm_mobil', 'idm_mobil_shield', 'ippo', 'mappo', 'mappo_rs', 'mappo_as', 'mappo_rs_as',
                'mappo_lag', 'mappo_shield', 'specmarl']
ABLATIONS = ['specmarl', 'specmarl_nodistill', 'specmarl_noshield', 'specmarl_indep', 'specmarl_noshape', 'specmarl_noas',
             'specmarl_nolag', 'specmarl_ippo']
