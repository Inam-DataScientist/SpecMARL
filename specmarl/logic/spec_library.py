"""Task Specification Document (TSD) for the multi-agent driving study.

Each requirement has
  * ``nl``       - the natural-language requirement (input to the translator),
  * ``formula``  - the reference formula over *abstract* propositions, in the
                   canonical prefix syntax used by the NL2LTL corpus,
  * ``scope``    - 'local' (one agent) or 'pair' (ordered agent pair i,j),
  * ``grounding``- a list of substitutions abstract -> concrete atoms.  The
                   grounded specification is the conjunction of all instances.
                   Grounding is fixed, human-authored and part of the TSD (like
                   the proposition whitelist); the translator only produces the
                   abstract formula.
  * ``rule``     - the traffic rule / safety source it operationalises, so that
                   violations can be reported per rule.

Concrete atom naming
  local state atoms : PP, TG<MTG, TTC<TTCM, OS>TS, SOCL, SOCR, ONR, REN, MRQ
  local action atoms: AI, BR, SLCL, SLCR
  pair (i,j)        : X@I / X@J refer to the local atom X of agent i / j;
                      SLN, J2L, J2R, LAG, GOK are oriented pair state atoms.
Thresholds (MTG, TTCM, ...) are documented in ``ScenarioConfig``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

LOCAL_STATE_ATOMS = ['PP', 'TG<MTG', 'TTC<TTCM', 'OS>TS', 'SOCL', 'SOCR', 'ONR', 'REN', 'MRQ', 'UG']
ACTION_ATOMS = ['AI', 'BR', 'HB', 'SLCL', 'SLCR']
PAIR_STATE_ATOMS = ['SLN', 'J2L', 'J2R', 'LAG', 'GOK']


@dataclass
class Requirement:
    id: str
    nl: str
    formula: str
    scope: str
    grounding: List[Dict[str, str]]
    rule: str
    symmetric: bool = False
    scenarios: Optional[List[str]] = None      # None = all scenarios
    paraphrases: List[str] = field(default_factory=list)


TSD: List[Requirement] = [
    Requirement(
        id='R1', scope='local',
        nl='Never start a lane change toward a side whose zone is occupied, i.e. a vehicle is in the blind spot or the safe distance to the leader or follower in the target lane is not met.',
        formula='G | ! SOC ! SLC',
        grounding=[{'SOC': 'SOCL', 'SLC': 'SLCL'}, {'SOC': 'SOCR', 'SLC': 'SLCR'}],
        rule='Lane change must not disturb traffic in the target lane (PRC RTSL Impl. Reg. Art. 44); ISO 34502 lane-change/cut-in class',
        paraphrases=['Do not initiate a lane change toward a side whose blind spot is occupied.',
                     'If a vehicle is close in the adjacent lane, refrain from changing into that lane.']),
    Requirement(
        id='R2', scope='local',
        nl='Do not accelerate while the own speed exceeds the speed limit.',
        formula='G | ! OS > TS ! AI',
        grounding=[{}],
        rule='Posted speed limit (PRC RTSL Art. 42)',
        paraphrases=['Whenever the vehicle is faster than the target speed, never press the accelerator.']),
    Requirement(
        id='R3', scope='local',
        nl='When a preceding vehicle is present and the time gap is below the minimum time gap, do not accelerate.',
        formula='G | ! & PP TG < MTG ! AI',
        grounding=[{}],
        rule='Safe following distance (PRC RTSL Art. 43); ISO 34502 car-following class',
        paraphrases=['Never accelerate if the time headway to the car ahead is shorter than the minimum.']),
    Requirement(
        id='R4', scope='local',
        nl='Whenever the time-to-collision with the preceding vehicle drops below the threshold, '
           'brake within 1 second unless the hazard has cleared.',
        formula='G | ! TTC < TTCM F[2] | BR ! TTC < TTCM',
        grounding=[{}],
        rule='Bounded reaction time (1 s, cf. UN R157 ALKS / RSS response time)',
        paraphrases=['If time to collision becomes critical, the vehicle must start braking within two decision steps.']),
    Requirement(
        id='R6', scope='local',
        nl='Whenever the distance to the preceding vehicle is below the RSS safe distance, brake hard.',
        formula='G | ! UG HB',
        grounding=[{}],
        rule='RSS safe longitudinal distance (Shalev-Shwartz et al. 2017); PRC RTSL Art. 43',
        paraphrases=['If the gap to the vehicle ahead is smaller than the safe distance, the vehicle must brake hard.']),
    Requirement(
        id='R5', scope='local', scenarios=['merge'],
        nl='Never remain on the on-ramp when its end is near.',
        formula='G ! & ONR REN',
        grounding=[{}],
        rule='Acceleration-lane merging; ISO 34502 merge class',
        paraphrases=['The vehicle must have left the acceleration lane before reaching its end.']),
    Requirement(
        id='C1', scope='pair', symmetric=True,
        nl='Two automated vehicles that are close to each other must not start lane changes into the same target lane at the same time.',
        formula='G ! & & SLCI SLCJ STLN',
        grounding=[{'SLCI': 'SLCL@I', 'SLCJ': 'SLCL@J', 'STLN': 'SLN'},
                   {'SLCI': 'SLCR@I', 'SLCJ': 'SLCR@J', 'STLN': 'SLN'},
                   {'SLCI': 'SLCL@I', 'SLCJ': 'SLCR@J', 'STLN': 'J2L'},
                   {'SLCI': 'SLCR@I', 'SLCJ': 'SLCL@J', 'STLN': 'J2R'}],
        rule='Conflicting simultaneous lane changes (PRC RTSL Impl. Reg. Art. 44, mutual consideration)',
        paraphrases=['Nearby automated cars must never begin changing into the same lane simultaneously.']),
    Requirement(
        id='C2', scope='pair', scenarios=['merge'],
        nl='If another automated vehicle requests to merge from the ramp and this vehicle is its lag vehicle, '
           'then within 1 second this vehicle must brake, unless the gap is already sufficient or the request has ended.',
        formula='G | ! & & MRQJ LAGIJ ! GOKIJ F[2] | | BRI GOKIJ ! MRQJ',
        grounding=[{'MRQJ': 'MRQ@J', 'LAGIJ': 'LAG', 'GOKIJ': 'GOK', 'BRI': 'BR@I'}],
        rule='Cooperative merging / zipper courtesy; ISO 34502 merge class',
        paraphrases=['A lag vehicle must yield to a merging automated vehicle within one second.']),
]

TSD_BY_ID = {r.id: r for r in TSD}


def requirements_for(scenario: str) -> List[Requirement]:
    return [r for r in TSD if r.scenarios is None or scenario in r.scenarios]


def substitute(formula: str, mapping: Dict[str, str]) -> str:
    """Token-level substitution of abstract atoms.  Comparison atoms such as
    'TG < MTG' are first fused into a single token by the parser, so the
    substitution is applied on the parsed AST."""
    from .ltl import parse, to_str
    from .ltl import normalize_atom
    ast = parse(formula)

    def sub(f):
        op = f[0]
        if op in ('ap', 'nap'):
            return (op, mapping.get(f[1], f[1]))
        if op in ('T', 'F'):
            return f
        if op in ('and', 'or'):
            return (op, frozenset(sub(k) for k in f[1]))
        if op in ('X', 'G', 'Fe'):
            return (op, sub(f[1]))
        if op in ('U', 'R'):
            return (op, sub(f[1]), sub(f[2]))
        if op in ('Fb', 'Gb'):
            return (op, f[1], sub(f[2]))
        raise ValueError(op)
    return sub(ast)
