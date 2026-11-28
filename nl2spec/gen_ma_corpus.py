#!/usr/bin/env python
"""Training pairs for the multi-agent TSD requirements (R1-R5, C1, C2).
Paraphrases are expanded with neutral framing templates; the *official* TSD
sentence of each requirement is never put into training (it is the
end-to-end test input).  Output: nl2spec/out/tsd_corpus/{train,test}.jsonl"""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from specmarl.logic.spec_library import TSD

FRAMES = ['{s}', 'Always ensure that {l}', 'The automated vehicle must comply: {l}', 'Requirement: {s}',
          'At every time step, {l}', 'Safety rule - {s}', 'It is mandatory that {l}', 'Make sure that {l}']
EXTRA = {
    'R1': ['Never begin a lane change into a lane whose blind-spot zone is occupied.',
           'Do not start changing lanes if the side zone is occupied or the gaps in the target lane are unsafe.',
           'A lane change must not be started while an object is close on that side.',
           'Whenever the side zone is occupied, the vehicle shall not start changing lanes.'],
    'R2': ['Never accelerate while driving above the speed limit.',
           'If the own speed is greater than the target speed, acceleration is forbidden.',
           'Acceleration must not be applied when the vehicle exceeds the target speed.'],
    'R3': ['If there is a car ahead and the time gap is too small, the vehicle must not accelerate.',
           'Do not speed up while following a preceding vehicle closer than the minimum time gap.',
           'Whenever a leading vehicle exists and the headway is below the minimum, never accelerate.'],
    'R4': ['When time to collision falls below its threshold, braking must begin within two steps unless the risk disappears.',
           'A critical time-to-collision must be answered by braking within one second or by the hazard clearing.',
           'Whenever TTC is critical, within two steps the vehicle brakes or TTC is no longer critical.'],
    'R6': ['When the gap ahead is below the RSS safe distance, the vehicle has to brake hard.',
           'Hard braking is mandatory whenever the following distance is smaller than the safe distance.',
           'If the vehicle is closer to the leader than the safe distance, it must decelerate at full braking.'],
    'R5': ['Do not be on the ramp when the end of the ramp is near.',
           'The vehicle shall never stay in the merging lane close to its end.',
           'Being on the on-ramp near its end is not allowed.'],
    'C1': ['Two close automated vehicles must not simultaneously begin lane changes toward the same lane.',
           'It is forbidden that vehicle i and vehicle j both start a lane change into the same target lane while near each other.',
           'Never let two nearby automated cars initiate lane changes into one target lane at once.'],
    'C2': ['When a ramp vehicle asks to merge and this car is its lag vehicle without a sufficient gap, it must brake within two steps unless the gap becomes sufficient or the request ends.',
           'A lag vehicle has to start braking within one second after a merge request, unless the gap is already enough or the request is withdrawn.',
           'If a merging automated vehicle requests a gap and the lag vehicle has none, the lag vehicle brakes within two steps or the gap opens or the request stops.'],
}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out', 'tsd_corpus')


def lower_first(s):
    return s[0].lower() + s[1:] if s else s


def main(seed=0):
    rng = random.Random(seed)
    os.makedirs(OUT, exist_ok=True)
    train, test = [], []
    for r in TSD:
        for p in r.paraphrases + EXTRA.get(r.id, []):
            for fr in FRAMES:
                train.append({'natural': fr.format(s=p, l=lower_first(p)), 'canonical': r.formula, 'req': r.id})
        test.append({'natural': r.nl, 'canonical': r.formula, 'req': r.id})
    rng.shuffle(train)
    for name, rows in [('train', train), ('test', test)]:
        with open(os.path.join(OUT, f'{name}.jsonl'), 'w') as f:
            for x in rows:
                f.write(json.dumps(x) + '\n')
    print(len(train), 'train /', len(test), 'test ->', OUT)


if __name__ == '__main__':
    main()
