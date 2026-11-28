import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from specmarl.logic.ltl import (parse, to_str, compile_dfa, equivalent, safety_equivalent,
                                winning_region, evaluate_trace, try_parse, mutate, FALSE)


def test_parse_roundtrip():
    for s in ['G | ! SOC ! SLC', 'G | ! IL LD < LW / 2', 'G | ! & PP TG < MTG ! AI',
              'G | ! PP F OS == TS', 'G & U KL SGA F ACC', 'G | ! TTC<TTCM F[2] | BR ! TTC<TTCM']:
        f = parse(s)
        assert equivalent(f, parse(to_str(f))), s


def test_equivalence_detects_paraphrase():
    assert equivalent(parse('G | ! A B'), parse('G -> A B'))
    assert equivalent(parse('G & A B'), parse('& G A G B'))
    assert not equivalent(parse('G | ! A B'), parse('G | A ! B'))
    assert not equivalent(parse('F A'), parse('G A'))


def test_bounded_response_is_safety_and_deterministic():
    f = parse('G | ! TTC<TTCM F[2] | BR ! TTC<TTCM')
    d = compile_dfa(f)
    assert d.check_deterministic() and d.is_safety()
    # hazard for 3 consecutive steps without braking -> bad prefix at step 3
    hz = ['TTC<TTCM']
    assert evaluate_trace(f, [hz, hz])[1] is False
    assert evaluate_trace(f, [hz, hz, hz])[1] is True
    assert evaluate_trace(f, [hz, hz, hz + ['BR']])[1] is False
    # the response must happen within the deadline: shield can always brake
    W = winning_region(d, ['BR'])
    assert W[d.init]


def test_shieldability_classification():
    blind = compile_dfa(parse('G | ! SOC ! SLC'))
    assert winning_region(blind, ['SLC'])[blind.init]
    # obligation discharged only by an uncontrollable atom -> not shieldable
    gap = compile_dfa(parse('G | ! MRQ F[2] GOK'))
    assert not winning_region(gap, ['BR'])[gap.init]


def test_invalid_syntax():
    assert try_parse('G | ! SOC') is None
    assert try_parse('G | ! SOC ! SLC extra') is None
    assert try_parse('< TG MTG') is None


def test_mutation_changes_semantics():
    rng = np.random.default_rng(0)
    f = parse('G | ! & PP TG < MTG ! AI')
    changed = sum(not equivalent(f, mutate(f, rng)) for _ in range(20))
    assert changed >= 15


if __name__ == '__main__':
    for k, v in list(globals().items()):
        if k.startswith('test_'):
            v(); print('ok', k)
