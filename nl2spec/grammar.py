"""Incremental grammar for canonical prefix LTL: given a token prefix, the set
of admissible next tokens (operators, whitelisted propositions, comparison and
arithmetic symbols, numbers, end-of-sequence)."""
from typing import Iterable, List, Set

UNARY = ['!', 'G', 'F', 'X']
BINARY = ['&', '|', 'U', 'R', '->']
CMP = ['<', '<=', '>', '>=', '==', '!=']
ARITH = ['/', '*', '+', '-']
EOS = '<eos>'


def bounded_ops(max_k=8):
    return [f'F[{k}]' for k in range(max_k + 1)] + [f'G[{k}]' for k in range(max_k + 1)]


class Grammar:
    def __init__(self, props: Iterable[str], numbers: Iterable[str] = ('2', '5', '0.5', '0.8'), bounded=True):
        self.props = sorted(set(props))
        self.numbers = list(numbers)
        self.unary = UNARY + (bounded_ops() if bounded else [])

    def vocab(self) -> List[str]:
        return self.unary + BINARY + CMP + ARITH + self.props + self.numbers

    def allowed(self, prefix: List[str]) -> Set[str]:
        need = 1           # formulas still required
        state = 'F'        # F: expect formula; A: after identifier; T: expect term; E: after term
        for tok in prefix:
            if state in ('A', 'E'):
                if state == 'A' and tok in CMP:
                    state = 'T'; continue
                if state == 'E' and tok in ARITH:
                    state = 'T'; continue
                state = 'F'          # atom finished, token starts the next formula
            if state == 'T':
                if tok in self.props or tok in self.numbers:
                    state = 'E'; continue
                return set()
            # state == 'F'
            if need == 0:
                return set()
            if tok in self.unary:
                continue
            if tok in BINARY:
                need += 1; continue
            if tok in self.props:
                need -= 1; state = 'A'; continue
            return set()
        out: Set[str] = set()
        if state == 'T':
            return set(self.props) | set(self.numbers)
        if state == 'A':
            out |= set(CMP)
        if state == 'E':
            out |= set(ARITH)
        if need == 0 and state in ('A', 'E'):
            out.add(EOS)
        if need > 0:
            out |= set(self.unary) | set(BINARY) | set(self.props)
        return out
