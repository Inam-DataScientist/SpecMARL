"""Temporal-logic core: parsing, finite-trace semantics, DFA compilation,
semantic equivalence and safety-game (shield) synthesis.

Design decisions (these answer the formal-semantics review comments):

* Formulas are interpreted over *finite* traces (episodes).  Unbounded
  ``F``/``U`` keep the standard LTLf meaning for NL->LTL evaluation, but all
  specifications that are used for control are required to be **safety
  properties**: every response obligation carries an explicit deadline
  ``F[k]`` (k decision steps).  For safety properties a finite episode
  satisfies the specification iff it contains no *bad prefix*; this is exactly
  what the DFA monitor detects, so there is no ambiguity about acceptance on
  finite episodes and no need for Buechi acceptance at all.
* Automata are built by formula progression (Bacchus & Kabanza, 2000) over the
  explicit alphabet 2^AP.  The result is deterministic and complete by
  construction (no epsilon moves, exactly one successor per letter), which can
  be verified with :func:`DFA.check_deterministic`.
* Atoms may be Boolean propositions (``PP``) or comparison atoms
  (``TG < MTG``); comparison atoms are normalised into a single canonical name
  (``TG<MTG``) that the labelling function evaluates.

Syntax accepted by :func:`parse` (prefix, whitespace separated, i.e. the
"canonical" format of the ADAS NL2LTL corpus)::

    phi := ATOM | ! phi | & phi phi | | phi phi | -> phi phi | <-> phi phi
         | X phi | G phi | F phi | U phi phi | R phi phi
         | F[k] phi | G[k] phi | true | false
    ATOM := IDENT [CMP EXPR]        CMP in < <= > >= == !=
    EXPR := TERM (ARITH TERM)*      ARITH in / * + -   ; TERM := IDENT | NUMBER
"""
from __future__ import annotations

import itertools
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

# --------------------------------------------------------------------------
# AST: hashable tuples so that formulas can be used directly as DFA states.
# ('T',) ('F',) ('ap',name) ('nap',name) ('and',fs) ('or',fs)
# ('X',a) ('G',a) ('Fe',a) ('U',a,b) ('R',a,b) ('Fb',k,a) ('Gb',k,a)
# ('not',a) only appears before NNF conversion.
# --------------------------------------------------------------------------
TRUE = ('T',)
FALSE = ('F',)

UNARY = {'!', 'X', 'G', 'F'}
BINARY = {'&', '|', 'U', 'R', '->', '<->', 'W'}
CMP = {'<', '<=', '>', '>=', '==', '!='}
ARITH = {'/', '*', '+', '-'}
BOUNDED_RE = re.compile(r'^([FG])\[(\d+)\]$')
NUM_RE = re.compile(r'^-?\d+(\.\d+)?$')


class LTLSyntaxError(ValueError):
    pass


def _is_operator(tok: str) -> bool:
    return tok in UNARY or tok in BINARY or bool(BOUNDED_RE.match(tok)) or tok in ('true', 'false')


def normalize_atom(text: str) -> str:
    """Canonical atom name: remove whitespace, e.g. 'TG < MTG' -> 'TG<MTG'."""
    return re.sub(r'\s+', '', text)


def tokenize(s: str) -> List[str]:
    s = s.replace('(', ' ').replace(')', ' ').replace(',', ' ')
    return s.split()


def parse(s: str):
    """Parse a prefix (canonical) formula string into an NNF AST."""
    toks = tokenize(s)
    if not toks:
        raise LTLSyntaxError('empty formula')
    pos = 0

    def term():
        nonlocal pos
        if pos >= len(toks):
            raise LTLSyntaxError('unexpected end in arithmetic expression')
        t = toks[pos]
        if _is_operator(t) or t in CMP or t in ARITH:
            raise LTLSyntaxError(f'expected identifier/number, got {t!r}')
        pos += 1
        return t

    def atom():
        nonlocal pos
        name = term()
        if pos < len(toks) and toks[pos] in CMP:
            op = toks[pos]; pos += 1
            expr = [term()]
            while pos < len(toks) and toks[pos] in ARITH:
                expr.append(toks[pos]); pos += 1
                expr.append(term())
            return ('ap', normalize_atom(name + op + ''.join(expr)))
        if NUM_RE.match(name):
            raise LTLSyntaxError(f'number {name} used as proposition')
        return ('ap', name)

    def formula():
        nonlocal pos
        if pos >= len(toks):
            raise LTLSyntaxError('unexpected end of formula')
        t = toks[pos]
        m = BOUNDED_RE.match(t)
        if m:
            pos += 1
            k = int(m.group(2))
            a = formula()
            return ('Fb', k, a) if m.group(1) == 'F' else ('Gb', k, a)
        if t == 'true':
            pos += 1; return TRUE
        if t == 'false':
            pos += 1; return FALSE
        if t in UNARY:
            pos += 1
            a = formula()
            return {'!': ('not', a), 'X': ('X', a), 'G': ('G', a), 'F': ('Fe', a)}[t]
        if t in BINARY:
            pos += 1
            a = formula(); b = formula()
            if t == '&':
                return ('and', (a, b))
            if t == '|':
                return ('or', (a, b))
            if t == '->':
                return ('or', (('not', a), b))
            if t == '<->':
                return ('and', (('or', (('not', a), b)), ('or', (('not', b), a))))
            if t == 'U':
                return ('U', a, b)
            if t == 'R':
                return ('R', a, b)
            if t == 'W':   # weak until: a W b == b R (a | b)
                return ('R', b, ('or', (a, b)))
        if t in CMP or t in ARITH:
            raise LTLSyntaxError(f'misplaced operator {t!r}')
        return atom()

    ast = formula()
    if pos != len(toks):
        raise LTLSyntaxError(f'trailing tokens: {toks[pos:]}')
    return nnf(ast)


def try_parse(s: str):
    try:
        return parse(s)
    except (LTLSyntaxError, RecursionError):
        return None


# ------------------------------- NNF + smart constructors ----------------

def mk_and(items: Iterable) -> tuple:
    out = set()
    for it in items:
        if it == FALSE:
            return FALSE
        if it == TRUE:
            continue
        if it[0] == 'and':
            out |= set(it[1])
        else:
            out.add(it)
    for it in out:  # p & !p
        if it[0] == 'ap' and ('nap', it[1]) in out:
            return FALSE
    if not out:
        return TRUE
    if len(out) == 1:
        return next(iter(out))
    return ('and', frozenset(out))


def mk_or(items: Iterable) -> tuple:
    out = set()
    for it in items:
        if it == TRUE:
            return TRUE
        if it == FALSE:
            continue
        if it[0] == 'or':
            out |= set(it[1])
        else:
            out.add(it)
    for it in out:
        if it[0] == 'ap' and ('nap', it[1]) in out:
            return TRUE
    if not out:
        return FALSE
    if len(out) == 1:
        return next(iter(out))
    return ('or', frozenset(out))


def nnf(f, neg: bool = False):
    op = f[0]
    if op == 'T':
        return FALSE if neg else TRUE
    if op == 'F':
        return TRUE if neg else FALSE
    if op == 'ap':
        return ('nap', f[1]) if neg else f
    if op == 'nap':
        return ('ap', f[1]) if neg else f
    if op == 'not':
        return nnf(f[1], not neg)
    if op in ('and', 'or'):
        kids = [nnf(k, neg) for k in f[1]]
        is_and = (op == 'and') != neg
        return mk_and(kids) if is_and else mk_or(kids)
    if op == 'X':
        return ('X', nnf(f[1], neg))           # finite traces: see eps() note
    if op == 'G':
        return ('Fe', nnf(f[1], True)) if neg else ('G', nnf(f[1]))
    if op == 'Fe':
        return ('G', nnf(f[1], True)) if neg else ('Fe', nnf(f[1]))
    if op == 'U':
        return ('R', nnf(f[1], True), nnf(f[2], True)) if neg else ('U', nnf(f[1]), nnf(f[2]))
    if op == 'R':
        return ('U', nnf(f[1], True), nnf(f[2], True)) if neg else ('R', nnf(f[1]), nnf(f[2]))
    if op == 'Fb':
        return ('Gb', f[1], nnf(f[2], True)) if neg else ('Fb', f[1], nnf(f[2]))
    if op == 'Gb':
        return ('Fb', f[1], nnf(f[2], True)) if neg else ('Gb', f[1], nnf(f[2]))
    raise ValueError(f'unknown node {op}')


def atoms(f) -> FrozenSet[str]:
    op = f[0]
    if op in ('ap', 'nap'):
        return frozenset([f[1]])
    if op in ('T', 'F'):
        return frozenset()
    if op in ('and', 'or'):
        return frozenset().union(*[atoms(k) for k in f[1]])
    if op in ('X', 'G', 'Fe', 'not'):
        return atoms(f[1])
    if op in ('U', 'R'):
        return atoms(f[1]) | atoms(f[2])
    if op in ('Fb', 'Gb'):
        return atoms(f[2])
    raise ValueError(op)


def to_str(f) -> str:
    """Prefix serialisation (round-trips through :func:`parse`)."""
    op = f[0]
    if op == 'T':
        return 'true'
    if op == 'F':
        return 'false'
    if op == 'ap':
        return f[1]
    if op == 'nap':
        return '! ' + f[1]
    if op in ('and', 'or'):
        kids = sorted(to_str(k) for k in f[1])
        sym = '&' if op == 'and' else '|'
        s = kids[-1]
        for k in reversed(kids[:-1]):
            s = f'{sym} {k} {s}'
        return s
    if op == 'X':
        return 'X ' + to_str(f[1])
    if op == 'G':
        return 'G ' + to_str(f[1])
    if op == 'Fe':
        return 'F ' + to_str(f[1])
    if op == 'U':
        return f'U {to_str(f[1])} {to_str(f[2])}'
    if op == 'R':
        return f'R {to_str(f[1])} {to_str(f[2])}'
    if op == 'Fb':
        return f'F[{f[1]}] {to_str(f[2])}'
    if op == 'Gb':
        return f'G[{f[1]}] {to_str(f[2])}'
    raise ValueError(op)


# ------------------------------- semantics --------------------------------

def progress(f, true_atoms: FrozenSet[str]):
    """One-step formula progression: phi holds on (sigma . w) iff progress(phi, sigma) holds on w."""
    op = f[0]
    if op in ('T', 'F'):
        return f
    if op == 'ap':
        return TRUE if f[1] in true_atoms else FALSE
    if op == 'nap':
        return FALSE if f[1] in true_atoms else TRUE
    if op == 'and':
        return mk_and(progress(k, true_atoms) for k in f[1])
    if op == 'or':
        return mk_or(progress(k, true_atoms) for k in f[1])
    if op == 'X':
        return f[1]
    if op == 'G':
        return mk_and([progress(f[1], true_atoms), f])
    if op == 'Fe':
        return mk_or([progress(f[1], true_atoms), f])
    if op == 'U':
        return mk_or([progress(f[2], true_atoms), mk_and([progress(f[1], true_atoms), f])])
    if op == 'R':
        return mk_and([progress(f[2], true_atoms), mk_or([progress(f[1], true_atoms), f])])
    if op == 'Fb':
        k, a = f[1], f[2]
        now = progress(a, true_atoms)
        return now if k == 0 else mk_or([now, ('Fb', k - 1, a)])
    if op == 'Gb':
        k, a = f[1], f[2]
        now = progress(a, true_atoms)
        return now if k == 0 else mk_and([now, ('Gb', k - 1, a)])
    raise ValueError(op)


def eps(f) -> bool:
    """Does the residual formula accept the empty suffix (end of episode)?
    Strong LTLf reading: pending eventualities / next obligations fail,
    pending invariants succeed."""
    op = f[0]
    if op == 'T':
        return True
    if op in ('F', 'ap', 'nap', 'X', 'Fe', 'U', 'Fb'):
        return False
    if op in ('G', 'R', 'Gb'):
        return True
    if op == 'and':
        return all(eps(k) for k in f[1])
    if op == 'or':
        return any(eps(k) for k in f[1])
    raise ValueError(op)


def evaluate_trace(f, trace: Sequence[Iterable[str]]) -> Tuple[bool, bool]:
    """Returns (satisfied_LTLf, has_bad_prefix)."""
    cur = f
    for letter in trace:
        cur = progress(cur, frozenset(letter))
        if cur == FALSE:
            return False, True
    return eps(cur), False


# ------------------------------- DFA ---------------------------------------

@dataclass
class DFA:
    atoms: Tuple[str, ...]              # bit i of a letter index <-> atoms[i]
    states: List[tuple]                 # residual formulas
    delta: List[List[int]]              # delta[q][letter]
    init: int
    accepting: List[bool]               # LTLf acceptance at end of trace
    reject_sink: Optional[int]          # index of the FALSE state (bad prefix)
    accept_sink: Optional[int]          # index of the TRUE state
    dist_to_violation: List[int] = field(default_factory=list)  # BFS, inf=10**9

    @property
    def n_states(self) -> int:
        return len(self.states)

    def letter(self, true_atoms: Iterable[str]) -> int:
        s = set(true_atoms)
        return sum(1 << i for i, a in enumerate(self.atoms) if a in s)

    def step(self, q: int, true_atoms: Iterable[str]) -> int:
        return self.delta[q][self.letter(true_atoms)]

    def check_deterministic(self) -> bool:
        n_letters = 1 << len(self.atoms)
        return all(len(row) == n_letters and all(0 <= t < self.n_states for t in row)
                   for row in self.delta)

    def is_safety(self) -> bool:
        """True if the formula is in the syntactic safety fragment (no
        unbounded F/U after NNF).  For such formulas a finite episode is judged
        by the bad-prefix (monitor) semantics: it satisfies the specification
        iff the reject sink is never reached; pending bounded obligations at
        truncation are reported separately as 'pending', never as satisfied."""
        return is_syntactic_safety(self.states[self.init])


def is_syntactic_safety(f) -> bool:
    op = f[0]
    if op in ('Fe', 'U'):
        return False
    if op in ('T', 'F', 'ap', 'nap'):
        return True
    if op in ('and', 'or'):
        return all(is_syntactic_safety(k) for k in f[1])
    if op in ('X', 'G'):
        return is_syntactic_safety(f[1])
    if op == 'R':
        return is_syntactic_safety(f[1]) and is_syntactic_safety(f[2])
    if op in ('Fb', 'Gb'):
        return is_syntactic_safety(f[2])
    raise ValueError(op)


def compile_dfa(f, atom_order: Optional[Sequence[str]] = None, max_states: int = 5000) -> DFA:
    aps = tuple(atom_order) if atom_order is not None else tuple(sorted(atoms(f)))
    missing = atoms(f) - set(aps)
    if missing:
        raise ValueError(f'atoms {missing} not in atom_order')
    letters = [frozenset(a for i, a in enumerate(aps) if (L >> i) & 1) for L in range(1 << len(aps))]
    index: Dict[tuple, int] = {f: 0}
    states = [f]
    delta: List[List[int]] = []
    i = 0
    while i < len(states):
        cur = states[i]
        row = []
        for L in letters:
            nxt = progress(cur, L)
            if nxt not in index:
                if len(states) >= max_states:
                    raise RuntimeError('DFA state explosion')
                index[nxt] = len(states)
                states.append(nxt)
            row.append(index[nxt])
        delta.append(row)
        i += 1
    acc = [eps(s) for s in states]
    rej = index.get(FALSE)
    accs = index.get(TRUE)
    # backward BFS distance to the reject sink (min #letters to a bad prefix)
    INF = 10 ** 9
    dist = [INF] * len(states)
    if rej is not None:
        preds: Dict[int, set] = {q: set() for q in range(len(states))}
        for q, row in enumerate(delta):
            for t in row:
                preds[t].add(q)
        dist[rej] = 0
        frontier = [rej]
        while frontier:
            nf = []
            for t in frontier:
                for p in preds[t]:
                    if dist[p] == INF:
                        dist[p] = dist[t] + 1
                        nf.append(p)
            frontier = nf
    return DFA(aps, states, delta, 0, acc, rej, accs, dist)


def equivalent(f1, f2, max_states: int = 5000) -> bool:
    """LTLf language equivalence by synchronous exploration of the two
    progression automata over the union alphabet."""
    aps = sorted(atoms(f1) | atoms(f2))
    letters = [frozenset(a for i, a in enumerate(aps) if (L >> i) & 1) for L in range(1 << len(aps))]
    seen = {(f1, f2)}
    stack = [(f1, f2)]
    while stack:
        a, b = stack.pop()
        if eps(a) != eps(b):
            return False
        for L in letters:
            pair = (progress(a, L), progress(b, L))
            if pair not in seen:
                if len(seen) > max_states:
                    raise RuntimeError('equivalence check exploded')
                seen.add(pair)
                stack.append(pair)
    return True


def safety_equivalent(f1, f2) -> bool:
    """Bad-prefix (monitor) equivalence: both formulas reject exactly the same
    finite prefixes.  Used for control specifications."""
    aps = sorted(atoms(f1) | atoms(f2))
    letters = [frozenset(a for i, a in enumerate(aps) if (L >> i) & 1) for L in range(1 << len(aps))]
    seen = {(f1, f2)}
    stack = [(f1, f2)]
    while stack:
        a, b = stack.pop()
        if (a == FALSE) != (b == FALSE):
            return False
        for L in letters:
            pair = (progress(a, L), progress(b, L))
            if pair not in seen:
                seen.add(pair)
                stack.append(pair)
    return True


# ------------------------------- safety game / shield ----------------------

def winning_region(dfa: DFA, controllable: Iterable[str]) -> List[bool]:
    """Greatest fixed point of the controllable predecessor operator for the
    safety objective 'never reach the reject sink'.

    Turn structure per decision step: the environment fixes the uncontrollable
    atoms (observed state atoms and the already-committed actions of
    higher-priority agents); the agent then fixes its controllable (action)
    atoms.  q is winning iff for every uncontrollable valuation there exists a
    controllable valuation whose successor is again winning."""
    ctrl = set(controllable)
    c_idx = [i for i, a in enumerate(dfa.atoms) if a in ctrl]
    e_idx = [i for i, a in enumerate(dfa.atoms) if a not in ctrl]
    env_letters = [sum(1 << e_idx[j] for j in range(len(e_idx)) if (m >> j) & 1) for m in range(1 << len(e_idx))]
    ctl_letters = [sum(1 << c_idx[j] for j in range(len(c_idx)) if (m >> j) & 1) for m in range(1 << len(c_idx))]
    W = [q != dfa.reject_sink for q in range(dfa.n_states)]
    changed = True
    while changed:
        changed = False
        for q in range(dfa.n_states):
            if not W[q]:
                continue
            ok = all(any(W[dfa.delta[q][e | c]] for c in ctl_letters) for e in env_letters)
            if not ok:
                W[q] = False
                changed = True
    return W


def mutate(f, rng, kind: Optional[str] = None):
    """Controlled translation-error injection used in the end-to-end study.
    kinds: 'drop_conjunct' | 'swap_op' | 'negate_atom' | 'deadline' | 'swap_atom'"""
    kinds = ['drop_conjunct', 'swap_op', 'negate_atom', 'deadline']
    kind = kind or kinds[rng.integers(len(kinds))]
    nodes = []

    def collect(g, path):
        nodes.append((g, path))
        op = g[0]
        if op in ('and', 'or'):
            for i, k in enumerate(sorted(g[1], key=to_str)):
                collect(k, path + (i,))
        elif op in ('X', 'G', 'Fe'):
            collect(g[1], path + (0,))
        elif op in ('U', 'R'):
            collect(g[1], path + (0,)); collect(g[2], path + (1,))
        elif op in ('Fb', 'Gb'):
            collect(g[2], path + (0,))
    collect(f, ())

    def replace(g, path, new):
        if not path:
            return new
        op = g[0]
        i = path[0]
        if op in ('and', 'or'):
            kids = sorted(g[1], key=to_str)
            kids[i] = replace(kids[i], path[1:], new)
            return mk_and(kids) if op == 'and' else mk_or(kids)
        if op in ('X', 'G', 'Fe'):
            return (op, replace(g[1], path[1:], new))
        if op in ('U', 'R'):
            a, b = g[1], g[2]
            return (op, replace(a, path[1:], new), b) if i == 0 else (op, a, replace(b, path[1:], new))
        if op in ('Fb', 'Gb'):
            return (op, g[1], replace(g[2], path[1:], new))
        raise ValueError(op)

    if kind == 'drop_conjunct':
        cands = [(g, p) for g, p in nodes if g[0] in ('and', 'or') and len(g[1]) >= 2]
        if cands:
            g, p = cands[rng.integers(len(cands))]
            kids = sorted(g[1], key=to_str)
            kids.pop(rng.integers(len(kids)))
            new = mk_and(kids) if g[0] == 'and' else mk_or(kids)
            return replace(f, p, new)
        kind = 'negate_atom'
    if kind == 'swap_op':
        cands = [(g, p) for g, p in nodes if g[0] in ('and', 'or')]
        if cands:
            g, p = cands[rng.integers(len(cands))]
            new = mk_or(g[1]) if g[0] == 'and' else mk_and(g[1])
            return replace(f, p, new)
        kind = 'negate_atom'
    if kind == 'deadline':
        cands = [(g, p) for g, p in nodes if g[0] == 'Fb']
        if cands:
            g, p = cands[rng.integers(len(cands))]
            k2 = max(0, g[1] + int(rng.choice([-2, -1, 2, 4])))
            return replace(f, p, ('Fb', k2, g[2]))
        kind = 'negate_atom'
    # negate_atom (fallback)
    cands = [(g, p) for g, p in nodes if g[0] in ('ap', 'nap')]
    g, p = cands[rng.integers(len(cands))]
    new = ('nap', g[1]) if g[0] == 'ap' else ('ap', g[1])
    return replace(f, p, new)
