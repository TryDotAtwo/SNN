"""Fresh paired signed-Horn reasoning contrast, source only.

No import-time generation or I/O. Caller freezes source/CP/evaluator/seed plan
before generation; this module takes prior exposure keys but does not read them.
The custom diagnostic uses a restricted fictional PrOntoQA English grammar;
it is not the original generator or a replacement for its official OOD suite.
"""
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
import hashlib
import random
import re

# Fictional predicate/entity vocabulary from official PrOntoQA generator.
NOUNS = ("wumpus", "yumpus", "zumpus", "dumpus", "rompus", "numpus",
         "tumpus", "vumpus", "impus", "jompus")
ENTITIES = ("Fae", "Rex", "Sally", "Max", "Alex", "Sam", "Polly", "Stella", "Wren")
PROPERTIES = ("blue", "red", "brown", "orange", "small", "large", "metallic",
              "wooden", "luminous", "liquid", "transparent", "opaque", "nervous",
              "happy", "feisty", "shy", "bright", "dull", "sweet", "sour",
              "spicy", "bitter", "floral", "fruity", "earthy", "hot", "cold",
              "temperate", "kind", "mean", "angry", "amenable", "aggressive")


@dataclass(frozen=True)
class Case:
    source: bytes
    query: bytes
    answer: bytes
    depth: int


@dataclass(frozen=True)
class Pair:
    first: Case
    second: Case


def _indefinite(w):
    return ("an " if w[0] in "aeiou" and not w.startswith("eu") else "a ") + w


def render_rule(a, b, sign, form):
    """A rule is noun -> noun/property, sign only affects property."""
    assert a in NOUNS and (b in NOUNS or b in PROPERTIES)
    assert form in range(4) and (sign or b in PROPERTIES)
    if form < 2:
        left = a.capitalize() + "es are "
        right = b + "es" if b in NOUNS else ("" if sign else "not ") + b
    else:
        left = ("Each " if form == 2 else "Every ") + a + " is "
        right = _indefinite(b) if b in NOUNS else ("" if sign else "not ") + b
    return left + right + "."


def _parse_substantive(s, plural=False):
    """Independent restricted grammar recognition, not generator inference."""
    if plural:
        if s.endswith("es") and s[:-2] in NOUNS:
            return (s[:-2], True)
    else:
        m = re.fullmatch(r"(a|an) ([a-z]+)", s)
        if m and m[2] in NOUNS:
            # Independent article check (fixed fictional vocabulary, no eu).
            if (m[1] == "an") != (m[2][0] in "aeiou"):
                raise ValueError("incorrect article")
            return (m[2], True)
    if s.startswith("not ") and s[4:] in PROPERTIES:
        return (s[4:], False)
    if s in PROPERTIES:
        return (s, True)
    raise ValueError("not a signed predicate in this grammar")


def oracle(source, query):
    """Parse raw texts independently; return entailed truth answer and depth.

    Reject unknown grammar, contradiction, both-unprovable, absent anchor.
    Exact shortest signed Horn closure per named entity. Generator's symbolic
    worlds and swap indices are never inputs to this oracle.
    """
    rule = defaultdict(set)
    facts = defaultdict(set)
    s = source.decode("ascii")
    q = query.decode("ascii")
    # Precisely one sentence terminator and a single separating space.
    if not s.endswith(".") or not q.startswith("True or false: ") or not q.endswith("."):
        raise ValueError("bad framing")
    for sentence in s[:-1].split(". "):
        m = re.fullmatch(r"(Each|Every) ([a-z]+) is (.+)", sentence)
        if m:
            a = m[2]
            if a not in NOUNS:
                raise ValueError("bad rule antecedent")
            rule[(a, True)].add(_parse_substantive(m[3]))
            continue
        m = re.fullmatch(r"([A-Z][a-z]+)es are (.+)", sentence)
        if m:
            a = m[1].lower()
            if a not in NOUNS:
                raise ValueError("bad plural rule antecedent")
            rule[(a, True)].add(_parse_substantive(m[2], plural=True))
            continue
        m = re.fullmatch(r"([A-Z][a-z]+) is (.+)", sentence)
        if not m or m[1] not in ENTITIES:
            raise ValueError("bad premise")
        facts[m[1]].add(_parse_substantive(m[2]))
    m = re.fullmatch(r"True or false: ([A-Z][a-z]+) is (.+)\.", q)
    if not m or m[1] not in facts:
        raise ValueError("bad/unanchored query")
    goal = _parse_substantive(m[2])
    opposite = (goal[0], not goal[1])
    # Check consistency of every anchored entity, not only queried entity.
    target = None
    for entity, seeds in facts.items():
        distance = {x: 0 for x in seeds}
        todo = deque(seeds)
        while todo:
            x = todo.popleft()
            for y in rule.get(x, ()):
                if y not in distance:
                    distance[y] = distance[x] + 1
                    todo.append(y)
        if any((x[0], not x[1]) in distance for x in distance):
            raise ValueError("contradictory world")
        if entity == m[1]:
            target = distance
    assert target is not None
    if (goal in target) == (opposite in target):
        raise ValueError("query is not uniquely entailed/refuted")
    return (b"True", target[goal]) if goal in target else (b"False", target[opposite])


def make_pair(rng, depth, *, positive_query=None, first_true=None):
    """Two disjoint same-depth chains; switch a single matching layer.

    d=1 switches the antecedents of terminal signed clauses. For d>1 the
    consequent swap is internal. The two edited clauses use the same surface
    form. Remaining rules, fact, query, and order are unchanged. Random premise
    permutation is independent of aliases, goal sign, swap, and member order.
    """
    if not isinstance(depth, int) or isinstance(depth, bool) or not 1 <= depth <= len(NOUNS)//2:
        raise ValueError("depth outside distinct-noun carrier")
    a = rng.sample(NOUNS, 2 * depth)
    a, b = a[:depth], a[depth:]
    p = rng.choice(PROPERTIES)
    e = rng.choice(ENTITIES)
    if positive_query is None:
        positive_query = bool(rng.getrandbits(1))
    if first_true is None:
        first_true = bool(rng.getrandbits(1))
    if type(positive_query) is not bool or type(first_true) is not bool:
        raise ValueError("frozen sign/member order")
    swap = rng.randrange(depth - 1) if depth > 1 else 0
    rows = [(v[j], v[j+1], True) if j < depth-1 else
            (v[j], p, (k==0))
            for j in range(depth) for k, v in enumerate((a,b))]
    other = list(rows)
    i = 2*swap
    x, y = rows[i], rows[i+1]
    if depth == 1:
        other[i], other[i+1] = (y[0], x[1], x[2]), (x[0], y[1], y[2])
    else:
        other[i], other[i+1] = (x[0], y[1], x[2]), (y[0], x[1], y[2])
    forms = [rng.randrange(4) for _ in rows]
    forms[i+1] = forms[i]
    order = list(range(len(rows)))
    rng.shuffle(order)
    # One shared anchor and one shared query; the alternate chain has no
    # premise asserting its starting concept for this entity.
    anchor = e + " is " + _indefinite(a[0]) + "."
    q = ("True or false: " + e + " is " +
         ("" if positive_query else "not ") + p + ".").encode("ascii")
    cases = []
    for world in (rows, other):
        s = (" ".join(render_rule(*world[j], forms[j]) for j in order) +
             " " + anchor).encode("ascii")
        y, d = oracle(s, q)
        if d != depth:
            raise ValueError("oracle depth mismatch")
        cases.append(Case(s, q, y, d))
    c, d = cases
    if (c.query != d.query or c.source == d.source or
        Counter(c.source) != Counter(d.source) or
        Counter(c.source.split()) != Counter(d.source.split()) or
        {c.answer, d.answer} != {b"True", b"False"}):
        raise ValueError("pair contract failed")
    # Presentation order only, not model scoring or sample admission.
    if (c.answer == b"True") != first_true:
        c, d = d, c
    return Pair(c, d)


def input_key(source, query):
    """Exact framed SHA-256 candidate key; collision-safe mode uses bytes too.

    Frozen caller must hash all previous raw INPUTS with this convention.
    Delimiter framing avoids accidental concatenation ambiguity. SHA hit is
    conservatively rejected, so cryptographic collisions do not admit repeats.
    """
    return hashlib.sha256(len(source).to_bytes(8, "big") + source +
                          len(query).to_bytes(8, "big") + query).digest()


def collect(seed, requested, max_attempts, old_input_keys):
    """Generate only on explicit root call after immutable freeze.

    requested: ordered tuple of (depth, pair count). Independent RNG for each
    stratum derived deterministically from frozen seed and stratum ordinal.
    Same rejection rule for ALL strata: BOTH members new or reject whole pair.
    No model access, no target-based selection, no substitution on oracle or
    equality failure. Return explicit complete/partial count; no partial result
    should be advertised as full requested evaluation.
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**256:
        raise ValueError("seed")
    if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 0:
        raise ValueError("attempt cap")
    req = tuple(requested)
    if (len({d for d, _ in req}) != len(req) or
        any(type(d) is not int or not 1 <= d <= len(NOUNS)//2 or
            type(n) is not int or n < 0 or n % 2 for d,n in req)):
        raise ValueError("strata")
    # Caller may keep old input hashes as an on-disk set with __contains__;
    # no source/answer records read here, no data import side effects.
    seen = set()
    out = []
    attempts = 0
    duplicates = 0
    counts = []
    for i, (depth, n) in enumerate(req):
        derived = int.from_bytes(hashlib.sha256(b"paired-contrast-v1" +
                    seed.to_bytes(32, "big") + i.to_bytes(8, "big")).digest(), "big")
        rng = random.Random(derived)
        # Independent balanced sign and true-first presentation schedules,
        # frozen from RNG BEFORE drawing aliases or premises. Duplicate retry
        # keeps the same slot; never selects a model-favorable observation.
        sign = [False]*(n//2) + [True]*(n//2)
        order = [False]*(n//2) + [True]*(n//2)
        rng.shuffle(sign); rng.shuffle(order)
        good = 0
        while good < n and attempts < max_attempts:
            attempts += 1
            pair = make_pair(rng, depth, positive_query=sign[good], first_true=order[good])
            keys = tuple(input_key(c.source, c.query) for c in (pair.first,pair.second))
            if keys[0] == keys[1] or any(k in seen or k in old_input_keys for k in keys):
                duplicates += 1
                continue
            seen.update(keys)
            out.append(pair)
            good += 1
        counts.append((depth, good, n))
    return tuple(out), {"complete": all(g==n for _,g,n in counts),
                        "attempts": attempts, "duplicate_pairs": duplicates,
                        "strata": tuple(counts)}


def independent_pair_counts(scored):
    """Caller supplies exact all-string winner correctness booleans only.

    No tie-breaking rule here: authority is frozen actual evaluator. Report
    counts by pair, never infer independent example confidence from pairing.
    """
    acc = Counter()
    for pair, correct in scored:
        if not isinstance(pair, Pair) or len(correct) != 2 or not all(type(x) is bool for x in correct):
            raise ValueError("bad scoring receipt")
        d = pair.first.depth
        if pair.second.depth != d:
            raise ValueError("stratum mismatch")
        acc[(d,"pairs")] += 1
        acc[(d,"correct")] += sum(correct)
        acc[(d,"both")] += all(correct)
        acc[(d,"neither")] += not any(correct)
    return dict(acc)

