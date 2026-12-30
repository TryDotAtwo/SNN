"""Check both public scoring paths against replay. No training data required."""
import json
from itertools import product
from counterfactual import Rule, all_deltas, best_rewrites, log_scores


def verify():
    # A nontrivial permutation and a proper nonconstant contraction distinguish
    # segment products from permutation inverses. Nonzero terminal reward.
    keys = [2, 0, 1, 0, 2, 1, 0, 2, 1, 1]
    current = {0: 1, 1: 2, 2: 0}
    options = {k: range(4) for k in current}
    terminal = (3, 1, -1)
    def replay(table, local):
        s = r = 0
        for t, k in enumerate(keys):
            f, c = local(t, table[k])
            r += c[s]
            s = f[s]
        return r + terminal[s]
    cases = 0
    for m in [(2, 2, 2), (0, 0, 1)]:
        def local(t, opt):
            return [(1, 2, 0), (2, 0, 1), m, (0, 1, 2)][opt], (t-opt, -t, opt+t)
        loss, d = all_deltas(keys, current, options, local, terminal)
        assert loss == replay(current, local)
        for k in current:
            for a in options[k]:
                assert d[k, a] == replay({**current, k: a}, local) - loss
                cases += 1

    # Repeated address across a hard boundary, nonuniform evidence, masks.
    labels = [1, 0, 2, 1, 2, 0, 1, 0, 2, 1]
    H = 1 + max(labels)
    _, score = log_scores(H, len(keys))
    starts = {0, 6}
    weight = [score[y+1]-score[y] if i != 4 else 0 for i, y in enumerate(labels)]
    def reward(rules):
        s = r = 0
        for i, k in enumerate(keys):
            if i in starts:
                s = 0
            p = rules[k]
            r += weight[i] * (p.emit(s) == labels[i])
            s = p.advance(s)
        return r
    # Cover every possible type of old transition at each of the three
    # interacting addresses. No search over architectures or corpus.
    choices = [Rule(f, a, b) for f, a, b in product(range(4), range(H), range(H))]
    for codes in product(range(4), repeat=len(current)):
        rules = {k: Rule(f, k, (k+1) % H) for k, f in enumerate(codes)}
        predicted = best_rewrites(keys, labels, weight, rules, starts)
        base = reward(rules)
        for k in current:
            gain, p = predicted[k]
            assert gain == reward({**rules, k: p}) - base
            assert gain == max(reward({**rules, k: r}) for r in choices) - base
            cases += 1
    return {"replay_comparisons": cases, "all_equal": True}


if __name__ == "__main__":
    print(json.dumps(verify()))
