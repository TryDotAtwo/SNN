"""Frozen paired reasoning evaluator (no generation, import-time I/O or fitting).

Use a complete independent generator receipt and root's preregistered actual
CP checks, exact same conditional answer interface as Phase270. Whole pair
results are returned only if both members finish; refused work is partial.
The only answer operations are exact stopped raw-string mass and all-string
MAP. No binary normalization or output-length assumption.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
import hashlib
from paired_reasoning_contrast import Pair, input_key, oracle
from phase234_query_library import decode as read_qg
from phase194_joint_local import read_local
from raw_typed_answer import Bare
from phase190_structural_direct import features
from predictive_state_operations import Work, ticks, Refused


@dataclass(frozen=True)
class Expert:
    name: str
    cp: bytes
    conditional: object
    answer_dictionary: tuple
    # Callable actual raw frame -> complete proper AnswerRow.
    def row(self, source, query, work):
        return self.conditional(source, query, work)


def decode_frozen(qg, direct, prior, graph):
    """Exact existing contextual decoders; no new model or answer dictionary.

    qg is the full accepted JQG2, direct its actual inner JDL1. prior and graph
    are actual pre-contrast matched-input JXL3 checkpoints. Physical *answer*
    fee relative to the same base uses these contextual inner code lengths;
    query library is shared and irrelevant to this conditional task.
    """
    if read_qg(qg)[0] != direct:
        raise ValueError("actual accepted full CP not same frozen answer")
    inp0, B = read_local(prior)
    if not isinstance(B,Bare):raise ValueError("actual matched prior must be constant Bare")
    inp1, (S,k,n,R,B1) = read_local(direct)
    inp2, G = read_local(graph)
    if not inp0 == inp1 == inp2:
        raise ValueError("different input-model context")
    if not B.answers == B1.answers == G.answers or B.default != B1.default:
        raise ValueError("actual same embedded answer prior/dictionary")
    def direct_row(a,b,W):
        return R[int(features(S,a,b,W).get(k,0)>n)]
    return (
        Expert("matched_prior",prior,B.row,B.answers),
        Expert("accepted_direct",direct,direct_row,B.answers),
        Expert("frozen_graph",graph,G.row,G.answers),
    )


def evaluate(pairs, expected_strata, experts, *, bits, record_cap, seconds):
    """Root calls exactly once on the sealed paired source.

    expected_strata: ordered (depth, expected pair count) tuple from freeze.
    CP bytes already verified against freeze before this call. Work/refusal at
    a pair leaves earlier complete pair stats unchanged, no dropped examples.
    Score both paired golds, exact all-string MAP, proper stopped NLL and
    direct paired NLL gain against known common old. Report one physical fee
    per CP and total paid gain, not a fictitious fee per pair/stratum.
    """
    if type(bits) is not int or bits < 2 or len(experts) != 3:
        raise ValueError("fixed score grid and matched comparators required")
    if tuple(e.name for e in experts) != ("matched_prior","accepted_direct","frozen_graph"):
        raise ValueError("actual frozen experts")
    R=dict(expected_strata)
    if len(R) != len(expected_strata) or any(type(n) is not int or n<0 for n in R.values()):
        raise ValueError("actual expected pair counts")
    # Complete source contract checked independently of every model.
    from collections import Counter
    X=Counter();sign=Counter();first=Counter()
    H=hashlib.sha256()
    seen=set()
    for p in pairs:
        if not isinstance(p,Pair):
            raise ValueError("actual paired source")
        a,b=p.first,p.second
        if (a.depth!=b.depth or a.depth not in R or a.query!=b.query or
            a.source==b.source or Counter(a.source)!=Counter(b.source) or
            Counter(a.source.split())!=Counter(b.source.split()) or
            {a.answer,b.answer}!={b"True",b"False"}):
            raise ValueError("contrast invariant")
        for c in (a,b):
            if oracle(c.source,c.query)!=(c.answer,c.depth):
                raise ValueError("independent actual text oracle")
            k=input_key(c.source,c.query)
            if k in seen:
                raise ValueError("new source repeated")
            seen.add(k);H.update(k)
            H.update(hashlib.sha256(c.answer).digest())
        X[a.depth]+=1
        sign[a.depth]+=int(b" is not " not in a.query)
        first[a.depth]+=int(a.answer==b"True")
    if any(X[d]!=n for d,n in R.items()):
        return {"complete":False,"reason":"incomplete paired source",
                "source_pairs_by_depth":dict(X)}
    if any(n%2 or sign[d]!=n//2 or first[d]!=n//2 for d,n in R.items()):
        raise ValueError("frozen balanced query sign and member presentation")
    # Each stratum, expert: pairs, correct, both, neither, nll lo/hi,
    # gain vs prior lo/hi, strict preference of the true member response
    # on its own input (both members' true probability > swapped input).
    A={(d,e.name):[0]*9 for d in R for e in experts}
    W=Work(2**63-1,record_cap,seconds)
    reason=None
    for p in pairs:
        d=p.first.depth
        try:
            rows=tuple(tuple(e.row(c.source,c.query,W)
                             for c in (p.first,p.second)) for e in experts)
            P=tuple(tuple(r.prob(e.answer_dictionary,c.answer)
                          for r,c in zip(v,(p.first,p.second)))
                    for v,e in zip(rows,experts))
            if any(not 0<x<=1 for v in P for x in v):
                raise ValueError("actual proper positive full answer law")
            staged=[]
            for e,v,q in zip(experts,rows,P):
                ok=tuple(r.map(e.answer_dictionary)==c.answer
                         for r,c in zip(v,(p.first,p.second)))
                z=tuple(ticks(1/x,bits) for x in q)
                g=tuple(ticks(x/y,bits) for x,y in zip(q,P[0]))
                directional=(q[0]>v[1].prob(e.answer_dictionary,p.first.answer) and
                             q[1]>v[0].prob(e.answer_dictionary,p.second.answer))
                staged.append([1,sum(ok),int(all(ok)),int(not any(ok)),
                   sum(x[0] for x in z),sum(x[1] for x in z),
                   sum(x[0] for x in g),sum(x[1] for x in g),int(directional)])
        except (Refused,MemoryError,RecursionError) as exc:
            reason=str(exc);break
        for e,r in zip(experts,staged):
            T=A[d,e.name]
            for i,x in enumerate(r):T[i]+=x
    scale=1<<bits
    def receipt(T):
        n,c,b,z,l,h,g,G,v=T
        return {"pairs":n,"cases":2*n,"correct":c,"both_correct":b,
                "neither_correct":z,"both_probability_directions":v,
                "accuracy":c/(2*n) if n else None,
                "both_correct_rate":b/n if n else None,
                "paired_NLL_bits":[l/scale,h/scale],
                "paired_NLL_per_pair":[l/(n*scale),h/(n*scale)] if n else None,
                "raw_gain_vs_matched_prior_bits":[g/scale,G/scale]}
    totals={}
    for e in experts:
        T=[sum(A[d,e.name][i] for d in R) for i in range(9)]
        fee=8*(len(e.cp)-len(experts[0].cp))
        totals[e.name]=dict(receipt(T),answer_CP_bytes=len(e.cp),
            incremental_answer_CP_bits=fee,
            paid_gain_vs_matched_prior_bits=[T[6]/scale-fee,T[7]/scale-fee])
    return {"scope":"FROZEN custom opposite-entailment paired contrast; conditional answer only; no fit or reuse for selection; exact full stopped answer NLL and all-string MAP",
            "complete":reason is None and all(A[d,experts[0].name][0]==n for d,n in R.items()),
            "reason":reason,"source_receipt_sha256":H.hexdigest(),
            "source_pairs_by_depth":dict(X),"positive_queries_by_depth":dict(sign),
            "true_first_by_depth":dict(first),
            "by_depth":{d:{e.name:receipt(A[d,e.name]) for e in experts} for d in R},
            "totals":totals,
            "invariant_control":{"both_correct":0,"max_accuracy":0.5,
                 "paired_NLL_lower_per_pair_bits":2,
                 "scope":"deterministic MAP of any same pair-law; fixed difference only labels"}}

