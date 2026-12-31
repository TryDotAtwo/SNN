"""Depth-two raw syntax acquisition without enumerating precedence orders.

Known arbitrary learned operation tables. Exact SCC implication closure and
minimax policy on partial observable comparison constraints. Query/answer
cost is actual bytes (or caller's same-unit nonnegative cost). No invented
prior, no executed external observations.
"""
from operator_syntax_fit import *
from dataclasses import dataclass

@dataclass(frozen=True)
class Probe:
    pair:tuple
    raw:bytes
    answers:tuple # bit 0 shift target raw, bit1 reduce target raw
    cost:tuple # query+response cost, each possible outcome

def raw_probe(M,L,raw,pair,*,record_cap=None,deadline=float('inf'),cost=None):
    """A pair-isolating actual raw likelihood: every legal lexical path
    is a two-op flat expression for this same ordered pair, and all
    left outputs agree and all right outputs agree (distinct).
    Raw tokenization need NOT be unique.
    """
    G,H=L.forest(raw,record_cap=record_cap,deadline=deadline)
    if not G:return None
    a,b=pair;T=M.tables;C=M.C;A=tuple(v for x,v in M.atoms);out=set()
    for e in G:
        if e.ops!=(a,b)or len(e.args)!=3 or any(type(x)is not int for x in e.args):return None
        x,y,z=(A[i]for i in e.args);left=T[b][T[a][x*C+y]*C+z];right=T[a][x*C+T[b][y*C+z]]
        out.add((right,left))
        if len(out)>1:return None
    x,y=next(iter(out))
    if x==y:return None
    answers=M.base.outputs[x],M.base.outputs[y]
    W=tuple(len(raw)+len(v)if cost is None else cost(raw,v)for v in answers)
    if any(type(v)is not int or v<0 for v in W):raise ValueError('same-unit query+answer cost')
    return Probe(pair,raw,answers,W)

def pareto_probe(A,p):
    if any(all(x<=y for x,y in zip(q.cost,p.cost))for q in A):return A
    return [q for q in A if not all(x<=y for x,y in zip(p.cost,q.cost))]+[p]

def probe_menu(M,*,attempt_cap=None,forest_records=None,deadline=float('inf'),cost=None):
    """All candidate direct raw concat of three atom spellings and
    two operator spellings, semantic witness pairs only. Actual valid
    lexical paths checked. Resource refusal never fake accessibility.
    """
    L=Lexicon([x for x,v in M.atoms],[x for x,T in M.ops],M.group);T=M.tables;C=M.C;W=conflicts(T,C);R={k:[]for k in W};n=refused=0;complete=True
    for a,b in sorted(W):
        seen=set()
        for A,B,D in product(M.atoms,repeat=3):
            if perf_counter()>=deadline or(attempt_cap is not None and n>=attempt_cap):complete=False;break
            x,y,z=A[1],B[1],D[1]
            if T[b][T[a][x*C+y]*C+z]==T[a][x*C+T[b][y*C+z]]:continue
            raw=A[0]+M.ops[a][0]+B[0]+M.ops[b][0]+D[0]
            if raw in seen:continue
            seen.add(raw);n+=1
            try:p=raw_probe(M,L,raw,(a,b),record_cap=forest_records,deadline=deadline,cost=cost)
            except (Refuse,RecursionError):refused+=1;complete=False;continue
            if p is not None:R[a,b]=pareto_probe(R[a,b],p)
        if perf_counter()>=deadline or(attempt_cap is not None and n>=attempt_cap):complete=False;break
    return {k:tuple(sorted(v,key=lambda p:(p.cost,p.raw,p.answers)))for k,v in R.items()},dict(complete=complete,attempts=n,resource_refused=refused,essential_pairs=len(W),accessible=sum(bool(v)for v in R.values()),pareto_probes=sum(map(len,R.values())),scope='finite direct three-atom/two-op raw concat menu; not all possible raw experiments')

def closure(K,W,R):
    """Forced bits iff only one feasible SCC weak-order extension.
    Adding entailed bits does not change the feasible representative set.
    """
    A=dict(R)
    if constraint_graph(K,A)is None:return None
    for k in W:
        if k in A:continue
        F0=constraint_graph(K,{**A,k:0})is not None;F1=constraint_graph(K,{**A,k:1})is not None
        if not(F0 or F1):raise AssertionError('feasible partial comparison')
        if F0!=F1:A[k]=int(F1)
    return tuple(sorted(A.items()))

def minimax(K,W,menu,R=(),*,state_cap=None,deadline=float('inf')):
    """Exact worst query+answer cost over the declared pair probe menu
    if complete. Does not enumerate weak order rankings/semantic types.
    Each chosen query is executed at most once; closure shrinks as
    knowledge increases. Caps have explicit robust fallback/unknown.
    """
    W=tuple(sorted(W));start=closure(K,W,R)
    if start is None:raise ValueError('inconsistent observed comparison')
    H={};A={};visits=0;inf=float('inf')
    def fallback(s):
        D=dict(s);un=[k for k in W if k not in D]
        if not un:return 0,None
        C=[min(menu.get(k,()),key=lambda p:(max(p.cost),p.raw),default=None)for k in un]
        if any(x is None for x in C):return inf,None
        # Query every remaining accessible bit (skipping future forced
        # bits only saves cost); worst cost additively bounded.
        return sum(max(p.cost)for p in C),min(C,key=lambda p:(max(p.cost),p.raw))
    def dp(s):
        nonlocal visits
        if s in H:return H[s]
        if perf_counter()>=deadline or(state_cap is not None and visits>=state_cap):raise Refuse('symbolic policy state cap/deadline')
        visits+=1;D=dict(s);un=[k for k in W if k not in D]
        if not un:H[s]=0;A[s]=None;return 0
        upper,p0=fallback(s);best=upper;choice=p0
        for k in un:
            P=menu.get(k,())
            if not P:continue
            S=[closure(K,W,{**D,k:r})for r in(0,1)]
            if any(x is None for x in S):raise AssertionError('unforced query outcomes')
            V=[dp(x)for x in S]
            for p in P:
                v=max(c+u for c,u in zip(p.cost,V))
                if v<best or(v==best and choice is not None and p.raw<choice.raw):best=v;choice=p
        H[s]=best;A[s]=choice;return best
    try:
        v=dp(start);return dict(complete=True,identifiable=v!=inf,worst_cost=None if v==inf else v,lower=None if v==inf else v,upper=None if v==inf else v,first=A[start],states=visits,policy=A,initial_forced=sum(k in dict(start)for k in W),scope='exact minimax in declared pair-isolating raw probe menu')
    except (Refuse,RecursionError):
        upper,p=fallback(start);D=dict(start);un=[k for k in W if k not in D];lower=min((max(q.cost)for k in un for q in menu.get(k,())),default=0)
        return dict(complete=False,identifiable=None,worst_cost=None,lower=lower,upper=None if upper==inf else upper,first=p,states=visits,policy=None,initial_forced=sum(k in D for k in W),scope='resource refusal; fallback query-all only if every unresolved bit accessible')

def actual_policy_cost(P,M,menu,R=()):
    """Replay abstract deterministic oracle outcomes of a frozen source
    model (not external data) and verify every query's actual raw law.
    """
    if not P['complete']or not P['identifiable']:raise ValueError('complete policy')
    W=tuple(sorted(conflicts(M.tables,M.C)));K=len(M.ops);s=closure(K,W,R);cost=0;n=0
    while (q:=P['policy'][s])is not None:
        r=int(M.priority.reduce(*q.pair));V,_=M.counts(q.raw)
        if not sum(V)or V[M.base.outputs.index(q.answers[r])]!=sum(V):raise AssertionError('actual raw probe law')
        cost+=q.cost[r];n+=1;s=closure(K,W,{**dict(s),q.pair:r})
    if any(k not in dict(s)for k in W):raise AssertionError('incomplete terminal syntax')
    if cost>P['worst_cost']:raise AssertionError('robust query price')
    return dict(actual_bytes=cost,probes=n,learned_comparisons=dict(s))

