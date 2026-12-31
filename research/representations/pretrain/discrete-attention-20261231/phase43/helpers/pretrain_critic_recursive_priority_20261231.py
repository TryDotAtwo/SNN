"""Independent finite recursive-priority winner-assignment reference.
No data. Strictly shrinking nonempty child spans, fixed input-only
within-rule first successful decomposition order, literal priority,
always-total concatenation/ref output. This is a small exact checker,
not the target-conditioned compiler or physical timing claim.
"""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
import random

# A pattern/output token is (kind,value), kind=0 literal, kind=1 ref.
@dataclass(frozen=True)
class Rule:
    source: tuple
    output: tuple
    def __post_init__(self):
        ids=tuple(v for k,v in self.source if k==1)
        assert self.source and ids==tuple(range(len(ids)))
        assert all(k in (0,1) for k,v in self.source+self.output)
        assert all(k==0 or 0<=v<len(ids) for k,v in self.output)
    @property
    def children(self):
        return sum(k for k,v in self.source)

def matches(rule,x):
    """Canonical increasing endpoint order, all nonempty strict children."""
    p=rule.source
    def visit(i,j,C):
        if i==len(p):
            if j==len(x):yield C
            return
        k,v=p[i];rem=len(p)-i-1
        if k==0:
            if j<len(x) and x[j]==v:yield from visit(i+1,j+1,C)
        else:
            for h in range(j+1,len(x)-rem+1):
                if h-j<len(x):yield from visit(i+1,h,C+(x[j:h],))
    yield from visit(0,0,())

def emit(rule,C):
    return tuple(a for k,v in rule.output for a in ((v,) if k==0 else C[v]))

def support(lits,rules,examples):
    """All contiguous strict subspans potentially inspected by any rule."""
    X={x[i:j] for x in examples for i in range(len(x)) for j in range(i+1,len(x)+1)}
    ok=set();V={}
    for x in sorted(X,key=lambda x:(len(x),x)):
        if x in lits:ok.add(x);continue
        D=[]
        for r,R in enumerate(rules):
            for C in matches(R,x):
                if all(y in ok for y in C):
                    D.append((r,C));break
        V[x]=tuple(D)
        if D:ok.add(x)
    return ok,V

def constrain(Z,r,others):
    """Canonical transitive closure of precedence, or None on a cycle."""
    Z=list(Z);n=len(Z)
    for s in others:
        if s==r:continue
        if Z[s]>>r&1:return None
        add=Z[s]|(1<<s)
        for h in range(n):
            if h==r or Z[h]>>r&1:Z[h]|=add
    return tuple(Z)

def topological(Z):
    R=set(range(len(Z)));O=[]
    while R:
        r=min(i for i in R if not any(Z[j]>>i&1 for j in R))
        R.remove(r);O.append(r)
    return tuple(O)

def relevant(lits,rules,V,examples):
    """Winner variables reachable through any REF; ignored children
    affect only order-independent support. Repeated raw spans share a variable."""
    A=set()
    def go(x):
        if x in lits or x in A:return
        A.add(x)
        for r,C in V[x]:
            for k,j in rules[r].output:
                if k:go(C[j])
    for x in examples:go(x)
    return tuple(sorted(A,key=lambda x:(len(x),x)))

def winner_search(lits,rules,examples,node_cap=None,all_assignments=False):
    """Exact existence (or full relevant winner assignments) by child DAG.
    Cap is honest unresolved, never false infeasibility."""
    assert all(x for x in examples) and all(x for x in lits)
    assert all(isinstance(y,tuple) for y in (*lits.values(),*examples.values()))
    ok,V=support(lits,rules,examples);n=len(rules)
    if any(x not in ok or x in lits and lits[x]!=y for x,y in examples.items()):
        return dict(status='infeasible',nodes=0,assignments=(),variables=())
    X=relevant(lits,rules,V,examples);Y=dict(lits);W={};sol={};nodes=0;cap=False
    def visit(i,Z):
        nonlocal nodes,cap
        if node_cap is not None and nodes>=node_cap:cap=True;return False
        nodes+=1
        if i==len(X):
            assert all(Y[x]==y for x,y in examples.items())
            q=tuple(W[x] for x in X);sol[q]=topological(Z)
            return not all_assignments
        x=X[i];D=V[x];R0=tuple(r for r,C in D)
        for r,C in D:
            # Ignored child may not be an output variable.
            y=emit(rules[r],tuple(Y.get(c,()) for c in C))
            if x in examples and y!=examples[x]:continue
            T=constrain(Z,r,R0)
            if T is None:continue
            Y[x]=y;W[x]=r
            stop=visit(i+1,T)
            del Y[x];del W[x]
            if stop:return True
        return False
    visit(0,(0,)*n)
    status='feasible' if sol and (not all_assignments or not cap) else 'unresolved' if cap else 'infeasible'
    return dict(status=status,nodes=nodes,assignments=tuple(sol),orders=tuple(sol.values()),variables=X,
                support_size=len(ok),complete=not cap)

def direct(lits,rules,order,xs):
    """Independent exhaustive-order evaluator. Match by compositions
    of whole input length across source tokens, no support precompiler."""
    win={}
    @lru_cache(None)
    def f(x):
        if x in lits:return lits[x]
        for r in order:
            R=rules[r];m=len(R.source)
            # Source length allocation lex order == canonical endpoints.
            L=[(1,) if k==0 else range(1,len(x)) for k,v in R.source]
            for S in product(*L):
                if sum(S)!=len(x):continue
                j=0;C=[];good=True
                for (k,v),d in zip(R.source,S):
                    y=x[j:j+d];j+=d
                    if k:
                        z=f(y)
                        if z is None:good=False;break
                        C.append(z)
                    elif y!=(v,):good=False;break
                if good:
                    win[x]=r
                    return emit(R,C)
        return None
    return {x:f(x) for x in xs},win

def exhaustive(lits,rules,examples,X):
    V={}
    for O in permutations(range(len(rules))):
        # Evaluate every relevant variable even if current parent doesn't visit it.
        Y,W=direct(lits,rules,O,set(examples)|set(X))
        if all(Y[x]==y for x,y in examples.items()):
            q=tuple(W[x] for x in X);V[q]=O
    return V

def selftest():
    lit=lambda x:(0,x);ref=lambda j:(1,j)
    # Parent's explicit recursive unknown-child failure: r,s,t order
    # vs s,r,t, all strict children; literals only a,c.
    L={(0,):(10,),(2,):(20,)}
    R=(Rule((ref(0),lit(3)),(ref(0),)),Rule((ref(0),lit(1),lit(3)),(lit(30),)),
       Rule((ref(0),lit(1)),(ref(0),ref(0))))
    E={(2,1):(20,20),(0,1,3):(30,)}
    assert direct(L,R,(0,1,2),E)[0][(0,1,3)]==(10,10)
    assert direct(L,R,(1,0,2),E)[0]==E
    Z=winner_search(L,R,E,all_assignments=True);assert set(Z['assignments'])==set(exhaustive(L,R,E,Z['variables']))
    assert Z['status']=='feasible'
    # Repeated same raw subspan on multiple roots, empty outputs,
    # ambiguity within a pattern resolved by fixed first success.
    L={(0,):(),(1,):(1,),(2,):(2,)}
    R=(Rule((ref(0),ref(1)),(ref(1),ref(0),ref(1))), Rule((ref(0),lit(2)),(ref(0),)),
       Rule((lit(0),ref(0)),()), Rule((ref(0),ref(1)),(ref(0),)))
    Y,_=direct(L,R,(2,1,0,3),((0,1,2),(1,2),(0,1,2,1)))
    E={x:y for x,y in Y.items() if y is not None}
    Z=winner_search(L,R,E,all_assignments=True);assert set(Z['assignments'])==set(exhaustive(L,R,E,Z['variables']))
    rng=random.Random(90117);checks=0;comparisons=0;ns=0;max_vars=0;feasible=infeasible=0
    for trial in range(180):
        A=range(3);L={(a,):tuple(rng.randrange(3)for _ in range(rng.randrange(3))) for a in A if rng.randrange(4)}
        R=[]
        for _ in range(rng.randrange(2,6)):
            p=[];k=0
            for j in range(rng.randrange(2,4)):
                if rng.randrange(2):p.append(ref(k));k+=1
                else:p.append(lit(rng.randrange(3)))
            out=tuple(ref(rng.randrange(k)) if k and rng.randrange(2) else lit(rng.randrange(3)) for _ in range(rng.randrange(4)))
            R.append(Rule(tuple(p),out))
        # Build small observed query sets independently of solver.
        E0=set(tuple(rng.randrange(3)for _ in range(rng.randrange(1,5))) for _ in range(4))
        O=list(range(len(R)));rng.shuffle(O);Y,_=direct(L,R,O,E0)
        E={x:y for x,y in Y.items() if y is not None}
        if not E:continue
        if trial%3==0:
            x=min(E);E[x]=E[x]+(9,)
        Z=winner_search(L,R,E,all_assignments=True)
        B=exhaustive(L,R,E,Z['variables'])
        assert set(Z['assignments'])==set(B)
        assert (Z['status']=='feasible')==bool(B)
        for W,O in zip(Z['assignments'],Z.get('orders',())):
            Q,V=direct(L,R,O,set(E)|set(Z['variables']));assert all(Q[x]==y for x,y in E.items())
            assert tuple(V[x]for x in Z['variables'])==W
        checks+=1;comparisons+=len(tuple(permutations(range(len(R)))));ns+=Z['nodes'];max_vars=max(max_vars,len(Z['variables']))
        feasible+=bool(B);infeasible+=not bool(B)
    # Cap must never claim infeasible from an unvisited nontrivial search.
    Z=winner_search({(0,):(0,)},(Rule((ref(0),lit(1)),(ref(0),)),),{(0,1):(0,)},node_cap=0)
    assert Z['status']=='unresolved'
    return dict(random_cases=checks,explicit_cases=2,exhaustive_orders=comparisons,winner_search_nodes=ns,
                max_relevant_variables=max_vars,feasible=feasible,infeasible=infeasible,cap_unresolved=True)
if __name__=='__main__': print(selftest())
