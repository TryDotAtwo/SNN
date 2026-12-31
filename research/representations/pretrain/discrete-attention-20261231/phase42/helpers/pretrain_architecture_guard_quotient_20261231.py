"""Exact finite refinement of counter-dependent affine guards, then
minimal closed linear observation registers for rational heads.
No unbounded-counter equivalence on arbitrary zero-tested controllers.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from itertools import product
from math import prod
import json

class Limit(Exception):pass

@dataclass(frozen=True)
class Ineq:
    a:tuple;b:F;strict:bool=False
    def __post_init__(self):
        object.__setattr__(self,'a',tuple(map(F,self.a)));object.__setattr__(self,'b',F(self.b))
    def neg(self):return Ineq(tuple(-x for x in self.a),-self.b,not self.strict)
    def holds(self,x):
        z=sum(a*b for a,b in zip(self.a,x))
        return z<self.b if self.strict else z<=self.b

def canon(J):
    """Positive row scaling, strongest duplicate, exact constants."""
    R={}
    for h in J:
        c=next((abs(x)for x in h.a if x),None)
        if c is None:
            if h.b<0 or (h.b==0 and h.strict):return None
            continue
        a=tuple(x/c for x in h.a);b=h.b/c;v=R.get(a)
        if v is None or b<v[0] or (b==v[0] and h.strict):R[a]=(b,h.strict)
    return tuple(Ineq(a,b,s)for a,(b,s)in sorted(R.items()))

class Solver:
    """Strict Fourier-Motzkin over rational polyhedra. Exact continuous
    relaxation; sound for integer counters, may miss integer-only quotient.
    actual pair-work cap, not all memory/CPU."""
    def __init__(self,d,work_cap=None):
        self.d=d;self.cap=work_cap;self.stats=Counter();self.cache={}
    def spend(self,k):
        self.stats['fm_work']+=k
        if self.cap is not None and self.stats['fm_work']>self.cap:raise Limit()
    def sat(self,J):
        C=canon(J)
        if C is None:return False
        if C in self.cache:self.stats['sat_cache_hits']+=1;return self.cache[C]
        self.stats['sat_calls']+=1;P=C;d=self.d
        while P and d:
            # Actual Fourier-Motzkin pair count, choose cheapest next column.
            i=min(range(d),key=lambda j:sum(h.a[j]>0 for h in P)*sum(h.a[j]<0 for h in P))
            U=[];L=[];Z=[]
            for h in P:
                v=h.a[i];a=h.a[:i]+h.a[i+1:];r=Ineq(a,h.b,h.strict)
                if v>0:U.append((v,r))
                elif v<0:L.append((-v,r))
                else:Z.append(r)
            self.spend(len(P)+len(U)*len(L))
            for a,u in U:
                for b,l in L:Z.append(Ineq(tuple(b*x+a*y for x,y in zip(u.a,l.a)),b*u.b+a*l.b,u.strict or l.strict))
            P=canon(Z)
            if P is None:self.cache[C]=False;return False
            d-=1
        self.cache[C]=True;return True
    def intersection(self,P,Q):
        J=canon((*P,*Q))
        return J if J is not None and self.sat(J) else None
    def subtract(self,P,Q):
        # Exact disjoint decomposition P\Q via first failed conjunct of Q.
        prefix=P;out=[]
        for h in Q:
            J=self.intersection(prefix,(h.neg(),))
            if J is not None:out.append(J)
            prefix=self.intersection(prefix,(h,))
            if prefix is None:break
        return out
    def outside(self,P,domain):
        R=[P]
        for Q in domain:
            R=[J for p in R for J in self.subtract(p,Q)]
            if not R:break
        return R

@dataclass(frozen=True)
class Affine:
    A:tuple;b:tuple
    def __post_init__(self):
        object.__setattr__(self,'A',tuple(tuple(map(F,r))for r in self.A));object.__setattr__(self,'b',tuple(map(F,self.b)))
        assert len(self.A)==len(self.b) and all(len(r)==len(self.b)for r in self.A)
    def apply(self,x):return tuple(sum(a*b for a,b in zip(r,x))+q for r,q in zip(self.A,self.b))
    def pre(self,P):
        return tuple(Ineq(tuple(sum(a*r[j]for a,r in zip(h.a,self.A))for j in range(len(self.b))),h.b-sum(a*b for a,b in zip(h.a,self.b)),h.strict)for h in P)

@dataclass(frozen=True)
class Action:
    emitter:object
    moves:tuple # (next base control, Affine) per raw symbol
@dataclass(frozen=True)
class Rule:
    guard:tuple
    action:Action
@dataclass(frozen=True)
class Block:
    state:object
    action:Action
    parts:tuple

def stable_refine(domains,rules,d,max_blocks=None,max_parts=None,max_rounds=None,max_fm_work=None):
    """Exact finite guard quotient on supplied continuous invariant domain.
    Blocks merge same action signature; distinguish base controller state.
    If resource limit or inductiveness cannot be certified, never return
    a possibly wrong quotient. General guarded integer theory undecidable."""
    S=Solver(d,max_fm_work);stats=Counter();B=[]
    try:
        D={}
        for v,parts in domains.items():
            D[v]=tuple(dict.fromkeys(canon(p)for p in parts if S.sat(p)))
            assert None not in D[v]
        if set(D)!=set(rules):raise ValueError('domain/rules states')
        for v,menu in rules.items():
            # Validate deterministic partition, totality and invariant under
            # actual affine map. Domains may be unions of polyhedra.
            G=defaultdict(list)
            for p in D[v]:
                R=[]
                for r in menu:
                    J=S.intersection(p,r.guard)
                    if J is None:continue
                    for h,a in R:
                        if a!=r.action and S.intersection(h,J)is not None:
                            return dict(status='uncertified',reason='overlap distinct actions',solver=dict(S.stats))
                    R.append((J,r.action));G[r.action].append(J)
                    for w,A in r.action.moves:
                        if w not in D or S.outside(J,tuple(A.pre(h)for h in D[w])):
                            return dict(status='uncertified',reason='domain not inductive',solver=dict(S.stats))
                if S.outside(p,tuple(r.guard for r in menu)):
                    return dict(status='uncertified',reason='uncovered guard',solver=dict(S.stats))
            for a,P in G.items():B.append(Block(v,a,tuple(dict.fromkeys(P))))
        if not B:return dict(status='uncertified',reason='empty domain')
        m=len(B[0].action.moves);assert m>0 and all(len(b.action.moves)==m for b in B)
        def cap(B):
            stats['max_blocks']=max(stats['max_blocks'],len(B));n=sum(len(b.parts)for b in B)
            stats['max_parts']=max(stats['max_parts'],n)
            if (max_blocks is not None and len(B)>max_blocks)or(max_parts is not None and n>max_parts):raise Limit()
        cap(B)
        while True:
            if max_rounds is not None and stats['rounds']>=max_rounds:raise Limit()
            stats['rounds']+=1;I=defaultdict(list)
            for j,b in enumerate(B):I[b.state].append(j)
            New=[];T=[];split=False
            for b in B:
                G={():list(b.parts)}
                for w,A in b.action.moves:
                    H=defaultdict(list)
                    for j in I[w]:
                        Q=tuple(A.pre(p)for p in B[j].parts)
                        for sig,P in G.items():
                            for p,q in product(P,Q):
                                stats['refinement_intersections']+=1
                                J=S.intersection(p,q)
                                if J is not None:H[sig+(j,)].append(J)
                    G={sig:list(dict.fromkeys(P))for sig,P in H.items()}
                    if not G:raise AssertionError('lost invariant source cell')
                split|=len(G)>1
                for sig,P in G.items():New.append(Block(b.state,b.action,tuple(P)));T.append(sig)
                if max_blocks is not None and len(New)>max_blocks:raise Limit()
                if max_parts is not None and sum(len(x.parts)for x in New)>max_parts:raise Limit()
            # If no source split, new block indexing corresponds exactly old B.
            cap(New)
            if not split:return dict(status='exact',blocks=tuple(New),transitions=tuple(T),stats=dict(stats),solver=dict(S.stats))
            B=New
    except Limit:return dict(status='unresolved',reason='resource cap',stats=dict(stats),solver=dict(S.stats))

def classify(R,v,x):
    assert R['status']=='exact';J=[j for j,b in enumerate(R['blocks'])if b.state==v and any(all(h.holds(x)for h in p)for p in b.parts)]
    if len(J)!=1:raise ValueError('point not in unique proved cell')
    return J[0]

class Basis:
    """Exact rational RREF of row-space; joins and pullback."""
    def __init__(self,d):self.d=d;self.R={}
    def add(self,v):
        a=list(map(F,v));assert len(a)==self.d
        for p,r in sorted(self.R.items()):
            if a[p]:
                q=a[p];a=[x-q*y for x,y in zip(a,r)]
        p=next((i for i,x in enumerate(a)if x),None)
        if p is None:return False
        q=a[p];a=tuple(x/q for x in a)
        for j,r in list(self.R.items()):
            if r[p]:self.R[j]=tuple(x-r[p]*y for x,y in zip(r,a))
        self.R[p]=a;return True
    def rows(self):return tuple(self.R[p]for p in sorted(self.R))
    def pivots(self):return tuple(sorted(self.R))
    def coords(self,v):
        c=tuple(v[p]for p in self.pivots())
        assert tuple(sum(a*r[j]for a,r in zip(c,self.rows()))for j in range(self.d))==tuple(v)
        return c

def fsy(x):
    import sympy as sp
    x=F(x);return sp.Rational(x.numerator,x.denominator)

def readout_rows(P,D,X):
    import sympy as sp
    # Each monomial coefficient of D grad(P) - P grad(D) is one
    # necessary observable linear row on any open domain. No gcd needed.
    G=defaultdict(lambda:[F(0)]*len(X))
    for i,z in enumerate(X):
        V=sp.Poly(sp.expand(D*sp.diff(P,z)-P*sp.diff(D,z)),*X,domain='QQ').as_dict()
        for m,a in V.items():G[m][i]=F(int(a.p),int(a.q))
    return tuple(tuple(v)for v in G.values()if any(v))

def reduced_pair(P,D,X,S,Z):
    import sympy as sp
    J=S.pivots();K=[j for j in range(len(X))if j not in J];U=sp.symbols('u0:'+str(len(K)))
    row=S.rows();sub={X[j]:u for j,u in zip(K,U)}
    for i,j in enumerate(J):sub[X[j]]=Z[i]-sum(fsy(row[i][k])*u for k,u in zip(K,U))
    p=sp.expand(P.subs(sub,simultaneous=True));d=sp.expand(D.subs(sub,simultaneous=True))
    if not U:return ((p,d),)
    # At reachable z at least one denominator coefficient nonzero because
    # original D(z,u_actual)>0. Coefficient menu avoids a singular section.
    a=sp.Poly(p,*U).as_dict();b=sp.Poly(d,*U).as_dict();out=[]
    for k,v in sorted(b.items()):
        if v==0:continue
        w=a.get(k,sp.Integer(0))
        assert sp.expand(p*v-d*w)==0
        out.append((w,v))
    assert out;return tuple(out)

def linear_quotient(heads,moves,d,X=None):
    """Least affine-closed linear observation family for rational heads
    over full-dimensional open domain (or declared affine coordinates).
    Not universal minimum finite-bit state on count lattice."""
    import sympy as sp
    X=tuple(sp.symbols('c0:'+str(d)))if X is None else tuple(X)
    assert len(X)==d and set(heads)==set(moves)
    L={v:Basis(d)for v in heads};stats=Counter()
    P={v:tuple((sp.sympify(p),sp.sympify(b))for p,b in h)for v,h in heads.items()}
    for v,H in P.items():
        for p,b in H:
            for r in readout_rows(p,b,X):
                if L[v].add(r):stats['observable_rank_insertions']+=1
    while True:
        changed=False
        for v,M in moves.items():
            for w,A in M:
                for r in L[w].rows():
                    u=tuple(sum(a*B[j]for a,B in zip(r,A.A))for j in range(d))
                    if L[v].add(u):stats['pullback_rank_insertions']+=1;changed=True
        if not changed:break
    out={}
    for v in L:
        S=L[v];Z=tuple(sp.symbols('z0:'+str(len(S.R))));U=[]
        for w,A in moves[v]:
            M=[];b=[]
            for r in L[w].rows():
                u=tuple(sum(a*B[j]for a,B in zip(r,A.A))for j in range(d))
                M.append(S.coords(u));b.append(sum(a*x for a,x in zip(r,A.b)))
            U.append((w,tuple(M),tuple(b)))
        H=tuple(reduced_pair(p,b,X,S,Z)for p,b in P[v])
        out[v]=dict(rows=S.rows(),symbols=Z,heads=H,moves=tuple(U))
    return dict(states=out,stats=dict(stats))

def projected(R,v,x):
    return tuple(sum(a*b for a,b in zip(r,x))for r in R['states'][v]['rows'])
def qlaw(R,v,z):
    M=R['states'][v];D=dict(zip(M['symbols'],map(fsy,z)));out=[]
    for H in M['heads']:
        for p,d in H:
            b=d.subs(D)
            if b!=0:
                a=p.subs(D);q=a/b;out.append(F(int(q.p),int(q.q)));break
        else:raise ValueError('unavailable denominator')
    assert all(q>0 for q in out)and sum(out,F(0))==1
    return tuple(out)
def qstep(R,v,z,x):
    w,M,b=R['states'][v]['moves'][x]
    return w,tuple(sum(a*c for a,c in zip(r,z))+j for r,j in zip(M,b))

def wire(R):
    """Actual portable matcher code for integer-index finite controls,
    rational coefficients, polynomial coefficient menus. Physical dynamic
    exact scalar bits separate, code minimization not asserted."""
    import sympy as sp
    def rational(x):
        x=F(x);return (x.numerator,x.denominator)
    def poly(p,Z):
        if not Z:return [[[],*rational(p)]]
        return [[list(m),int(a.p),int(a.q)]for m,a in sorted(sp.Poly(p,*Z,domain='QQ').as_dict().items())]
    S=[]
    for v,M in sorted(R['states'].items()):
        assert isinstance(v,int)
        S.append([v,[[rational(x)for x in r]for r in M['rows']],
            [[[poly(p,M['symbols']),poly(d,M['symbols'])]for p,d in H]for H in M['heads']],
            [[w,[[rational(x)for x in r]for r in A],[rational(x)for x in b]]for w,A,b in M['moves']]])
    return b'LQ1'+json.dumps(S,separators=(',',':')).encode()
def unpack(b):
    import sympy as sp
    if not b.startswith(b'LQ1'):raise ValueError('magic')
    S={}
    for v,R,H,M in json.loads(b[3:]):
        rows=tuple(tuple(F(a,b)for a,b in r)for r in R);Z=tuple(sp.symbols('z0:'+str(len(rows))))
        def p(V):return sum((sp.Rational(a,b)*prod(z**i for z,i in zip(Z,m))for m,a,b in V),sp.Integer(0))
        S[v]=dict(rows=rows,symbols=Z,heads=tuple(tuple((p(a),p(b))for a,b in W)for W in H),
                  moves=tuple((w,tuple(tuple(F(a,b)for a,b in r)for r in A),tuple(F(a,b)for a,b in c))for w,A,c in M))
    return dict(states=S,stats={})

def identity_rep(heads,moves,d,X=None):
    import sympy as sp
    X=tuple(sp.symbols('c0:'+str(d)))if X is None else tuple(X)
    R={};I=tuple(tuple(F(i==j)for j in range(d))for i in range(d))
    Z=tuple(sp.symbols('z0:'+str(d)));sub=dict(zip(X,Z))
    for v,H in heads.items():
        R[v]=dict(rows=I,symbols=Z,heads=tuple(((sp.sympify(p).subs(sub),sp.sympify(b).subs(sub)),)for p,b in H),
                  moves=tuple((w,A.A,A.b)for w,A in moves[v]))
    return dict(states=R,stats={})
def pack_initial(R,v,z):
    # Complete initial reduced vector with arbitrary rational values.
    d=wire(R);return d+b'\n'+json.dumps([v,[[F(x).numerator,F(x).denominator]for x in z]],separators=(',',':')).encode()
def unpack_initial(b):
    d,e=b.split(b'\n',1);R=unpack(d);v,z=json.loads(e);return R,v,tuple(F(a,b)for a,b in z)
def physical_proxy(R,v,z,horizon):
    from math import ceil,lcm
    assert isinstance(horizon,int)and horizon>=0
    d=lcm(*(F(x).denominator for x in z));m=max(1,*(ceil(abs(x))for x in z))if z else 1
    L=1;K=1;ops=0;rank=0
    for s,M in R['states'].items():
        rank=max(rank,len(M['rows']))
        for w,A,b in M['moves']:
            k=max((sum(abs(x)for x in r)+abs(j)for r,j in zip(A,b)),default=F(0));K=max(K,ceil(k))
            for r in A:
                for x in r:L=lcm(L,x.denominator)
            for x in b:L=lcm(L,x.denominator)
            ops=max(ops,sum(x!=0 for r in A for x in r)+sum(x!=0 for x in b))
    # Conservative rational bit bound from common denominator d L^t,
    # magnitude m K^t. Does not materialize huge powers.
    den=d.bit_length()+horizon*(L-1).bit_length()
    mag=m.bit_length()+horizon*(K-1).bit_length()
    B=(len(R['states'])-1).bit_length()+rank*(2*den+mag+1)
    return dict(code_bytes=len(pack_initial(R,v,z)),state_bit_upper=B,register_rank_max=rank,affine_nonzero_ops_upper=ops,
                denominator_growth=L,magnitude_growth=K)
def select_rep(heads,moves,d,v,x,horizon,X=None,max_code=None,max_state_bits=None,priority=None):
    # Exact baseline and minimal-register candidates only; not global
    # representation optimum. No ungrounded scalarization.
    I=identity_rep(heads,moves,d,X);Q=linear_quotient(heads,moves,d,X)
    C=[]
    for tag,R in (('identity',I),('projected',Q)):
        z=projected(R,v,x);p=physical_proxy(R,v,z,horizon)
        if (max_code is None or p['code_bytes']<=max_code)and(max_state_bits is None or p['state_bit_upper']<=max_state_bits):
            C.append(dict(mode=tag,representation=R,initial=z,physical=p))
    keys=('code_bytes','state_bit_upper','affine_nonzero_ops_upper')
    C=[a for a in C if not any(all(b['physical'][k]<=a['physical'][k]for k in keys)and any(b['physical'][k]<a['physical'][k]for k in keys)for b in C)]
    if priority is not None:
        assert set(priority)==set(keys);C=sorted(C,key=lambda a:tuple(a['physical'][k]for k in priority))[:1]
    return C

def direct_action(rules,v,c):
    G=[r.action for r in rules[v]if all(h.holds(c)for h in r.guard)]
    if not G or any(a!=G[0]for a in G):raise ValueError('undefined or ambiguous actual guard')
    return G[0]
def direct_law(rules,emitters,X,v,c):
    A=direct_action(rules,v,c);D=dict(zip(X,map(fsy,c)));out=[]
    import sympy as sp
    for p,b in emitters[A.emitter]:
        a=sp.sympify(p).subs(D);z=sp.sympify(b).subs(D)
        if z==0:raise ValueError('undefined actual law')
        q=a/z;out.append(F(int(q.p),int(q.q)))
    assert all(x>0 for x in out)and sum(out,F(0))==1
    return tuple(out)
def direct_step(rules,v,c,y):
    A=direct_action(rules,v,c);w,M=A.moves[y];return w,M.apply(c)
def compile_guarded(domains,rules,emitters,d,v,x,horizon,guard_limits,X=None,**selection):
    # Exact compilation only with explicit finite resource decision for
    # possibly infinite guard refinement. Direct semantics is preserved.
    import sympy as sp
    assert any(a is not None for a in guard_limits.values())
    X=tuple(sp.symbols('c0:'+str(d)))if X is None else tuple(X)
    G=stable_refine(domains,rules,d,**guard_limits)
    if G['status']!='exact':
        return dict(mode='direct',guard=G,states=None,initial=(v,tuple(x)),constraints_unknown=True)
    H={i:emitters[b.action.emitter]for i,b in enumerate(G['blocks'])}
    M={i:tuple((G['transitions'][i][y],A)for y,(w,A)in enumerate(b.action.moves))for i,b in enumerate(G['blocks'])}
    j=classify(G,v,x)
    C=select_rep(H,M,d,j,x,horizon,X,**selection)
    if not C:return dict(mode='direct',guard=G,states=None,initial=(v,tuple(x)),constraints_unknown=True)
    return dict(mode='compiled_menu',guard=G,candidates=C,initial_control=j)
