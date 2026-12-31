"""General exact finite multivalued component-ticket block optimizer.

For fixed old complete-data component posterior, positive normalized
affine kernels yield negative Q = unary −J log(ticket) + positive
log(fixed reserve + nonnegative weighted ticket sum). Arbitrary actual
per-field tariffs telescope on ordered threshold chains. Exact adaptive
concave chord mincut, physical header/hard cap B&B, direct fallback.
Nothing here asserts whole marginal raw optimality.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import prod,lcm,gcd
from donor_key_structure import *
from donor_role_aux import Term,constant,scale,chord_graph

@dataclass(frozen=True)
class Mode:
    # Actual given layout: full fixed bytes + per-variable record fee
    # + common nonseparable header. Header lower must be certified.
    fixed:int
    tariff:object
    header:object
    lower_header:object
    name:str=''
    def price(self,V):return self.fixed+self.header(V)+sum(self.tariff(c,v)for c,v in V.items())
    def bound(self,M):return self.fixed+self.lower_header(M)+sum(min(self.tariff(c,v)for v in x)for c,x in M.items())

class Problem:
    def __init__(self,current,marks,rows,modes,current_bytes,budget=None):
        self.current=dict(current);self.J={c:F(marks.get(c,0))for c in current};self.modes=tuple(modes);self.bytes=current_bytes;self.B=budget or Budget()
        if not self.modes or type(current_bytes)is not int or current_bytes<0 or any(type(v)is not int or v<0 or self.J[c]<0 or(self.J[c]and not v)for c,v in self.current.items()):raise ValueError('current component marks')
        if any(c not in self.current and v for c,v in marks.items()):raise ValueError('unknown component mark')
        A=Counter()
        # Rational exposures normalized per row, exact denominator scale
        # cancels from ratios. Merge identical rows once for every box.
        for fixed,H,m in rows:
            fixed=F(fixed);m=F(m);H={c:F(v)for c,v in H.items()if v}
            if fixed<=0 or m<0 or any(c not in self.current or v<0 for c,v in H.items()):raise ValueError('positive background/exposure')
            if not m:continue
            s=lcm(fixed.denominator,*(v.denominator for v in H.values()))
            d=int(fixed*s);Q=tuple(sorted((c,int(v*s))for c,v in H.items()))
            g=gcd(d,*(v for c,v in Q));K=(d//g,tuple((c,v//g)for c,v in Q))
            A[K]+=m;self.B.charge('normalized exposure ledger',len(H)+1)
        self.rows=tuple((d,H,m,d+sum(v*self.current[c]for c,v in H))for(d,H),m in A.items())
        if sum(self.J.values())>sum(m for d,H,m,old in self.rows):raise ValueError('component count exceeds launch count')
        self.B.retain(sum(len(H)+1 for d,H,m,old in self.rows)+len(self.current))
        if min(M.price(self.current)for M in self.modes)!=current_bytes:raise ValueError('actual current physical price')
    def normalize(self,menus):
        if set(menus)!=set(self.current):raise ValueError('all offered variables required')
        R={}
        for c,vs in menus.items():
            v=tuple(sorted(set(vs)))
            if not v or any(type(x)is not int or x<0 for x in v):raise ValueError('finite ticket menu')
            if self.J[c]:v=tuple(x for x in v if x>0)
            if not v:return None # empty auxiliary domain, NOT no raw model
            R[c]=v
        return R
    def negQ(self,V,meter=False):
        R=Counter()
        for c,t in V.items():
            if meter:self.B.charge('direct component')
            m=self.J[c]
            if m:
                if not t:return None
                atom(R,F(self.current[c],t),m)
        for d,H,m,old in self.rows:
            if meter:self.B.charge('direct exposure terms',len(H)+1)
            n=d+sum(v*V[c]for c,v in H);atom(R,F(n,old),m)
        return R
    def cost(self,V):
        r=self.negQ(V)
        if r is None:return None
        return bag_add(r,constant(8*(min(M.price(V)for M in self.modes)-self.bytes)))
    def lower(self,menus,mode):
        M=self.modes[mode];R=constant(8*(M.bound(menus)-self.bytes))
        for c,v in menus.items():
            m=self.J[c]
            if m:atom(R,F(self.current[c],v[-1]),m)
        for d,H,m,old in self.rows:atom(R,F(d+sum(v*menus[c][0]for c,v in H),old),m)
        return R

def direct_relaxed(P,E,i,callback):
    # Streaming exact tuple fallback uses the compact exposure ledger;
    # does not instantiate threshold variables or graph arcs.
    A=P.modes[i];h=A.lower_header(E);best=None;cost=None;n=0
    for values in product(*E.values()):
        P.B.charge('lattice direct tuple',len(values)+1)
        V=dict(zip(E,values));z=P.negQ(V,True)
        q=bag_add(z,constant(8*(A.fixed+h+sum(A.tariff(c,v)for c,v in V.items())-P.bytes)))
        n+=1
        if cost is None or cmp(q,cost,P.B)<0:best,cost=V,q
    if callback:callback(best)
    return best,cost,dict(route='stream direct',direct=n,cuts=0,knots=0)

class Lattice:
    def __init__(self,P,menus,mode):
        self.P=P;self.B=P.B;self.menu=menus;self.mode=P.modes[mode];self.mode_index=mode
        self.low={c:v[0]for c,v in menus.items()};self.header=self.mode.lower_header(menus)
        self.fixed_fee=self.mode.fixed+self.header+sum(self.mode.tariff(c,v)for c,v in self.low.items())
        self.min_fee=self.mode.bound(menus)
        self.C=constant(8*(self.fixed_fee-P.bytes))
        for c,v in self.low.items():
            m=P.J[c]
            if m:atom(self.C,F(P.current[c],v),m)
        self.groups=[];self.delta={};self.deltafee={};self.U=[];self.requires=[]
        steps=defaultdict(list)
        for c,vs in menus.items():
            for j,(a,b)in enumerate(zip(vs,vs[1:]),1):
                k=c,j;self.groups.append(k);self.delta[k]=b-a
                n=self.mode.tariff(c,b)-self.mode.tariff(c,a);self.deltafee[k]=n;u=constant(8*n)
                if P.J[c]:atom(u,F(a,b),P.J[c])
                self.U.append(u);steps[c].append((k,b-a))
                if j>1:self.requires.append((k,(c,j-1)))
        self.groups=tuple(self.groups)
        T=Counter()
        for d,H,m,old in P.rows:
            e=d+sum(v*self.low[c]for c,v in H);atom(self.C,F(e,old),m)
            A=tuple((k,v*dv)for c,v in H for k,dv in steps[c])
            if A:
                g=gcd(e,*(v for k,v in A));T[e//g,tuple((k,v//g)for k,v in A)]+=m
            self.B.charge('lattice exposure terms',len(A)+1)
        self.terms=tuple(Term(H,d,m)for(d,H),m in T.items())
        self.B.retain(len(self.groups)+len(self.requires)+sum(len(t.counts)for t in self.terms))
    def values(self,S):
        if any(a in S and b not in S for a,b in self.requires):raise ValueError('nonprefix levels')
        V=self.low.copy()
        for k in S:V[k[0]]+=self.delta[k]
        return V
    def subset(self,V):return {k for k in self.groups if self.menu[k[0]][k[1]]<=V[k[0]]}
    def relaxed_fee(self,S):return self.fixed_fee+sum(self.deltafee[k]for k in S)
    def cost(self,S):
        R=bag_add(self.C,*(self.U[i]for i,k in enumerate(self.groups)if k in S))
        for t in self.terms:R=bag_add(R,t.knot(t.x(S),1))
        return R
    def lower(self):
        # Ignore implications and nonnegative nonlinear penalties.
        return bag_add(self.C,*(u for u in self.U if cmp(u,Counter(),self.B)<0))
    def direct(self,callback):
        R=None;best=None;count=0
        for v in product(*self.menu.values()):
            self.B.charge('lattice direct tuple',len(v)+1)
            S=self.subset(dict(zip(self.menu,v)));z=self.cost(S);count+=1
            if R is None or cmp(z,R,self.B)<0:best,R=S,z
        if callback:callback(best)
        return best,R,R,True,dict(route='direct',direct=count,cuts=0,knots=0)
    def cut(self,callback,route='auto'):
        B=self.B;K=[{0,t.top}for t in self.terms]
        lower=self.lower();best=set();v=self.cost(best);n=0
        # Resource-aware exact fallback: if mandatory graph vertices
        # cannot fit the declared graph record allowance, stream tuples
        # rather than allocate the graph. Very small exact direct route
        # can be explicitly requested; no arbitrary default cutoff.
        if route=='direct' or(route=='auto'and B.records_cap is not None and len(self.groups)+2>B.records_cap):
            try:return self.direct(callback)
            except(Refuse,MemoryError,RecursionError):return best,v,lower,False,dict(route='direct refusal',direct=0,cuts=0,knots=0)
        try:
            if not self.groups:
                if callback:callback(best)
                return best,v,v,True,dict(route='one tuple',direct=1,cuts=0,knots=0)
            while True:
                z,S,meta=chord_graph(self.groups,self.U,self.terms,K,1,self.C,B,self.requires);n+=1
                if cmp(z,lower,B)>0:lower=z
                q=self.cost(S)
                if cmp(q,v,B)<0:best,v=S,q
                if callback:callback(S)
                if cmp(z,q,B)>0:raise ArithmeticError('chord not lower')
                if cmp(z,q,B)==0:return S,q,z,True,dict(route='threshold cut',direct=0,cuts=n,knots=sum(map(len,K)))
                add=0
                for t,P in zip(self.terms,K):
                    x=t.x(S)
                    if x not in P:P.add(x);add+=1
                if not add:raise ArithmeticError('missing knot')
                B.charge('lattice new knots',add)
        except(Refuse,MemoryError,RecursionError):
            # Graph may fail its retained-record cap after introducing
            # knots; direct tuple streaming avoids these extra graph
            # records. Only attempt if named remaining work permits at
            # least one complete pass over tuple records.
            P=prod(map(len,self.menu.values()))
            if route=='auto' and (B.work_cap is None or B.total+P*(len(self.menu)+1)<=B.work_cap)and perf_counter()<B.deadline:
                try:return self.direct(callback)
                except(Refuse,MemoryError,RecursionError):pass
            return best,v,lower,False,dict(route='threshold refusal',direct=0,cuts=n,knots=sum(map(len,K)))

def minimize(P,menus,byte_cap=None,boxes=None,route='auto',trial=None):
    """Exact paid aux over explicit finite ticket menus, separate actual
    nominal modes and hard capacity. trial(V) must independently replay
    decoded proper law as appropriate; it never affects aux pruning.
    """
    if route not in('auto','direct','cut','sum'):raise ValueError('resource route')
    M=P.normalize(menus)
    if M is None:return None,dict(complete=True,reason='empty auxiliary support, raw unresolved')
    if byte_cap is not None and(type(byte_cap)is not int or byte_cap<0):raise ValueError('physical cap')
    for A in P.modes:
        if type(A.fixed)is not int or A.fixed<0 or any(type(A.tariff(c,v))is not int or A.tariff(c,v)<0 for c,Z in M.items()for v in Z)or type(A.lower_header(M))is not int or A.lower_header(M)<0:raise ValueError('nonnegative actual field prices')
    cap=byte_cap;B=P.B;Q=[(i,M)for i in range(len(P.modes))]
    # Initial certified global bound cheaply ignores correlation; used on
    # all refusals, no dependency on the interrupted cut state.
    initial=[P.lower(M,i)for i in range(len(P.modes))if cap is None or P.modes[i].bound(M)<=cap]
    best=None;value=None;seen=set();n=0;complete=True;pruned=0;cuts=direct=knots=0;routes=Counter();sum_transitions=0;sum_preflights=[]
    def candidate(V):
        nonlocal best,value
        b=min(A.price(V)for A in P.modes)
        if cap is not None and b>cap:return
        q=P.cost(V);assert q is not None
        if value is None or cmp(q,value,B)<0:best=V;value=q
        k=tuple(sorted(V.items()))
        if trial is not None and k not in seen:seen.add(k);trial(V)
    try:
        while Q:
            if boxes is not None and n>=boxes:complete=False;break
            i,E=Q.pop();n+=1;B.charge('lattice boxes')
            A=P.modes[i]
            if cap is not None and A.bound(E)>cap:pruned+=1;continue
            if value is not None and cmp(P.lower(E,i),value,B)>=0:pruned+=1;continue
            T=sum(len(z)-1 for z in E.values());chain=sum(max(0,len(z)-2)for z in E.values())
            # Choose sum representation only when its proof-based named
            # frontier fits and transition upper wins over direct tuple
            # processing. Otherwise retain general threshold cut/fallback.
            # No fabricated physical performance claim.
            use_sum=False;SP=None
            if route in('auto','sum'):
                from normalized_ticket_sum_dp import SumPlan
                try:SP=SumPlan(P,E)
                except(Refuse,MemoryError,RecursionError):
                    if route=='sum'or perf_counter()>=B.deadline or(B.work_cap is not None and B.total>=B.work_cap):raise
                    SP=None
                if SP is not None:
                    product_size=prod(map(len,E.values()))
                    fits=(B.records_cap is None or SP.peak<=B.records_cap)and(B.work_cap is None or B.total+SP.upper<=B.work_cap)
                    # Require proved compression below the whole tuple
                    # count, not merely faster nominal transitions; no
                    # unnecessary full-product allocation by default.
                    use_sum=(route=='sum')or(fits and SP.final<product_size and SP.upper+SP.final<=product_size*max(1,len(E)))
                    sum_preflights.append(dict(rank=SP.rank,transition_upper=SP.upper,peak_upper=SP.peak,selected=use_sum))
            fallback=route=='direct'or(route=='auto'and B.records_cap is not None and T+chain+2>B.records_cap)
            if use_sum:
                V,l,R=SP.solve(i,candidate);done=True
                rel=A.fixed+A.lower_header(E)+sum(A.tariff(c,v)for c,v in V.items())
                sum_transitions+=R['transitions']
            elif fallback:
                V,l,R=direct_relaxed(P,E,i,candidate);done=True
                rel=A.fixed+A.lower_header(E)+sum(A.tariff(c,v)for c,v in V.items())
            else:
                try:X=Lattice(P,E,i)
                except(Refuse,MemoryError,RecursionError):
                    if route!='auto'or perf_counter()>=B.deadline or(B.work_cap is not None and B.total>=B.work_cap):raise
                    V,l,R=direct_relaxed(P,E,i,candidate);done=True
                    rel=A.fixed+A.lower_header(E)+sum(A.tariff(c,v)for c,v in V.items())
                else:
                    S,v,l,done,R=X.cut(lambda S:candidate(X.values(S)),route)
                    V=X.values(S);rel=X.relaxed_fee(S)
            cuts+=R['cuts'];direct+=R['direct'];knots+=R['knots'];routes[R['route']]+=1
            if not done:complete=False;break
            if value is not None and cmp(l,value,B)>=0:pruned+=1;continue
            act=A.price(V)
            if act<rel:raise ArithmeticError('invalid physical header lower')
            if act==rel and(cap is None or act<=cap):continue
            I=[c for c,z in E.items()if len(z)>1]
            if not I:
                # Actual singleton candidate scored; a loose header lower
                # need not be exact at singleton (generic codec contract).
                continue
            # Split values by actual tariff/header consequences first,
            # then balanced finite level domain. Generic code may retain
            # a loose shared header bound; finite singleton fallback exact.
            c=max(I,key=lambda c:(max(A.tariff(c,v)for v in E[c])-min(A.tariff(c,v)for v in E[c]),len(E[c]),c))
            Z=E[c];k=len(Z)//2
            # Prefer a tariff transition nearest middle when it exists;
            # this is only a partition order, no unproved exclusion.
            J=[i for i in range(1,len(Z))if A.tariff(c,Z[i-1])!=A.tariff(c,Z[i])]
            if J:k=min(J,key=lambda i:(abs(2*i-len(Z)),i))
            Q.append((i,{**E,c:Z[k:]}));Q.append((i,{**E,c:Z[:k]}));B.retain(len(Q)+len(seen))
    except(Refuse,MemoryError,RecursionError):complete=False
    lo=None
    if complete and not Q:
        if value is not None:lo=enclosure(value)[0]
    elif initial:lo=min(enclosure(z)[0]for z in initial)
    return best,dict(complete=complete and not Q,boxes=n,pruned=pruned,cut_calls=cuts,direct_tuples=direct,knots=knots,routes=dict(routes),sum_transitions=sum_transitions,sum_preflights=sum_preflights,actual_fee=None if best is None else min(A.price(best)for A in P.modes),auxiliary_cost=None if value is None else tuple(map(str,enclosure(value))),auxiliary_lower=None if lo is None else str(lo),**B.report())
