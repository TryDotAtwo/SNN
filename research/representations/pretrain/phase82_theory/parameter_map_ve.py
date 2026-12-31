"""Exact marginal-MAP over finite tied parameter rows after complete
raw latent marginalization. Local sparse factors, grouped rational
power scores and full actual additive row code. No global ADD product.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import prod
from time import perf_counter
from latent_capture_factor import uv,cap,Refused
from latent_independence_compare import Compare
def signed(n):return 2*n if n>=0 else -2*n-1
@dataclass(frozen=True)
class Score:
    powers:tuple=() # positive integer base → signed integer exponent
    fee:int=0       # actual bytes, not surrogate regularizer
    witness:tuple=() # only already eliminated global choices
    @classmethod
    def event(cls,p,n):
        p=F(p)
        if not 0<p<=1 or type(n)!=int or n<1:raise ValueError("positive counted event")
        D=Counter()
        if p.numerator>1:D[p.numerator]+=n
        if p.denominator>1:D[p.denominator]-=n
        return cls(tuple(sorted((x,e)for x,e in D.items()if e)))
    def mul(self,b,W):
        W.merge_terms+=len(self.powers)+len(b.powers);D=Counter(dict(self.powers));D.update(dict(b.powers))
        A=tuple(sorted(self.witness+b.witness))
        if len({g for g,j in A})!=len(A):raise RuntimeError("duplicate parameter fee/witness")
        return Score(tuple(sorted((x,e)for x,e in D.items()if e)),self.fee+b.fee,A)
    def choose(self,g,d,fee):
        if any(j==g for j,x in self.witness):raise RuntimeError("parameter chosen twice")
        return Score(self.powers,self.fee+fee,tuple(sorted(self.witness+((g,d),))))
    def objective(self):
        D=dict(self.powers);D[2]=D.get(2,0)-8*self.fee
        return {n:e for n,e in D.items()if e}
    def wire(self):
        return uv(len(self.powers))+b''.join(uv(n)+uv(signed(e))for n,e in self.powers)+uv(self.fee)+uv(len(self.witness))+b''.join(uv(g)+uv(d)for g,d in self.witness)
def better(a,b,C):
    if b is None:return True
    z=C.compare(a.objective(),b.objective())
    return z>0 or z==0 and(a.fee,a.witness)<(b.fee,b.witness)
class Work:
    def __init__(self,max_initial_cells=None,max_table_rows=None,max_live_rows=None,max_pairs=None,max_payload=None):
        self.icap=cap(max_initial_cells);self.tcap=cap(max_table_rows);self.lcap=cap(max_live_rows);self.pcap=cap(max_pairs);self.bcap=cap(max_payload)
        self.cells=self.edges=self.pairs=self.projected=self.merge_terms=self.indexed=self.live_rows=self.live_payload=self.peak_rows=self.peak_payload=self.peak_table=self.eliminated=self.peak_score_terms=self.scalar_payload=self.replay_events=self.seed_payload=self.replay_peak=0
    def cell(self):
        if self.icap is not None and self.cells>=self.icap:raise Refused("initial local assignment cap")
        self.cells+=1
    def pair(self):
        if self.pcap is not None and self.pairs>=self.pcap:raise Refused("parameter factor join pair cap")
        self.pairs+=1
    def store(self,T,key,value):
        old=T.rows.get(key);size=sum(len(uv(x))for x in key)+len(value.wire());dr=int(old is None);db=size-(0 if old is None else T.sizes[key]);nr=self.live_rows+dr;nb=self.live_payload+db
        if self.tcap is not None and len(T.rows)+dr>self.tcap:raise Refused("per factor row cap")
        if self.lcap is not None and nr>self.lcap:raise Refused("retained logical factor row cap")
        if self.bcap is not None and nb+self.scalar_payload+self.seed_payload>self.bcap:raise Refused("grouped score logical payload cap")
        T.rows[key]=value;T.sizes[key]=size;self.live_rows=nr;self.live_payload=nb
        self.peak_rows=max(self.peak_rows,nr);self.peak_payload=max(self.peak_payload,nb+self.scalar_payload+self.seed_payload);self.peak_table=max(self.peak_table,len(T.rows));self.peak_score_terms=max(self.peak_score_terms,len(value.powers))
    def drop(self,T):
        self.live_rows-=len(T.rows);self.live_payload-=sum(T.sizes.values())
    def scalar(self,z):
        q=len(z.wire())
        if self.bcap is not None and q+self.live_payload+self.seed_payload>self.bcap:raise Refused('grouped scalar logical payload cap')
        self.scalar_payload=q;self.peak_payload=max(self.peak_payload,q+self.live_payload+self.seed_payload);self.peak_score_terms=max(self.peak_score_terms,len(z.powers))
    def replay_check(self,z):
        q=len(z.wire());self.replay_peak=max(self.replay_peak,q);self.peak_payload=max(self.peak_payload,q+self.live_payload+self.scalar_payload+self.seed_payload)
        if self.bcap is not None and q+self.live_payload+self.scalar_payload+self.seed_payload>self.bcap:raise Refused("grouped replay logical payload cap")
    def seed(self,z):
        self.seed_payload=0 if z is None else len(z.wire())
        if self.bcap is not None and self.seed_payload>self.bcap:raise Refused("fallback witness payload")
        self.peak_payload=max(self.peak_payload,self.seed_payload)
    def report(self):return dict(local_assignment_cells=self.cells,decision_edges=self.edges,matching_join_pairs=self.pairs,projected_rows=self.projected,
       score_merge_terms=self.merge_terms,indexed_rows=self.indexed,eliminated_groups=self.eliminated,peak_live_rows=self.peak_rows,peak_factor_rows=self.peak_table,
       peak_logical_score_row_payload_bytes=self.peak_payload,peak_grouped_power_terms=self.peak_score_terms,last_live_rows_before_discard=self.live_rows,last_factor_payload_bytes=self.live_payload,scalar_payload_bytes=self.scalar_payload,seed_payload_bytes=self.seed_payload,replay_peak_score_bytes=self.replay_peak,replay_events=self.replay_events)
class Table:
    def __init__(self,scope):self.scope=tuple(scope);self.rows={};self.sizes={}
def inspect(A,events,allowed=None,fees=None):
    C=Counter()
    for r,n in events:
        if type(r)!=int or not 0<=r<len(A.N)or type(n)!=int or n<1:raise ValueError("complete event factor root")
        C[r]+=n
    D=tuple(tuple(range(n))for n in A.D)if allowed is None else tuple(tuple(v)for v in allowed)
    if len(D)!=A.n or any(not v or v!=tuple(sorted(set(v)))or any(type(j)!=int or not 0<=j<n for j in v)for n,v in zip(A.D,D)):raise ValueError("rectangular admitted groups")
    B=tuple(tuple(v)for v in fees)if fees is not None else None
    if B is not None and(len(B)!=A.n or any(len(v)!=n or any(type(j)!=int or j<0 for j in v)for n,v in zip(A.D,B))):raise ValueError("actual additive group price")
    R=[];width=0;nodes=set()
    for r,n in sorted(C.items()):
        S=A.reachable((r,));nodes.update(S);g=tuple(sorted({A.head(i)for i in S if A.head(i)<A.n}))
        # Conservative exact rational product width over allowed/full
        # candidate assignments, charge before global expansion.
        V=tuple(A.N[i][1]for i in S if A.head(i)==A.n)
        if any(not 0<=p<=1 for p in V):raise ValueError('complete proper event factor')
        w=max(max(p.numerator.bit_length(),p.denominator.bit_length())for p in V)
        width+=n*w;R.append((r,n,g))
    return tuple(R),D,B,dict(event_roots=len(R),source_decision_nodes=len(nodes),global_product_width_upper=width)
def plan(scopes,D):
    scopes=tuple(scopes)
    F=[frozenset(s)for s in scopes if s];G=set(range(len(D)));out=[]
    initial=sum(prod(len(D[g])for g in s)for s in scopes);peak=max((prod(len(D[g])for g in s)for s in scopes),default=1);join=profiles=scope_scans=0
    while G:
        def profile(g):
            nonlocal profiles,scope_scans
            profiles+=1;scope_scans+=len(F)
            B=[s for s in F if g in s];U=frozenset().union(*B)if B else frozenset((g,))
            p=prod(len(D[j])for j in U-{g});q=p*len(D[g]);return p,q,len(B),g
        p,q,k,g=min(map(profile,G));G.remove(g);B=[s for s in F if g in s];F=[s for s in F if g not in s];U=frozenset().union(*B)if B else frozenset((g,));S=U-{g}
        if S:F.append(S)
        peak=max(peak,q if B else 1);join+=(max(0,k-1)*q);out.append(g)
    return dict(order=tuple(out),initial_cells=initial,dense_peak_factor_rows=peak,dense_join_pair_upper=join,full_domain_assignments=prod(map(len,D)),planner_profile_evaluations=profiles,planner_scope_scans=scope_scans)
def eval_local(A,r,S,x,W=None):
    D=dict(zip(S,x))
    while A.head(r)<A.n:
        g,V=A.N[r]
        if W is not None:W.edges+=1
        r=V[D[g]]
    p=A.N[r][1]
    if not 0<=p<=1:raise ValueError("raw event probability outside [0,1]")
    return p
def prepare(A,R,D,W):
    if W.icap is not None and sum(prod(len(D[g])for g in s)for r,n,s in R)>W.icap-W.cells:raise Refused("local factor materialization forecast")
    T=[]
    for r,n,s in R:
        f=Table(s)
        for x in product(*(D[g]for g in s)):
            W.cell();p=eval_local(A,r,s,x,W)
            if p:W.store(f,x,Score.event(p,n))
        T.append(f)
        if not f.rows:return T,False
    return T,True
def join(A,B,W):
    s=tuple(sorted(set(A.scope)|set(B.scope)));h=tuple(sorted(set(A.scope)&set(B.scope)))
    if len(A.rows)>len(B.rows):A,B=B,A
    i=tuple(A.scope.index(g)for g in h);j=tuple(B.scope.index(g)for g in h);a={g:p for p,g in enumerate(A.scope)};b={g:p for p,g in enumerate(B.scope)};P=tuple((0,a[g])if g in a else(1,b[g])for g in s)
    # Indexed support join, exact unique union assignment per pair.
    H=defaultdict(list);W.indexed+=len(A.rows)+len(B.rows)
    for x,v in A.rows.items():H[tuple(x[k]for k in i)].append((x,v))
    T=Table(s)
    for y,w in B.rows.items():
        for x,v in H.get(tuple(y[k]for k in j),()):
            W.pair();k=tuple((x,y)[i0][p]for i0,p in P)
            if k in T.rows:raise RuntimeError("factor union row uniqueness")
            W.store(T,k,v.mul(w,W))
    return T
def project(T,g,fees,C,W):
    j=T.scope.index(g);R=Table(T.scope[:j]+T.scope[j+1:])
    for x,v in T.rows.items():
        W.projected+=1;k=x[:j]+x[j+1:];q=v.choose(g,x[j],fees[x[j]])
        if better(q,R.rows.get(k),C):W.store(R,k,q)
    return R
def replay(A,R,d,fixed,fees,W=None):
    z=Score()
    for r,n,s in R:
        p=eval_local(A,r,s,tuple(d[g]for g in s),W)
        if not p:return None
        q=Score.event(p,n)
        if W is not None:W.replay_events+=1;W.merge_terms+=len(z.powers)+len(q.powers)
        # Product signed exponent dictionaries must retain negative counts.
        D=Counter(dict(z.powers));D.update(dict(q.powers));z=Score(tuple(sorted((x,e)for x,e in D.items()if e)))
        if W is not None:W.replay_check(z)
    z=Score(z.powers,fixed+sum(fees[g][j]for g,j in enumerate(d)),tuple(enumerate(d)))
    if W is not None:W.replay_check(z)
    return z
def eliminate(A,events,fees,fixed=0,allowed=None,work=None,compare=None,order=None,inspected=None,planned=None):
    """Positive maximum only. If every complete assignment has zero
    mass, exact cheapest code/lex witness, not an arbitrary local max.
    inspected/planned are internal exact same-input preparation from
    dispatch, not externally supplied certificates.
    """
    if type(fixed)!=int or fixed<0:raise ValueError("fixed actual code")
    W=Work()if work is None else work;C=Compare()if compare is None else compare;t=perf_counter()
    R,D,B,meta=inspect(A,events,allowed,fees)if inspected is None else inspected;P=plan((s for r,n,s in R),D)if planned is None else planned
    O=P['order']if order is None else tuple(order)
    if tuple(sorted(set(O)))!=tuple(range(A.n))or len(O)!=A.n:raise ValueError("complete elimination order")
    cheap=tuple(min(v,key=lambda j:(B[g][j],j))for g,v in enumerate(D));seed=None;seed_known=False
    def finish(status,d,score,reason=None):
        return dict(certified=status,assignment=d,fee_bytes=fixed+sum(B[g][j]for g,j in enumerate(d)),positive=score is not None,
           powers=()if score is None else score.powers,score_known=status or seed_known,reason=reason,plan=P,actual_order=O,inspection=meta,work=W.report(),comparison=C.report(),seconds=perf_counter()-t)
    try:
        seed=replay(A,R,cheap,fixed,B,W);seed_known=True;W.seed(seed)
        T,ok=prepare(A,R,D,W)
        if not ok:return finish(True,cheap,None)
        const=Score((),fixed,());W.scalar(const)
        for g in O:
            V=[f for f in T if g in f.scope];T=[f for f in T if g not in f.scope];W.eliminated+=1
            if not V:
                const=const.choose(g,cheap[g],B[g][cheap[g]]);W.scalar(const);continue
            while len(V)>1:
                # Safe actual support-product/dense-union join upper;
                # a heuristic order, not optimum time or infeasibility.
                def key(ab):
                    i,j=ab;s=set(V[i].scope)|set(V[j].scope)
                    return min(len(V[i].rows)*len(V[j].rows),prod(len(D[g])for g in s)),len(s),i,j
                i,j=min(((i,j)for j in range(len(V))for i in range(j)),key=key);X,Y=V[i],V[j];Z=join(X,Y,W);W.drop(X);W.drop(Y);V=[v for k,v in enumerate(V)if k not in (i,j)]+[Z]
                if not Z.rows:return finish(True,cheap,None)
            X=V[0];Z=project(X,g,B[g],C,W);W.drop(X)
            if not Z.rows:return finish(True,cheap,None)
            if Z.scope:T.append(Z)
            else:const=const.mul(Z.rows[()],W);W.drop(Z);W.scalar(const)
        for f in T:
            if f.scope or not f.rows:raise RuntimeError("scalar parameter closure")
            const=const.mul(f.rows[()],W);W.drop(f);W.scalar(const)
        d=tuple(j for g,j in const.witness)
        if tuple(g for g,j in const.witness)!=tuple(range(A.n)):raise RuntimeError("complete global assignment")
        z=replay(A,R,d,fixed,B,W)
        if z!=const:raise RuntimeError("full exact paid score replay")
        return finish(True,d,z)
    except Refused as e:return finish(False,cheap,seed,str(e))
