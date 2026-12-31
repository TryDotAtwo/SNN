"""Exact local parameter factor elimination with nonadditive global
row-code resource signatures and actual hard total byte budget."""
from dataclasses import dataclass
from collections import defaultdict
from itertools import product
from math import prod
from time import perf_counter
from latent_capture_factor import uv,cap,Refused
from latent_independence_compare import Compare
from parameter_map_ve import Score,inspect,eval_local,replay
from global_row_code import Policy,offered_modes
@dataclass(frozen=True)
class Label:
    sig:object
    score:Score
class Prep:
    def __init__(self,A,events,D,max_cells=None,max_payload=None):
        self.A=A;self.R,self.D,_,self.meta=inspect(A,events,D);self.F=[];self.cells=self.edges=self.payload=self.rows=0;self.refused=None;self.positive=True
        cap(max_cells);cap(max_payload);p=sum(prod(len(self.D[g])for g in s)for r,n,s in self.R)
        if max_cells is not None and p>max_cells:self.refused="local raw factor preparation cap";return
        try:
            for r,n,s in self.R:
                R={}
                for x in product(*(self.D[g]for g in s)):
                    self.cells+=1;p=eval_local(A,r,s,x,self)
                    if not p:continue
                    v=Score.event(p,n);b=sum(len(uv(j))for j in x)+len(v.wire())
                    if max_payload is not None and self.payload+b>max_payload:raise Refused("raw factor preparation payload")
                    R[x]=v;self.payload+=b;self.rows+=1
                self.F.append((s,R))
                if not R:self.positive=False;break
        except Refused as e:self.refused=str(e)
    def report(self):return dict(local_cells=self.cells,decision_edges=self.edges,raw_factor_payload=self.payload,raw_factor_rows=self.rows,positive_support=self.positive if self.refused is None else None,refused=self.refused,inspection=self.meta)
class Table:
    def __init__(self,S,E):
        self.scope=tuple(S);self.E=frozenset(E);self.rows={};self.count=self.payload=0
class Work:
    def __init__(self,base_payload=0,*,plain=False,max_labels=None,max_table_labels=None,max_join_pairs=None,max_payload=None):
        self.lcap=cap(max_labels);self.tcap=cap(max_table_labels);self.pcap=cap(max_join_pairs);self.bcap=cap(max_payload)
        self.plain=bool(plain);self.base=base_payload;self.live=self.payload=self.peak_labels=self.peak_table=self.pairs=self.projected=self.indexed=self.dominance_tests=self.dominated=self.budget_pruned=self.merge_terms=self.peak_frontier=self.strong_bounds=0;self.peak_payload=base_payload
        if self.bcap is not None and self.base>self.bcap:raise Refused("retained raw factor payload")
    def size(self,k,v,P):
        return sum(len(uv(j))for j in k)+len(P.sigwire(v.sig))+len(v.score.wire())
    def pair(self):
        if self.pcap is not None and self.pairs>=self.pcap:raise Refused("code signature join cap")
        self.pairs+=1
    def insert(self,T,k,v,P,C,budget):
        if budget is not None:
            self.strong_bounds+=1
            if P.lower(v.sig,T.E,True)>budget:self.budget_pruned+=1;return
        old=T.rows.get(k,());keep=[];removed=[]
        for b in old:
            if self.plain:
                # Additive actual code and provably nonbinding total
                # cap: no resource frontier needed, ordinary paid max.
                a0=Score(v.score.powers,v.sig,v.score.witness);b0=Score(b.score.powers,b.sig,b.score.witness)
                self.dominance_tests+=1;c=C.compare(a0.objective(),b0.objective())
                if c<0 or c==0 and(a0.fee,a0.witness)>=(b0.fee,b0.witness):self.dominated+=1;return
                removed.append(b);continue
            x=P.dominates(b.sig,v.sig);y=P.dominates(v.sig,b.sig)
            if x or y:
                self.dominance_tests+=1;c=C.compare(dict(b.score.powers),dict(v.score.powers))
                if x and(c>0 or c==0 and b.score.witness<=v.score.witness):self.dominated+=1;return
                if y and(c<0 or c==0 and v.score.witness<=b.score.witness):removed.append(b);continue
            keep.append(b)
        n=1-len(removed);d=self.size(k,v,P)-sum(self.size(k,z,P)for z in removed);nr=self.live+n;nb=self.payload+d
        if self.lcap is not None and nr>self.lcap:raise Refused("retained code signature label cap")
        if self.tcap is not None and T.count+n>self.tcap:raise Refused("per-table code signature label cap")
        if self.bcap is not None and nb+self.base>self.bcap:raise Refused("code signature payload cap")
        T.rows[k]=tuple(keep)+(v,);T.count+=n;T.payload+=d;self.live=nr;self.payload=nb;self.dominated+=len(removed)
        self.peak_labels=max(self.peak_labels,nr);self.peak_table=max(self.peak_table,T.count);self.peak_payload=max(self.peak_payload,nb+self.base);self.peak_frontier=max(self.peak_frontier,len(T.rows[k]))
    def drop(self,T):self.live-=T.count;self.payload-=T.payload
    def report(self):return dict(raw_factor_payload=self.base,peak_live_labels=self.peak_labels,peak_table_labels=self.peak_table,peak_key_frontier=self.peak_frontier,
        peak_named_payload_bytes=self.peak_payload,join_label_pairs=self.pairs,projected_labels=self.projected,indexed_rows=self.indexed,
        dominance_comparisons=self.dominance_tests,dominated_labels=self.dominated,budget_pruned_labels=self.budget_pruned,strong_code_bounds=self.strong_bounds,plain_paid=self.plain,score_merge_terms=self.merge_terms,last_labels=self.live)
def planner(F,P):
    T=[(frozenset(s),frozenset())for s,R in F];G=set(range(P.n));O=[];profiles=scans=0;peak=1;op=0
    def profile(g):
        nonlocal profiles,scans
        profiles+=1;scans+=len(T);B=[(s,E)for s,E in T if g in s];U=frozenset().union(*(s for s,E in B))if B else frozenset((g,));E=frozenset().union(*(E for s,E in B))|{g} if B else frozenset((g,))
        base=prod(len(P.D[j])for j in U-{g});sig=P.upper(E)
        return base*sig,base*len(P.D[g]),g,U-{g},E
    while G:
        q,u,g,S,E=min(map(profile,G),key=lambda t:t[:3]);G.remove(g);T=[(s,E0)for s,E0 in T if g not in s];T.append((S,E));O.append(g);peak=max(peak,q);op=max(op,sum(bool(v&E)and not v<=E for v in P.users))
    # Include eventual scalar combination; subset signature bound,
    # not runtime guarantee or proof an alternative cannot fit.
    peak=max(peak,P.upper(frozenset(range(P.n))))
    return dict(order=tuple(O),projected_label_upper=peak,planned_open_rows_upper=op,profiles=profiles,scope_scans=scans)
def join(A,B,P,C,W,budget):
    if A.E&B.E:raise RuntimeError("duplicate eliminated group code")
    E=A.E|B.E;s=tuple(sorted(set(A.scope)|set(B.scope)));h=tuple(sorted(set(A.scope)&set(B.scope)))
    if len(A.rows)>len(B.rows):A,B=B,A
    i=tuple(A.scope.index(g)for g in h);j=tuple(B.scope.index(g)for g in h);a={g:p for p,g in enumerate(A.scope)};b={g:p for p,g in enumerate(B.scope)};z=tuple((0,a[g])if g in a else(1,b[g])for g in s)
    H=defaultdict(list);W.indexed+=len(A.rows)+len(B.rows)
    for x,V in A.rows.items():H[tuple(x[k]for k in i)].append((x,V))
    T=Table(s,E)
    for y,U in B.rows.items():
        for x,V in H.get(tuple(y[k]for k in j),()):
            k=tuple((x,y)[h0][p]for h0,p in z)
            for v,w in product(V,U):
                W.pair();r=Label(P.merge(v.sig,w.sig,E),v.score.mul(w.score,W));W.insert(T,k,r,P,C,budget)
    return T
def project(T,g,P,C,W,budget):
    k=T.scope.index(g);E=T.E|{g};R=Table(T.scope[:k]+T.scope[k+1:],E)
    if g in T.E:raise RuntimeError("code group previously selected")
    for x,V in T.rows.items():
        for v in V:
            W.projected+=1;r=Label(P.choose(v.sig,T.E,g,x[k]),v.score.choose(g,x[k],0));W.insert(R,x[:k]+x[k+1:],r,P,C,budget)
    return R
def combine(T,P,C,W,budget):
    T=list(T)
    while len(T)>1:
        def key(q):
            i,j=q;return T[i].count*T[j].count,len(set(T[i].scope)|set(T[j].scope)),i,j
        i,j=min(((i,j)for j in range(len(T))for i in range(j)),key=key);A,B=T[i],T[j];Z=join(A,B,P,C,W,budget);W.drop(A);W.drop(B);T=[x for k,x in enumerate(T)if k not in(i,j)]+[Z]
        if not Z.rows:return Z
    return T[0]
def better(a,b,C):
    if b is None:return True
    z=C.compare(a.objective(),b.objective())
    return z>0 or z==0 and(a.fee,a.witness)<(b.fee,b.witness)
def mode_solve(prep,B,D,mode,budget,C,limits):
    P=Policy(B,D,mode);t=perf_counter();F=prep.F;Q=None;W=None;lo=P.lower(P.zero(),frozenset(),True)
    def result(cert,assignment=None,score=None,reason=None):
        return dict(certified=cert,mode=mode,positive=score is not None,assignment=assignment,powers=()if score is None else score.powers,
           fee_bytes=None if score is None else score.fee,reason=reason,policy=P.kind,dictionary_candidates=len(P.rows),code_lower=lo,
           plan=Q,work=None if W is None else W.report(),seconds=perf_counter()-t)
    if budget is not None and lo>budget:return result(True,reason="proven mode byte lower")
    Q=planner(F,P);plain=P.kind=='add' and(budget is None or P.fixed+P.extra+sum(max(P.bytes[j]for j in v.values())for v in P.id)<=budget)
    try:
        W=Work(prep.payload,plain=plain,**limits)
        if not prep.positive:return result(True)
        T=[]
        for s,R in F:
            f=Table(s,())
            for x,v in R.items():W.insert(f,x,Label(P.zero(),v),P,C,budget)
            if not f.rows:return result(True)
            T.append(f)
        for g in Q['order']:
            V=[f for f in T if g in f.scope];T=[f for f in T if g not in f.scope]
            if not V:
                Z=Table((),(g,))
                for j in D[g]:W.insert(Z,(),Label(P.choose(P.zero(),frozenset(),g,j),Score().choose(g,j,0)),P,C,budget)
            else:
                X=combine(V,P,C,W,budget)
                if not X.rows:return result(True)
                Z=project(X,g,P,C,W,budget);W.drop(X)
            if not Z.rows:return result(True)
            T.append(Z)
        X=combine(T,P,C,W,budget)
        if not X.rows:return result(True)
        if X.scope or X.E!=frozenset(range(B.n)):raise RuntimeError("complete code frontier")
        z=None
        for v in X.rows[()]:
            fee=P.exact(v.sig,X.E);r=Score(v.score.powers,fee,v.score.witness)
            if better(r,z,C):z=r
        if tuple(g for g,v in z.witness)!=tuple(range(B.n)):raise RuntimeError('complete parameter witness')
        d=tuple(v for g,v in z.witness);wire=B.wire(d,mode)
        if len(wire)!=z.fee or budget is not None and len(wire)>budget:raise RuntimeError("actual mode wire fee")
        R=replay(prep.A,prep.R,d,0,tuple((0,)*n for n in prep.A.D))
        if R is None or R.powers!=z.powers:raise RuntimeError("actual raw score replay")
        return result(True,d,z)
    except Refused as e:return result(False,reason=str(e))
