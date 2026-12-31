"""Local symbolic causal factor filter for one shared finite tied
parameter domain. Terms are unnormalized raw path event masses;
private independent component laws normalized only on their care.
No flat union of all hidden configurations, no parameter redraw."""
from dataclasses import dataclass
from collections import defaultdict
from math import prod
from latent_symbolic_factor import Table,Rep
from latent_symbolic_merge import normalized,merge,mixture_wire
from latent_capture_factor import Work,make_plan,cap,STOP
from stack_condition_core import Refused,uv
def scalar(A,z):return Table.make(A,(),{():z})
def join(A,X,Y,W):
    if not X.scope:
        z=X.rows[0][1]if X.rows else A.zero
        return Table.make(A,Y.scope,{x:A.mul(p,z)for x,p in Y.rows})
    if not Y.scope:return join(A,Y,X,W)
    s=tuple(sorted(set(X.scope)|set(Y.scope)));V=tuple(sorted(set(X.scope)&set(Y.scope)))
    if len(X.rows)>len(Y.rows):X,Y=Y,X
    xi=tuple(X.scope.index(v)for v in V);yi=tuple(Y.scope.index(v)for v in V);a={v:i for i,v in enumerate(X.scope)};b={v:i for i,v in enumerate(Y.scope)}
    U=tuple((0,a[v])if v in a else(1,b[v])for v in s);D=defaultdict(list);R={}
    W.rows_read+=len(X.rows)+len(Y.rows)
    for x,p in X.rows:D[tuple(x[i]for i in xi)].append((x,p))
    for y,q in Y.rows:
        for x,p in D.get(tuple(y[i]for i in yi),()):
            W.pair();z=A.mul(p,q)
            if z==A.zero:continue
            k=tuple((x,y)[i][j]for i,j in U)
            if k in R:raise RuntimeError("unique join row")
            W.records(len(R)+1);R[k]=z
    return Table.make(A,s,R)
def project(A,X,keep,W):
    keep=set(keep);s=tuple(v for v in X.scope if v in keep)
    if s==X.scope:return X
    ix=tuple(X.scope.index(v)for v in s);R={}
    for x,p in X.rows:
        W.projected+=1;k=tuple(x[i]for i in ix)
        if k not in R:W.records(len(R)+1)
        R[k]=A.add(R.get(k,A.zero),p)
    return Table.make(A,s,R)
def rename(A,T,D):
    s=tuple(D.get(v,v)for v in T.scope);I=tuple(sorted(range(len(s)),key=s.__getitem__))
    return Table.make(A,tuple(s[i]for i in I),{tuple(x[i]for i in I):p for x,p in T.rows})
def groups(Fs):
    G=[];Q=[]
    for f in Fs:
        if not f.scope:Q.append(f);continue
        s=set(f.scope);R=[f];U=[]
        for t,V in G:
            if s&t:s|=t;R.extend(V)
            else:U.append((t,V))
        U.append((s,R));G=U
    return tuple((tuple(sorted(s)),tuple(V))for s,V in sorted(G,key=lambda z:tuple(sorted(z[0])))),tuple(Q)
def contract(A,Fs,keep,W):
    Fs=tuple(Fs);keep=tuple(sorted(keep))
    if not Fs:
        if keep:raise ValueError("free symbolic variable")
        return scalar(A,A.one)
    V={}
    for f in Fs:
        for j,v in enumerate(f.scope):
            s=V.setdefault(v,set());s.update(x[j]for x,p in f.rows)
    if not set(keep)<=set(V):raise ValueError("free symbolic variable")
    dom={v:len(s)for v,s in V.items()};P=make_plan(Fs,keep,dom,False);Q=make_plan(Fs,keep,dom,True);W.plans+=2
    def price(r):
        ok=(W.rcap is None or r['peak_upper']<=W.rcap)and(W.pcap is None or W.pairs+r['pair_upper']<=W.pcap)
        return(not ok,r['pair_upper'],r['peak_upper'],r['kind']!='direct')
    R=min((P,Q),key=price);W.direct+=R['kind']=='direct';W.elimination+=R['kind']=='eliminate';V={i:f for i,f in enumerate(Fs)}
    for op,a,b,j in R['ops']:
        V[j]=join(A,V.pop(a),V.pop(b),W)if op=='j'else project(A,V.pop(a),b,W)
    return V[R['out']]
@dataclass(frozen=True)
class Arm:
    y:int
    dst:object
    table:Table # actual local subkernel of old reads + new births
    births:tuple=()
    retire:tuple=()
    rename:tuple=()
    def __post_init__(self):
        object.__setattr__(self,'births',tuple(self.births));object.__setattr__(self,'retire',tuple(self.retire));object.__setattr__(self,'rename',tuple(tuple(x)for x in self.rename))
    def check(self,R):
        S=set(R.scope);B=set(self.births);D=dict(self.rename);T=set(self.retire)
        if type(self.y)!=int or not 0<=self.y<=STOP or len(B)!=len(self.births)or len(T)!=len(self.retire)or len(D)!=len(self.rename)or B&S or not T<=S or any(type(v)!=int or v<1 for v in B)or not B<=set(self.table.scope)or not set(self.table.scope)<=S|B:raise ValueError("symbolic arm interface")
        live=(S|B)-T
        if not set(D)<=live or any(type(v)!=int or v<1 for v in D.values())or len({D.get(v,v)for v in live})!=len(live):raise ValueError("symbolic alias rename")
        self.table.check(R.A);return set(self.table.scope)&S,T,D
def bundle(A,arms):
    """Exact disjoint source alternatives with identical local
    destination/write/read shape can be summed BEFORE posterior split."""
    D=defaultdict(dict);Q={}
    for a in arms:
        k=(a.y,a.dst,a.table.scope,a.births,a.retire,a.rename);R=D[k];Q[k]=a
        for x,p in a.table.rows:R[x]=A.add(R.get(x,A.zero),p)
    return tuple(Arm(a.y,a.dst,Table.make(A,a.table.scope,D[k]),a.births,a.retire,a.rename)for k,a in Q.items())
def query(R,a,W,C=None,T=None):
    A=R.A;V,S,D=a.check(R);k=tuple(sorted(V));T=normalized(R)if T is None else T
    if C is not None and k in C:q=C[k]
    else:
        Q=[project(A,f,V,W)for f in T if set(f.scope)&V];q=contract(A,Q,V,W)
        if C is not None:C[k]=q
    z=contract(A,(q,a.table),(),W).total(A)
    return A.mul(R.Z,z)
def update(R,a,W,T=None,care=True):
    A=R.A;V,S,D=a.check(R);T=normalized(R)if T is None else T
    Fs=[];keep=[]
    for f in T:
        if set(f.scope)&(V|S):Fs.append(f)
        else:keep.append(f)
    Fs.append(a.table);G,Q=groups(Fs);z=R.Z
    for q in Q:z=A.mul(z,q.total(A))
    for s,P in G:
        f=contract(A,P,set(s)-S,W);m=f.total(A);z=A.mul(z,m)
        if f.scope:keep.append(f.divide(A,m))
    if z==A.zero:return None
    T=tuple(sorted((rename(A,f,D)for f in keep),key=lambda f:f.scope))
    if tuple(sorted(v for f in T for v in f.scope))!=tuple(sorted(D.get(v,v)for v in(set(R.scope)|set(a.births))-S)):raise RuntimeError("symbolic live variables")
    P=Rep(A,3,z,T)
    if care:
        c=A.div(z,z)
        if c!=A.one:
            try:
                Q=Rep(A,3,z,tuple(f.care(A,c)for f in T))
                if len(Q.wire())<len(P.wire()):P=Q
            except Refused:pass # optional compression refused, exact P remains
    return P
@dataclass(frozen=True)
class Term:
    ctrl:object
    rep:Rep
def coalesce(A,terms,try_merge=False):
    # Identical actual normalized factor functions on full domain
    # -> exact sum of term masses. Care sets may differ safely.
    D={};n0=len(terms);proofs=[]
    for t in terms:
        R=t.rep;T=normalized(R);k=(t.ctrl,T)
        if k in D:
            q=D[k];D[k]=Term(t.ctrl,Rep(A,3,A.add(q.rep.Z,R.Z),T))
        else:D[k]=Term(t.ctrl,Rep(A,3,R.Z,T))
    V=tuple(D.values())
    if try_merge:
        Q=defaultdict(list)
        for t in V:Q[t.ctrl,tuple(f.scope for f in t.rep.T)].append(t.rep)
        V=[]
        for(k,s),M in Q.items():
            if len(M)>1:R,p=merge(M);proofs.append(p)
            else:R=M
            V.extend(Term(k,r)for r in R)
        V=tuple(V)
    return V,n0-len(V),tuple(proofs)
class Filter:
    """Symbolic raw prefix/censor law across all tied assignments.
    Provider(h,ctrl,rep,selected=None) supplies actual proper local
    arms, same visible prefix and disjoint latent choices. It may
    integrate effects for whole next-law query, selected updates
    preserve all future state. No hidden framing labels needed.
    """
    def __init__(self,A,ctrl,rep,provider,work=None,care=True,try_merge=False,max_terms=None):
        if rep.A is not A:raise ValueError("parameter domain")
        self.A=A;self.provider=provider;self.T=(Term(ctrl,rep),);self.Z=rep.Z;self.h=b'';self.done=False;self.last=None
        self.W=Work()if work is None else work;self.care=care;self.try_merge=try_merge;self.cap=cap(max_terms)
        self.arm_visits=self.bundled=self.updates=self.queries=self.coalesced=0;self.peak_terms=1;self.merge_reports=[]
    def fork(self):
        Q=object.__new__(Filter);Q.__dict__=dict(self.__dict__);Q.merge_reports=list(self.merge_reports)
        return Q # immutable terms/history, shared charged A and W prep
    def arms(self,t,y):
        V=tuple(self.provider(self.h,t.ctrl,t.rep,y));self.arm_visits+=len(V);Q=bundle(self.A,V);self.bundled+=len(V)-len(Q);return Q
    def law(self):
        if self.done:raise ValueError("stopped")
        A=self.A;L={}
        for t in self.T:
            C={};T=normalized(t.rep)
            for a in self.arms(t,None):
                z=query(t.rep,a,self.W,C,T);L[a.y]=A.add(L.get(a.y,A.zero),z)
        if A.sum(L.values())!=self.Z:raise ValueError("symbolic whole next law not normalized on all active assignments")
        self.last=L;self.queries+=1;return L
    def observe(self,y):
        if self.done or type(y)!=int or not 0<=y<=STOP:raise ValueError("symbolic observation")
        A=self.A;T=[];z=A.zero
        for t in self.T:
            Q=normalized(t.rep)
            for a in self.arms(t,y):
                if a.y!=y:raise ValueError("selected branch")
                if y==STOP:z=A.add(z,query(t.rep,a,self.W,T=Q));continue
                r=update(t.rep,a,self.W,Q,self.care)
                if r is not None:
                    if self.cap is not None and len(T)>=self.cap:raise Refused("symbolic term build cap")
                    T.append(Term(a.dst,r));z=A.add(z,r.Z)
        if self.last is not None and z!=self.last.get(y,A.zero):raise ValueError("selected effects differ from whole-law symbolic function")
        R,k,P=coalesce(A,T,self.try_merge)
        if y!=STOP and A.sum(t.rep.Z for t in R)!=z:raise RuntimeError("symbolic coalescence mass")
        # Commit only after actual exact operations, no numerical
        # baseline-positive pruning. Sunk arena/work retained on refusal.
        self.T=R;self.Z=z;self.last=None;self.done=y==STOP;self.h+=b''if self.done else bytes((y,));self.updates+=1
        self.coalesced+=k;self.merge_reports.extend(P);self.peak_terms=max(self.peak_terms,len(R));return z
    def report(self):
        b=0;n=0
        if self.T:
            w,n=mixture_wire(tuple(t.rep for t in self.T));b=len(w)
        return dict(raw_bytes=len(self.h),terms=len(self.T),peak_terms=self.peak_terms,term_mixture_wire_bytes=b,reachable_nodes=n,
            arm_visits=self.arm_visits,bundled_alternatives=self.bundled,updates=self.updates,queries=self.queries,coalesced=self.coalesced,merge_reports=self.merge_reports,work=self.W.report(),arena=self.A.report())
