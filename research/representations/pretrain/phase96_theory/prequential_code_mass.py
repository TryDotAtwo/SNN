"""Exact canonical or description-coded Kraft sums over finite row
boxes and proper local causal likelihood factors. Sum-product, NOT MAP.
No dominated assignment is discarded. Arbitrary exact external ADD
likelihood roots follow the verified positive-prefix-care ABI."""
from fractions import Fraction as F
from collections import Counter,defaultdict
from itertools import product
from math import prod
from time import perf_counter
from latent_capture_factor import uv,cap,Refused
from parameter_map_ve import inspect,eval_local
from global_row_code import Policy,field,packed_bytes,MODES
def fracwire(q):return uv(q.numerator)+uv(q.denominator)
def scope(A,r):return tuple(sorted({A.head(i)for i in A.reachable((r,))if A.head(i)<A.n}))
class Canon:
    def __init__(self,B,D):
        # At <=256 used entries ULEB map never shorter than packed.
        P=Policy(B,D,'packed');self.P=P;self.B=B;self.D=P.D;self.n=P.n;self.users=P.users
        if P.closed_unique:self.kind='add';self.P=Policy(B,D,'direct')
        elif P.kmax<=256:self.kind='pair';self.Q=Policy(B,D,'direct')
        else:self.kind='hist';self.P=Policy(B,D,'uleb')
    def zero(self):return (0,self.P.zero())if self.kind=='pair'else self.P.zero()
    def choose(self,s,E,g,j):
        return (self.Q.choose(s[0],E,g,j),self.P.choose(s[1],E,g,j))if self.kind=='pair'else self.P.choose(s,E,g,j)
    def merge(self,x,y,E):
        return (self.Q.merge(x[0],y[0],E),self.P.merge(x[1],y[1],E))if self.kind=='pair'else self.P.merge(x,y,E)
    def exact(self,s,E):
        if len(E)!=self.n:raise ValueError("full code mass")
        P=self.P
        if self.kind=='add':return P.exact(s,E)
        if self.kind=='pair':return min(self.Q.exact(s[0],E),P.exact(s[1],E))
        k=len(s);b=sum(P.bytes[j]for j,c in s);direct=P.fixed+sum(P.bytes[j]*c for j,c in s);packed=P.fixed+len(uv(k))+b+packed_bytes(P.n,k)
        return min(direct,packed,P.exact(s,E))
    def sigwire(self,s):return uv(s[0])+self.P.sigwire(s[1])if self.kind=='pair'else self.P.sigwire(s)
    def upper(self,E):return min(prod(len(self.D[g])for g in E),self.Q.upper(E)*self.P.upper(E))if self.kind=='pair'else self.P.upper(E)
class Table:
    def __init__(self,S,E):self.S=tuple(S);self.E=frozenset(E);self.rows={};self.count=self.payload=0
class Work:
    def __init__(self,max_cells=None,max_live=None,max_pairs=None,max_payload=None,max_bits=None,max_output_rows=None):
        self.ccap=cap(max_cells);self.lcap=cap(max_live);self.pcap=cap(max_pairs);self.bcap=cap(max_payload);self.wcap=cap(max_bits);self.ocap=cap(max_output_rows)
        self.cells=self.edges=self.live=self.payload=self.peak_live=self.peak_payload=self.peak_bits=self.pairs=self.summed=self.projected=self.indexed=self.out_rows=self.out_payload=self.profiles=self.scans=self.fee_finalized=self.product_ops=0
    def check(self,q):
        b=max(q.numerator.bit_length(),q.denominator.bit_length());self.peak_bits=max(b,self.peak_bits)
        if self.wcap is not None and b>self.wcap:raise Refused("retained rational coefficient bits")
        return q
    def put(self,T,x,s,p,P):
        if not p:return
        R=T.rows.get(x);old=F(0)if R is None else R.get(s,F(0));q=self.check(old+p);n=int(not old)
        b=sum(map(lambda j:len(uv(j)),x))+len(P.sigwire(s));d=len(fracwire(q))+(b if n else -len(fracwire(old)))
        if self.lcap is not None and self.live+n>self.lcap:raise Refused("live mass signature cap")
        if self.bcap is not None and self.payload+d>self.bcap:raise Refused("mass signature payload cap")
        if R is None:R=T.rows.setdefault(x,{})
        R[s]=q;T.count+=n;T.payload+=d;self.live+=n;self.payload+=d;self.summed+=int(bool(old));self.peak_live=max(self.peak_live,self.live);self.peak_payload=max(self.peak_payload,self.payload)
    def drop(self,T):self.live-=T.count;self.payload-=T.payload
    def pair(self):
        if self.pcap is not None and self.pairs>=self.pcap:raise Refused("mass join pairs cap")
        self.pairs+=1
    def cell(self):
        if self.ccap is not None and self.cells>=self.ccap:raise Refused("raw local factor cells")
        self.cells+=1
    def output(self,R,x,p):
        if not p:return
        old=R.get(x,F(0));q=self.check(old+p);n=int(not old);d=len(fracwire(q))+(sum(len(uv(j))for j in x)if n else -len(fracwire(old)))
        if self.ocap is not None and len(R)+n>self.ocap:raise Refused("mass marginal rows cap")
        if self.bcap is not None and self.payload+self.out_payload+d>self.bcap:raise Refused("mass output payload cap")
        R[x]=q;self.out_payload+=d;self.out_rows+=n;self.peak_payload=max(self.peak_payload,self.payload+self.out_payload)
    def report(self):return {k:v for k,v in vars(self).items()if type(v)==int}
def plan(scopes,P,keep,W=None):
    # Named structural label upper, not a wall forecast.
    T=[(frozenset(s),frozenset())for s in scopes];G=set(range(P.n))-set(keep);O=[];peak=max((prod(len(P.D[j])for j in s)for s in scopes),default=1);work=0
    def stat(g):
        if W is not None:W.profiles+=1;W.scans+=len(T)
        B=[(s,E)for s,E in T if g in s];U=frozenset().union(*(s for s,E in B))if B else frozenset((g,));E=frozenset().union(*(E for s,E in B))if B else frozenset();pre=prod(len(P.D[j])for j in U)*P.upper(E)
        return pre,prod(len(P.D[j])for j in U-{g})*P.upper(E|{g}),g,U-{g},E|{g}
    while G:
        a,b,g,S,E=min(map(stat,G),key=lambda t:t[:3]);G.remove(g);T=[(s,V)for s,V in T if g not in s]+[(S,E)];O.append(g);peak=max(peak,a,b);work+=a+b
    E=frozenset(range(P.n))-frozenset(keep);tail=prod(len(P.D[j])for j in keep)*P.upper(E);return tuple(O),max(peak,tail),work+tail
def join(X,Y,P,W):
    if X.E&Y.E:raise RuntimeError("same group eliminated twice")
    E=X.E|Y.E;S=tuple(sorted(set(X.S)|set(Y.S)));I=tuple(sorted(set(X.S)&set(Y.S)))
    if len(X.rows)>len(Y.rows):X,Y=Y,X
    i=tuple(X.S.index(g)for g in I);j=tuple(Y.S.index(g)for g in I);a={g:k for k,g in enumerate(X.S)};b={g:k for k,g in enumerate(Y.S)};Z=tuple((0,a[g])if g in a else(1,b[g])for g in S);T=Table(S,E);H=defaultdict(list)
    for x,V in X.rows.items():H[tuple(x[k]for k in i)].append((x,V))
    W.indexed+=len(X.rows)+len(Y.rows)
    for y,U in Y.rows.items():
        for x,V in H.get(tuple(y[k]for k in j),()):
            z=tuple((x,y)[h][k]for h,k in Z)
            for (s,p),(t,q) in product(V.items(),U.items()):
                W.pair();W.product_ops+=1;W.put(T,z,P.merge(s,t,E),W.check(p*q),P)
    return T
def combine(T,P,W):
    T=list(T)
    if not T:
        Z=Table((),());W.put(Z,(),P.zero(),F(1),P);return Z
    while len(T)>1:
        i,j=min(((i,j)for j in range(len(T))for i in range(j)),key=lambda z:(T[z[0]].count*T[z[1]].count,z));X,Y=T[i],T[j];Z=join(X,Y,P,W);W.drop(X);W.drop(Y);T=[v for k,v in enumerate(T)if k not in(i,j)]+[Z]
    return T[0]
def project(T,g,P,W):
    i=T.S.index(g);Z=Table(T.S[:i]+T.S[i+1:],T.E|{g})
    for x,V in T.rows.items():
        for s,p in V.items():
            W.projected+=1;W.put(Z,x[:i]+x[i+1:],P.choose(s,T.E,g,x[i]),p,P)
    return Z
def route(A,R,D,P,keep,limits):
    W=Work(**limits);order,peak,price=plan([s for r,n,s in R],P,keep,W);out={};T=[]
    try:
        if W.ccap is not None and sum(prod(len(D[g])for g in s)for r,n,s in R)>W.ccap:raise Refused("local factor cell forecast")
        for r,n,s in R:
            X=Table(s,())
            for x in product(*(D[g]for g in s)):
                W.cell();p=eval_local(A,r,s,x,W)
                # Bound a power's obvious numerator/denominator width
                # before forming it when this suffices to refuse.
                if p and n>1 and W.wcap is not None and max(0,max(p.numerator.bit_length(),p.denominator.bit_length())-1)*n+1>W.wcap:raise Refused("raw factor rational power width")
                if p:W.put(X,x,P.zero(),W.check(p**n),P)
            if not X.rows:return out,True,W.report(),None
            T.append(X)
        for g in order:
            V=[v for v in T if g in v.S];T=[v for v in T if g not in v.S]
            if V:
                X=combine(V,P,W);Z=project(X,g,P,W);W.drop(X)
            else:
                Z=Table((),(g,))
                for j in D[g]:W.put(Z,(),P.choose(P.zero(),frozenset(),g,j),F(1),P)
            if not Z.rows:return out,True,W.report(),None
            T.append(Z)
        # Every kept group is specific to each output key; add free
        # missing kept groups as unit tables before final code fee.
        seen=set().union(*(set(v.S)for v in T))
        for g in keep:
            if g not in seen:
                X=Table((g,),())
                for j in D[g]:W.put(X,(j,),P.zero(),F(1),P)
                T.append(X)
        X=combine(T,P,W)
        if X.S!=keep or X.E!=frozenset(range(P.n))-set(keep):raise RuntimeError("complete code evidence state")
        for x,V in X.rows.items():
            for sig,p in V.items():
                E=X.E
                for g,j in zip(keep,x):sig=P.choose(sig,E,g,j);E=E|{g}
                fee=P.exact(sig,E)
                if W.wcap is not None and 8*fee+1>W.wcap:raise Refused("code-ticket denominator width")
                W.fee_finalized+=1;W.output(out,x,W.check(p*F(1,1<<(8*fee))))
        W.drop(X)
        return out,True,W.report(),None
    except Refused as e:return {},False,W.report(),str(e)
def policies(B,D,prior):
    if prior=='canonical':return (Canon(B,D),)
    if prior=='descriptions':return tuple(Policy(B,D,m)for m in MODES)
    raise ValueError("physical code prior")
def marginal(A,events,B,D=None,keep=(),prior='canonical',**limits):
    """Unnormalized sum of exact physical code tickets times full
    selected causal product. Return no partial answer on resource refusal.
    Named caps per route and output; host limb temporaries separately."""
    R,D0,_,meta=inspect(A,events,D);D=B.allowed(D0);keep=tuple(sorted(set(keep)))
    if A.D!=B.domains or any(not 0<=g<B.n for g in keep):raise ValueError("code factor domains")
    t=perf_counter();out={};reports=[]
    for P in policies(B,D,prior):
        X,ok,W,why=route(A,R,D,P,keep,limits);reports.append(dict(route=P.kind,work=W,reason=why))
        if not ok:return dict(certified=False,masses={},routes=reports,seconds=perf_counter()-t)
        for k,v in X.items():
            z=out.get(k,F(0))+v;b=max(z.numerator.bit_length(),z.denominator.bit_length())
            if limits.get('max_bits') is not None and b>limits['max_bits']:return dict(certified=False,masses={},routes=reports,reason="cross-mode sum width",seconds=perf_counter()-t)
            out[k]=z
        if limits.get('max_output_rows') is not None and len(out)>limits['max_output_rows']:return dict(certified=False,masses={},routes=reports,reason="cross-mode result rows",seconds=perf_counter()-t)
        if limits.get('max_payload') is not None and sum(sum(len(uv(j))for j in x)+len(fracwire(p))for x,p in out.items())>limits['max_payload']:return dict(certified=False,masses={},routes=reports,reason="cross-mode result payload",seconds=perf_counter()-t)
    if any(v<=0 for v in out.values())or sum(out.values(),F(0))>1:raise RuntimeError("physical Kraft sum or probability contract")
    return dict(certified=True,masses=out,routes=reports,seconds=perf_counter()-t,inspection=meta)
def total(A,E,B,D=None,prior='canonical',**limits):
    R=marginal(A,E,B,D,(),prior,**limits)
    return (R['masses'].get((),F(0))if R['certified']else None),R
def indicators(A,E):
    # Exact positive-care conjunction via local indicator factors;
    # no numeric replay likelihood enters birth posterior.
    C={};out=[]
    for r,n in E:
        for i in A.reachable((r,)):
            if i in C:continue
            g,V=A.N[i];C[i]=A.const(int(V>0))if g==A.n else A.node(g,tuple(C[j]for j in V))
        if C[r]!=A.one:out.append((C[r],1))
    return tuple(sorted(set(out)))
def project_cost(A,E,roots,B,D,prior):
    S=tuple(scope(A,r)for r,n in E);K=tuple(sorted(set().union(*(set(s)for s in roots))));P=policies(B,D,prior)
    def cost(V):return sum(plan(S,p,s)[2]for p in P for s in V)
    singles=tuple(sorted(set(roots)));a=cost((K,));b=cost(singles)
    return ((K,)if a<=b else singles),dict(joint_proxy=a,separate_proxy=b,selected='joint'if a<=b else 'separate')
def predictive(A,E,events,B,D,prior='canonical',**limits):
    """All candidate next roots from a common current state. Properness
    on positive prior care is provider contract, verified in aggregate.
    Keep query scopes for exact posterior marginals, not one global ADD."""
    R={y:scope(A,r)for y,r in events.items()};Q,planmeta=project_cost(A,E,tuple(R.values()),B,D,prior);out={};rep=[];Z=None;dot=0
    for s in Q:
        M=marginal(A,E,B,D,s,prior,**limits);rep.append(M)
        if not M['certified']:return None,None,dict(plan=planmeta,marginals=rep)
        V=M['masses'];z=sum(V.values(),F(0))
        if Z is not None and Z!=z:raise RuntimeError("marginal normalization")
        Z=z
        for y,g in R.items():
            if not set(g)<=set(s)or y in out:continue
            at=tuple(s.index(i)for i in g);out[y]=sum((p*eval_local(A,events[y],g,tuple(x[k]for k in at))for x,p in V.items()),F(0));dot+=len(V)
            if limits.get('max_bits') is not None and max(out[y].numerator.bit_length(),out[y].denominator.bit_length())>limits['max_bits']:return None,None,dict(plan=planmeta,reason="query dot coefficient width",marginals=[{k:v for k,v in m.items()if k!='masses'}for m in rep],query_dot_terms=dot)
    if Z is None or set(out)!=set(events)or sum(out.values(),F(0))!=Z:raise ValueError("whole next law on positive care required")
    return Z,out,dict(plan=planmeta,marginals=[{k:v for k,v in m.items()if k!='masses'}for m in rep],query_dot_terms=dot)
