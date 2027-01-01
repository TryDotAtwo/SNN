"""Optional exact cumulant partition chart for event-owned relations.

Independent actual completed-event parse draws. For k query-edge variables
the moment-cumulant identity splits all products by set partitions of [k].
Mixed-owner or nontrivial constant cumulants vanish. Thus each block factor
only joins actual occurrences from the SAME owner, and the external factor
join need not enforce different owners across blocks. This is exact signed
algebra, not independent edge marginals.

Cumulants and partition lattices: T.P. Speed, 1983,
doi:10.1111/j.1467-842X.1983.tb00391.x.

Direct positive semantics stays fallback. A signed intermediate is never
interpreted as a probability; only complete nonnegative root tensor is.
No fixed arity, no claim of cheap arbitrary-width join or #P inference.
"""
from collections import defaultdict
from itertools import product
from math import factorial
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_relation_memory import Pattern as JPattern,join
from event_owned_relation_moments import _bound,Moments,rows

def _parts(mask):
    """Every set partition exactly once, blocks sorted by least bit."""
    if not mask:yield ();return
    a=mask&-mask;rest=mask^a;t=rest
    while True:
        b=a|t
        for Q in _parts(mask^b):yield (b,)+Q
        if not t:return
        t=(t-1)&rest

def _indices(m):
    while m:
        a=m&-m;yield a.bit_length()-1;m^=a

def _mul(x,y,cap):
    if not x or not y:return 0
    return cap if x>cap//y else x*y

class Signed:
    """Difference of two positive actual directed masses; all arithmetic
    delegates to owner Arithmetic. Exact Fraction routes may cancel early.
    """
    def __init__(self,A):self.A=A;self.zero=(A.zero,A.zero);self.one=(A.one,A.zero)
    def norm(self,x):
        a,b=x;A=self.A
        # Exact endpoint equality implies constants; do not assume shared
        # values merely because two interval enclosures look identical.
        if a[0]==a[1] and b[0]==b[1]:
            d=F(a[0])-F(b[0])
            return (A.number(d),A.zero)if d>=0 else(A.zero,A.number(-d))
        return x
    def add(self,x,y):
        A=self.A;return self.norm((A.add(x[0],y[0]),A.add(x[1],y[1])))
    def mul(self,x,y):
        A=self.A
        return self.norm((A.add(A.mul(x[0],y[0]),A.mul(x[1],y[1])),A.add(A.mul(x[0],y[1]),A.mul(x[1],y[0]))))
    def scale(self,x,q):
        a,b=x;A=self.A;q=F(q)
        if q<0:a,b=b,a;q=-q
        z=A.number(q);return self.norm((A.mul(a,z),A.mul(b,z)))
    @staticmethod
    def nonzero(x):return bool(x[0][1]or x[1][1])
    def positive(self,x):
        a,b=x;lo=F(a[0])-F(b[1]);hi=F(a[1])-F(b[0])
        if hi<0:raise ValueError("complete moment polynomial negative")
        return self.A.bound(max(F(0),lo),hi)

class Chart:
    def __init__(self,G,P,B,A,joint):
        self.G=G;self.P=P;self.B=B;self.A=A;self.L=G.L;self.H=Arena(self.L);self.S=Signed(A);self.M=Moments(A,joint);self.F={};self.R={};self.O={};self.quote={}
    def close(self):
        self.F.clear();self.R.clear();self.O.clear();self.M.close();self.H.close()
    def _put(self,D,k,w):
        S=self.S
        if not S.nonzero(w):return
        if k in D:
            z=S.add(D[k],w)
            if S.nonzero(z):D[k]=z
            else:del D[k]
        else:self.H.add(5+len(k));D[k]=w
    def prepare(self):
        G,P,B,L=self.G,self.P,self.B,self.L;k=len(P.edges)
        # Before constructing mask/subset tables check actual named cap;
        # no arbitrary k threshold. Pure direct route if no meaningful
        # potential reduction or signed exact route unavailable.
        cap=max(0,L.cells-L.live);wc=max(0,L.work-L.used)+1
        if k<2 or k>=max(1,cap.bit_length())or (1<<k)-1>cap:raise Refused("actual cumulant subset geometry")
        n=(1<<k)-1;self.H.add(n)
        direct=1;V=[];cnt=[]
        for i,e in enumerate(P.edges):
            D={};alln=0;V.append({v for j,v in e.links})
            for j in G.candidates(e,B):
                L.charge();x=G.edges[j];alln+=1
                if G.match(P,e,j,B)is None:continue
                if x.required:
                    if x.owner not in D:self.H.add(2);D[x.owner]=[]
                    self.H.add(1);D[x.owner].append(j)
            self.O[i]=D;cnt.append(alln);direct=_mul(direct,alln,wc)
        if not direct:raise Refused("zero direct candidate product")
        costs={};sizes={};work=0;cells=0
        def addwork(x):
            nonlocal work
            work=min(wc,work+x)
            if work>=wc or work>direct:raise Refused("cumulant prep not competitive with direct candidate quote")
        for m in range(1,n+1):
            I=tuple(_indices(m));U=set().union(*(V[i]for i in I));W=set(P.roots)
            for i in _indices(n^m):W.update(V[i])
            R=tuple(sorted(U&W));self.R[m]=R;self.H.add(2+len(R))
            if len(I)==1:q=cnt[I[0]]
            else:
                j=min(I,key=lambda i:len(self.O[i]));q=0
                for o in self.O[j]:
                    L.charge();z=1
                    for i in I:z=_mul(z,len(self.O[i].get(o,())),wc)
                    q=min(wc,q+z)
            # Actual same-owner assignment upper. Möbius partition count
            # and products computed only within admitted work.
            pc=1
            if len(I)>1:
                pc=0
                for J in _parts(m):
                    L.charge();pc=min(wc,pc+1+len(J))
                    if _mul(max(1,q),pc,wc)>direct:raise Refused("cumulant coefficient quote")
            c=_mul(q,max(1,pc),wc);costs[m]=c;addwork(c)
            z=1
            for v in R:
                d=1 if v in B else len(G.values)if P.types[v]is None else len(G.domains.get(P.types[v],()))
                z=_mul(z,d,cap+1)
            sizes[m]=min(q,z);cells=min(cap+1,cells+sizes[m]*(5+len(R)))
            if cells>cap:raise Refused("cumulant factor table geometry")
        for Q in _parts(n):
            L.charge();q=1
            for m in Q:q=_mul(q,sizes[m],wc)
            addwork(q)
        self.quote={"direct_candidate_product":direct,"cumulant_work_quote":work,"cumulant_cells_quote":cells,"subsets":n}
    def _kappa(self,owner,req):
        """Mixed owner zero already enforced; repeated identical req
        occupies multiple formal variables (indicator power idempotent
        ONLY inside each moment, not across cumulant factors)."""
        S=self.S;A=self.A;L=self.L;m=(1<<len(req))-1;Z=S.zero
        for Q in _parts(m):
            L.charge();w=A.one
            for b in Q:
                R=frozenset().union(*(req[i]for i in _indices(b)))
                w=A.mul(w,self.M.get(owner,R))
            c=(-1 if len(Q)%2==0 else 1)*factorial(len(Q)-1)
            Z=S.add(Z,S.scale((w,A.zero),c))
        return Z
    def factor(self,m):
        if m in self.F:return self.F[m]
        G,P,B,S,A,L=self.G,self.P,self.B,self.S,self.A,self.L
        I=tuple(_indices(m));R=self.R[m];D={}
        if len(I)==1:
            i=I[0];e=P.edges[i]
            for j in G.candidates(e,B):
                L.charge(1+len(e.links));x=G.edges[j];Y=G.match(P,e,j,B)
                if Y is None:continue
                w=A.mul(A.number(x.coefficient),self.M.get(x.owner,x.required))
                self._put(D,tuple(Y[v]for v in R),(w,A.zero))
        else:
            i=min(I,key=lambda i:len(self.O[i]))
            # All nontrivial cumulants of constants vanish, so O
            # intentionally contains only actual random requirements.
            H=Arena(L);extent=1+len(P.types)+len(I);H.add(len(I)*extent)
            try:
                for o in self.O[i]:
                    pools=tuple(self.O[j].get(o,())for j in I)
                    for J in product(*pools):
                        L.charge(1+len(J));Y=B;Z=A.one;req=[]
                        for i,j in zip(I,J):
                            e=P.edges[i];x=G.edges[j];Y=G.match(P,e,j,Y)
                            if Y is None:break
                            req.append(x.required);Z=A.mul(Z,A.number(x.coefficient))
                        if Y is None:continue
                        w=S.mul((Z,A.zero),self._kappa(o,req))
                        self._put(D,tuple(Y[v]for v in R),w)
            finally:H.close()
        self.F[m]=D;return D
    def tensor(self):
        G,P,B,S,A,L=self.G,self.P,self.B,self.S,self.A,self.L
        U={};n=(1<<len(P.edges))-1;incident={v for e in P.edges for j,v in e.links}
        for Q in _parts(n):
            L.charge();E=tuple(self.factor(m)for m in Q);R=tuple(self.R[m]for m in Q)
            if any(not D for D in E):continue
            J=join(E,tuple(JPattern(i,r)for i,r in enumerate(R)),L,initial=B)
            try:
                for Y in J:
                    w=S.one
                    for r,D in zip(R,E):w=S.mul(w,D[tuple(Y[v]for v in r)])
                    if not S.nonzero(w):continue
                    for Z in G.isolated(P,incident,Y):self._put(U,tuple(Z[v]for v in P.roots),w)
            finally:J.close()
        # Complete signed cancellation before any published positive row.
        D={}
        for k,w in U.items():
            z=S.positive(w)
            if z[1]:self.H.add(3+len(k));D[k]=z
        return D

def cumulant_rows(G,P,bindings,A,joint,*,mode="auto",receipt=None):
    """Ordinary direct positive semantics remains available; optional
    signed chart only when actual retained/work estimates admit it.
    Preparation and all cancellation complete before first publication.
    Resource refusal before publication follows same-law positive route,
    if remaining actual budget permits; never a model exclusion.
    """
    if mode not in("auto","direct","cumulant"):raise ValueError("actual moment chart route")
    if mode=="direct":yield from rows(G,P,bindings,A,joint,mode="direct");return
    if not G.valid or G.L is not A.L:raise ValueError("actual same live weighted graph")
    B=_bound(G,P,bindings);C=Chart(G,P,B,A,joint);D=None
    try:
        try:C.prepare();D=C.tensor()
        except (Refused,RecursionError):
            if mode=="cumulant":raise
        if D is not None:
            if receipt is not None:receipt.update(C.quote,route="cumulant")
            yield from D.items();return
    finally:C.close()
    if receipt is not None:receipt.update(route="positive-fallback")
    yield from rows(G,P,bindings,A,joint,mode="auto")

