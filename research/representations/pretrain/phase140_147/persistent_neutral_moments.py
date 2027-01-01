"""Neutral source moment atlas for persistent broad latent programs.

Actual causal program arguments from decoded public schedule; arbitrary
proper internal operations (including persistent aliases) propagated
exactly or by positive directed boxes. Source-derived conditional
readout rows, no teacher labels. Exact all-use replay authority.
"""
from fractions import Fraction as F
from collections import defaultdict
from math import lcm
from dataclasses import replace
from predictive_state_operations import Refused
from broad_categorical_roles import Posterior,Component,Operation,extent,tuple_index
from persistent_broad_roles import Model,Bank
from latent_role_program import Op
import role_operator_library as RLL

def tighten(lo,hi,L):
    """Actual normalized categorical law enclosed by independent boxes.
    Necessary simplex constraints strengthen each endpoint. No midpoint."""
    a=b=F(0)
    for x,y in zip(lo,hi):
        if not 0<=x<=y:raise ValueError("actual directed normalized box")
        a=L.add(a,x);b=L.add(b,y)
    if not a<=1<=b:raise ValueError("actual source probability box not feasible")
    A=tuple(max(x,L.add(1,-L.add(b,-y)))for x,y in zip(lo,hi))
    B=tuple(min(y,L.add(1,-L.add(a,-x)),F(1))for x,y in zip(lo,hi))
    if any(x>y for x,y in zip(A,B)):raise AssertionError("actual normalized endpoint feasibility")
    return A,B

class Neutral:
    """Neutral emitted carrier draws independent conditioned on raw;
    internal gates generate arbitrary correlated persistent variables.
    Positive endpoint tables are not individually normalized (true
    state is). Separate normalization would give wrong moment bounds."""
    def __init__(self,L):self.L=L;self.A=Posterior(L);self.B=Posterior(L)
    def scope(self,V):
        K,X,D,I=self.A.scope(V)
        if self.B.scope(V)!=(K,X,D,I):raise AssertionError("actual same directed topology")
        return K,X,D,I
    def assignments(self,K,X,D,I):
        for (x,p),(y,q) in zip(self.A.assignments(K,X,D,I),self.B.assignments(K,X,D,I)):
            if x!=y or not 0<=p<=q:raise AssertionError("actual ordered directed assignments")
            yield x,p,q
    def install(self,C,D):
        L=self.L
        if C.ids!=D.ids or C.dims!=D.dims:raise AssertionError("actual directed component shape")
        a,b=tighten(C.weights,D.weights,L)
        self.A.install(Component(C.ids,C.dims,a));self.B.install(Component(D.ids,D.dims,b))
    def emitted(self,V,C,U):
        if V.dim!=C.K:raise ValueError("actual neutral emitted type")
        L=self.L
        if V.dim>L.cells or 4*V.dim+self.A.cells+self.B.cells>L.cells:raise Refused("actual directed neutral unary payload")
        a,b=zip(*U);a=tuple(L.mul(x,p)for x,p in zip(a,C.prior));b=tuple(L.mul(y,p)for y,p in zip(b,C.prior))
        self.install(Component((V.id,),(V.dim,),a),Component((V.id,),(V.dim,),b))
    def internal(self,V):
        L=self.L;K,X,D,I=self.scope(V);N=extent(D+(V.dim,),L.cells)
        if self.A.cells+self.B.cells+6*N>L.cells:raise Refused("actual directed neutral joint payload")
        A=[F(0)]*N;B=[F(0)]*N
        for k,(x,p,q)in enumerate(self.assignments(K,X,D,I)):
            if not q:continue
            for j,t in enumerate(V.law(lambda v:x[I[v]],L)):
                A[k*V.dim+j]=L.mul(p,t);B[k*V.dim+j]=L.mul(q,t)
        for k in K:self.A.remove(k);self.B.remove(k)
        self.install(Component(X+(V.id,),D+(V.dim,),tuple(A)),Component(X+(V.id,),D+(V.dim,),tuple(B)))
    def rows(self,V,records):
        """Actual neutral distribution of the emitted operation's
        formal argument tuple; aliases integrated consistently."""
        if V.op is None:return {0:(F(1),F(1))}
        L=self.L;K,X,D,I=self.scope(V);A={};E=V.op.inputs
        for x,p,q in self.assignments(K,X,D,I):
            if not q:continue
            a=tuple(v.value(lambda z:x[I[z]])for v in V.args);j=tuple_index(a,E)
            if j not in A and len(A)>=records:raise Refused("actual neutral argument rows cap")
            v,w=A.get(j,(F(0),F(0)));A[j]=(L.add(v,p),L.add(w,q))
        K=tuple(A)
        a,b=tighten(tuple(A[j][0]for j in K),tuple(A[j][1]for j in K),L)
        return dict(zip(K,zip(a,b)))
    def drop(self,D):
        D=tuple(D);Z=defaultdict(set);L=self.L
        for v in D:
            if v in self.A.owner:Z[self.A.owner[v]].add(v)
        n=max((extent(tuple(d for v,d in zip(self.A.C[k].ids,self.A.C[k].dims)if v not in t),L.cells)for k,t in Z.items()),default=0)
        if self.A.cells+self.B.cells+2*n>L.cells:raise Refused("actual directed neutral marginal scratch")
        self.A.drop(D);self.B.drop(D)
        # Positive marginal sums enclose true normalized component.
        # No endpoint renormalization; untouched boxes unchanged.

class Rows:
    def __init__(self,inputs,prior):
        self.inputs=tuple(inputs);self.prior=tuple(prior);self.K=len(self.prior)
        self.N=0;self.G={};self.static=[(F(0),F(0))for _ in prior]
    def add(self,A,U,L,cap):
        self.N+=1
        for z,(a,b)in enumerate(U):
            x,y=self.static[z];self.static[z]=(L.add(x,a),L.add(y,b))
        for j,(p,q)in A.items():
            if j not in self.G:
                if (len(self.G)+1)*self.K>cap:raise Refused("actual neutral conditional source count cells")
                self.G[j]=[(F(0),F(0))for _ in U]
            R=self.G[j]
            for z,(a,b)in enumerate(U):
                x,y=R[z];R[z]=(L.add(x,L.mul(p,a)),L.add(y,L.mul(q,b)))
    def strongest(self,L):
        # Robust point proposal maximizing each directed lower row
        # contribution; every actual unsupported input remains prior.
        choice={};a=b=c=F(0)
        for j,R in self.G.items():
            z=max(range(self.K),key=lambda i:(R[i][0],-i));choice[j]=z
            a=L.add(a,R[z][0]);b=L.add(b,R[z][1]);c=L.add(c,max(x[1]for x in R))
        s=max(x[1]for x in self.static)
        return choice,(L.add(a,-self.N),L.add(b,-self.N)),L.add(c,-self.N),L.add(s,-self.N)
    def jensen(self,choice,L):
        # Each latent emission ratio P(z|args)/π_z is [0,M].
        # Our P is deterministic on offered rows; unsupported rows
        # stay neutral (actual source upper mass zero).
        a=F(0)
        for j,R in self.G.items():a=L.add(a,R[choice[j]][0])
        m=F(1,min(self.prior));a=min(F(self.N)*m,max(F(0),a))
        w=L.div(a,m)
        return self.N,w,m # gain lower (N-w)log(1-a)+w log(1+(M-1)a)
    def rates(self,choice,L):
        n,w,m=self.jensen(choice,L)
        if m==1 or n==0:return F(0)
        return max(F(0),L.div(L.add(L.mul(w,m),-n),L.mul(n,m-1)))
    def source_receipt(self,L):
        choice,d,u,s=self.strongest(L);return dict(uses=self.N,rows=len(self.G),derivative=d,arbitrary_row_derivative_upper=u,same_scope_static_derivative_upper=s,jensen=self.jensen(choice,L),raw_optimal_continuous_jensen_rate=self.rates(choice,L))

class Atlas:
    def __init__(self,records):
        if type(records)is not int or records<1:raise ValueError("actual neutral moment atlas records")
        self.records=records;self.rows={};self.events=0;self.used=0;self.complete=False;self.started=False
    def collect(self,M,gates,unary,L):
        if M.mode or self.started:raise ValueError("actual fresh joint neutral source acquisition")
        self.started=True
        d=-1;Q=None
        for r in gates:
            if r.doc!=d:d=r.doc;Q=Neutral(L)
            if r.gate is None:Q.drop(r.drop);continue
            V=r.gate
            if r.role is None:Q.internal(V)
            else:
                self.events+=1;C=M.channels[M.roles[r.role].channel];U=tuple(tuple(map(L.checked,x))for x in unary(r,C))
                if len(U)!=C.K or any(not 0<=a<=b<=L.div(1,p)for (a,b),p in zip(U,C.prior)):raise ValueError("actual neutral broad unary box")
                if r.program is not None:
                    # Readout program actual source ID. The neutral
                    # source intervention changes EMIT only, never
                    # old internal operation definitions sharing IDs.
                    i=r.program;G=self.rows.get(i)
                    if G is None:
                        if self.used+C.K>self.records:raise Refused("actual readout program atlas cap")
                        G=Rows(V.op.inputs,C.prior);self.rows[i]=G;self.used+=G.K
                    if G.inputs!=V.op.inputs or G.prior!=C.prior:raise Refused("actually shared emitted program has incompatible prior; explicit program split required")
                    before=len(G.G)*G.K;cap=self.records-self.used+before
                    if cap<G.K:raise Refused("actual remaining source moment cells")
                    A=Q.rows(V,cap//G.K);G.add(A,U,L,cap);self.used+=len(G.G)*G.K-before
                Q.emitted(V,C,U)
            Q.drop(r.drop)
        self.complete=True
        return self
    def receipts(self,L):
        return {i:G.source_receipt(L)for i,G in self.rows.items()}

def _primitive(A,L):
    from math import gcd
    d=1
    for x in A:d=L.imul(d//gcd(d,x.denominator),x.denominator)
    return tuple(L.imul(d//x.denominator,x.numerator)for x in A)
def materialize(M,atlas,alphas,L,table_cells):
    """Source candidate actual emitted rows, all internal operation
    definitions unchanged. One learned rate per actual emitted
    program; every unoffered row neutral. Complete table fallback
    physically paid, no guarantee this candidate beats incumbent."""
    if not atlas.complete:raise Refused("actual incomplete neutral moment source")
    if type(table_cells)is not int or table_cells<1:raise ValueError("actual materialized operation table capacity")
    P=list(M.programs);internal=list(M.bank.binary.functions if M.bank.binary is not None else M.bank.ops);cells=0
    def add(op):
        w=op.wire()
        for i,z in enumerate(internal):
            if z.wire()==w:return i
        internal.append(op);return len(internal)-1
    priors={}
    for R,p in zip(M.roles,M.policies):
        for b in p.bindings():
            i=M.instances[b.program].program;v=M.channels[R.channel].prior
            if i in priors and priors[i]!=v:raise Refused("actual tied emitted program varying prior; explicit split")
            priors[i]=v
    for i,prior in sorted(priors.items()):
        G=atlas.rows.get(i);a=L.checked(F(alphas.get(i,0)));z=P[i];B=list(z.body)
        if not 0<=a<1 or G is None and a:raise ValueError("actual supported positive old readout reserve")
        K=len(prior);c={}if G is None else G.strongest(L)[0]
        if G is not None and G.prior!=prior:raise AssertionError("actual source matched emitted program")
        if not a or not c:
            # A nullary neutral emission leaves all internal state
            # gates and original public binding/availability unchanged.
            if M.bank.binary is None:op=Operation((),K,(_primitive(prior,L),))
            else:op=RLL.Function(0,0,Op.table(0,(L.add(L.mul(2,prior[0]),-1),)))
            B[z.emit]=RLL.New(add(op),());P[i]=replace(z,body=tuple(B));continue
        n=extent(G.inputs,table_cells)
        if n>table_cells//K or cells+n*K>table_cells:raise Refused("actual materialized categorical table payload")
        cells+=n*K;rows=[]
        for j in range(n):
            if j in c:rows.append(tuple(L.add(L.mul(1-a,p),a if k==c[j]else 0)for k,p in enumerate(prior)))
            else:rows.append(prior)
        if M.bank.binary is None:op=Operation(G.inputs,K,tuple(_primitive(r,L)for r in rows))
        else:
            if K!=2 or any(d!=2 for d in G.inputs):raise AssertionError("actual binary readout table")
            m=len(G.inputs);A=tuple(L.add(L.mul(2,rows[tuple_index(((j>>b)&1 for b in range(m)),G.inputs)][0]),-1)for j in range(n))
            op=RLL.Function(m,0,Op.table(m,A))
        B[z.emit]=replace(B[z.emit],op=add(op));P[i]=replace(z,body=tuple(B))
    bank=Bank(RLL.FunctionBank(M.bank.binary.nodes,tuple(internal))if M.bank.binary is not None else tuple(internal))
    return Model(M.old,M.channels,M.types,bank,P,M.instances,M.roles,M.policies,M.mode)

