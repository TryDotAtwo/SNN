"""Exact posterior separator cut for actual LSP1 correlated chain.

A current unnormalized chain is a(x) L_i(x,z) b(z) at one edge,
where a is the complete prefix marginal BEFORE edge and b is ALL
currently observed suffix evidence AFTER edge. Z=a L_i b.
Actual edge posterior J=a L_i b/Z. A replacement J' on live a,b
support with the same outside conditional laws corresponds exactly to
L'_i=Z J'/(ab); this preserves all already-observed source mass.

Preserve the lower-side posterior marginal: J'=J_A(x)c(z),
equivalently L'_i=(L_i b)(c/b)^T. Rank-one MATRIX, but not a scalar
rank-one local OPERATOR; retain vector L_i b. Exact optimal full-state
one-sided dominance in this restricted product form is
  beta=1/sum_z max_{live x} P(z|x), c proportional to these maxima.
Symmetric upper-preserving direction uses c(x)/a(x) and a L_i.
If beta=1 the actual current joint already factors across the cut.
Universal beta>=1/size(actual conditional support), sharp diagonal.

Optional observable conditional-row witness can improve the bound,
ONLY if exact positive closure includes every future return slice
for each outside state, integrated with the actual suffix/prefix
conditional. Isolated frame head rank is insufficient. This helper
is exact-point source/portable state geometry, no data IO. Materialized
direct fallback is NOT a storage saving; owner may encode rank1 factors
and rebuild complete prefix caches in a hybrid engine.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from bayesian_marked_forest import guard,pbytes
from predictive_state_operations import ticks
from latent_stack_language import State,Frame,vector_matrix
from observable_cone_eviction import verify_dominance

def f(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact scalar")
def point(p,L):
    if len(p)!=2:raise ValueError("actual directed scalar pair")
    a,b=map(f,p)
    if not 0<=a==b:raise Refused("actual exact point chain required")
    guard(L,a);return a
def total(x,L):
    z=F(0)
    for v in x:z+=v;guard(L,z);L.charge()
    return z
def _cells(v):return 2+sum(2+pbytes((q,q))for i,q in v)
def _put(D,i,q,A):
    if not q:return
    if i in D:
        w=D[i];d=pbytes((q,q))-pbytes((w,w));A.add(max(0,d));D[i]=q
        if d<0:A.drop(-d)
    else:A.add(2+pbytes((q,q)));D[i]=q

class Context:
    def __init__(self,S,i,*,owner_certified=False):
        if owner_certified is not True or not isinstance(S,State)or not S.valid or S.M.mode or S.A.precision is not None or type(i)is not int or not 1<=i<len(S.frames)or any(not isinstance(x,Frame)for x in S.frames):raise ValueError("actual valid full point LSP factor-chain edge and owner-bound chain")
        self.S=S;self.i=i;self.L=S.L;self.A=Arena(S.L);self.closed=False;self.snapshot=()
        L=self.L
        try:
            self.A.add(len(S.frames));self.snapshot=tuple(S.frames)
            self.X=S.frames[i].link;self.shape=(S.M.types[S.frames[i-1].type].dim,S.M.types[S.frames[i].type].dim)
            if len(self.X)!=self.shape[0]:raise ValueError("actual exact edge shape")
            self.a={}
            for j,p in S.frames[i-1].marginal:_put(self.a,j,point(p,L),self.A)
            # None means unit vector (no dense top carrier allocation).
            b=None;H=Arena(L)
            try:
                for j in range(len(S.frames)-1,i,-1):
                    X=S.frames[j].link;D={};T=Arena(L)
                    try:
                        for k,row in enumerate(X):
                            q=total((point(p,L)*(1 if b is None else b.get(v,F(0)))for v,p in row),L)
                            _put(D,k,q,T)
                        H.close();H=T;T=None;b=D
                    finally:
                        if T is not None:T.close()
                self.b=b
                self.A.add(H.n)
            finally:H.close()
            self.s={};self.u={}
            for x,row in enumerate(self.X):
                q=F(0);a=self.a.get(x,F(0))
                for z,p in row:
                    w=point(p,L);q+=w*self.bget(z);guard(L,q);L.charge()
                    if a:
                        v=self.u.get(z,F(0))+a*w;guard(L,v);_put(self.u,z,v,self.A)
                _put(self.s,x,q,self.A)
            self.Z=total((p*self.s.get(x,F(0))for x,p in self.a.items()),L)
            if self.Z<=0 or self.Z!=point(S.mass(),L)or self.Z!=total((p*self.bget(z)for z,p in self.u.items()),L):raise ArithmeticError("actual complete correlated chain mass witness")
        except BaseException:self.close();raise
    def check(self):
        if self.closed or not self.S.valid or len(self.snapshot)!=len(self.S.frames)or any(a is not b for a,b in zip(self.snapshot,self.S.frames)):raise ValueError("actual unchanged same LSP edge cut")
    def bget(self,z):return F(1)if self.b is None else self.b.get(z,F(0))
    def close(self):
        if not self.closed:
            self.closed=True;self.A.close();self.snapshot=();self.X=None;self.a={};self.b={};self.s={};self.u={}
    def support(self,direction,j):
        if direction=="child":return 0<=j<self.shape[1]and self.bget(j)>0
        if direction=="parent":return 0<=j<self.shape[0]and self.a.get(j,F(0))>0
        raise ValueError("actual separator direction")
    def entries(self,direction):
        """Stream same actual conditional probability entries. No
        transpose, no Cartesian lower/upper stack enumeration.
        (conditioning state ID, replaced state ID, probability)."""
        self.check();L=self.L
        if direction not in("child","parent"):raise ValueError("actual separator direction")
        for x,row in enumerate(self.X):
            a=self.a.get(x,F(0));s=self.s.get(x,F(0))
            if not a or not s:continue
            for z,p in row:
                b=self.bget(z);w=point(p,L)
                if not w or not b:continue
                q=w*b/s if direction=="child"else a*w/self.u[z]
                guard(L,q);L.charge()
                yield (x,z,q)if direction=="child"else(z,x,q)
    def choose(self,direction,bits,*,center=None,features=None,witness=None,future_certified=False):
        """Actual optimal full-coordinate parent/child preserving cut,
        or supplied center with independently checked observable cone
        residual for EVERY live conditioning row. Features/witness
        belong to certified CURRENT outside-conditionals+future bank.
        """
        self.check();L=self.L;A=Arena(L)
        if type(bits)is not int or bits<1 or direction not in("child","parent"):raise ValueError("actual loss tick scale and cut direction")
        try:
            if center is None:
                D={}
                for j,k,p in self.entries(direction):
                    if p>D.get(k,F(0)):_put(D,k,p,A)
                T=total(D.values(),L)
                if T<1:raise ArithmeticError("actual normalized conditional row envelope")
                C=tuple(sorted((k,p/T)for k,p in D.items()));beta=1/T
                A.add(_cells(C));optimal=True
            else:
                C=tuple((k,f(p))for k,p in center);A.add(_cells(C));optimal=False
                if not C or tuple(k for k,p in C)!=tuple(sorted({k for k,p in C}))or any(type(k)is not int or p<=0 or not self.support(direction,k)for k,p in C)or sum(p for k,p in C)!=1:raise ValueError("actual proper replacement center on live outside support")
                D=dict(C);beta=F(1)
                for j,k,p in self.entries(direction):beta=min(beta,D.get(k,F(0))/p);guard(L,beta)
            if features is not None or witness is not None:
                if future_certified is not True or not callable(features)or not callable(witness):raise ValueError("actual complete positive conditional future slice closure")
                # Verification route for arbitrary positive-cone witness;
                # each actual row's compressed moment is computed exactly.
                V=tuple(map(f,features(C[0][0])));r=len(V)
                if not r or V[0]!=1:raise ValueError("actual finite feature span incl constant")
                def phi(k):
                    q=tuple(map(f,features(k)))
                    if len(q)!=r or q[0]!=1:raise ValueError("actual same observable conditional feature domain")
                    guard(L,*q);return q
                N=[F(0)]*r;A.add(r)
                for k,p in C:
                    for h,v in enumerate(phi(k)):N[h]+=p*v;guard(L,N[h]);L.charge()
                n=tuple(N);W={}
                for j,k,p in self.entries(direction):
                    if j not in W:A.add(r+1+r*pbytes((F(0),F(0))));W[j]=[F(0)]*r
                    for h,v in enumerate(phi(k)):
                        old=W[j][h];z=old+p*v;guard(L,z);L.charge()
                        d=pbytes((abs(z),abs(z)))-pbytes((abs(old),abs(old)));A.add(max(0,d));W[j][h]=z
                        if d<0:A.drop(-d)
                q=F(1);size=self.shape[1 if direction=="child"else 0]
                for j,m in W.items():
                    b,R=witness(j,tuple(m),n);b=f(b);R=tuple(R)
                    if any(not self.support(direction,k)for k,p in R)or not verify_dominance(phi,size,tuple(m),n,b,R,L,owner_certified=True):raise ArithmeticError("actual positive conditional cone residual witness")
                    q=min(q,b)
                beta=max(beta,q);optimal=False # not global observable-cone optimum
            if not 0<beta<=1:raise Refused("actual no certified positive full-future domination")
            if direction=="child":
                left=tuple(sorted(self.s.items()));right=tuple((k,p/self.bget(k))for k,p in C)
            else:
                left=tuple((k,p/self.a[k])for k,p in C);right=tuple(sorted(self.u.items()))
            guard(L,beta,*(p for k,p in left),*(p for k,p in right))
            # Preserve actual prefix evidence exactly and one side's
            # marginal including all current suffix observations.
            z=total((self.a.get(k,F(0))*p for k,p in left),L)*total((p*self.bget(k)for k,p in right),L)
            if z!=self.Z:raise ArithmeticError("actual separator past-mass identity")
            n=_cells(left)+_cells(right)+_cells(C)+pbytes((beta,beta))+8;L.take(n)
            try:return Cut(self,direction,left,right,C,beta,-ticks(beta,bits)[0],bits,optimal,n)
            except BaseException:L.release(n);raise
        finally:A.close()

@dataclass(frozen=True)
class Cut:
    context:object
    direction:str
    left:tuple
    right:tuple
    center:tuple
    beta:F
    debit_upper_ticks:int
    scale_bits:int
    optimal_full_coordinate:bool
    held:int
    closed:bool=False
    def close(self):
        if not self.closed:self.context.L.release(self.held);object.__setattr__(self,"closed",True)
    @property
    def factor_records(self):return len(self.left)+len(self.right)
    @property
    def expanded_nonzeros(self):return len(self.left)*len(self.right)
    def matrix(self,A,H):
        """General exact materialized fallback for actual LSP State.
        Coexistence/resources explicitly charged. Hybrid owner may
        instead consume immutable rank-one factors directly."""
        C=self.context;C.check();L=C.L
        if self.closed:raise ValueError("actual live separator cut")
        H.add(len(self.left)+C.shape[0]);D=dict(self.left);R=[]
        for x in range(C.shape[0]):
            p=D.get(x,F(0));L.charge()
            if not p:R.append(());continue
            H.add(3*len(self.right));q=[]
            for j,v in self.right:
                w=p*v;guard(L,w);q.append((j,A.number(w)));L.charge()
            R.append(tuple(q))
        return tuple(R)
    def apply_direct(self):
        """Optional exact execution of the CHOSEN cut law (not the
        uncut original unless certified equal): rebuild EVERY affected
        cached forward marginal before commit. No storage gain claim."""
        C=self.context;C.check();S=C.S;L=S.L;A=S.A;H=Arena(L);i=C.i
        if self.closed:raise ValueError("actual live separator cut")
        try:
            X=self.matrix(A,H);m=S.frames[i-1].marginal;H.add(len(S.frames));Q=list(S.frames[:i]);new_cells=0
            for j in range(i,len(S.frames)):
                f=S.frames[j];W=X if j==i else f.link
                m=vector_matrix(m,W,A,H);v=Frame(f.type,W,m);Q.append(v);new_cells+=v.cells
            if point(A.sum(p for j,p in m),L)!=C.Z:raise ArithmeticError("actual preserved complete prior evidence")
            old_cells=sum(f.cells for f in S.frames[i:]);C.check();S.H.add(new_cells)
            try:
                S.frames=Q;S.H.drop(old_cells);S.stats["separator_cuts"]+=1
                S.stats["peak_state_cells"]=max(S.stats["peak_state_cells"],S.H.n)
                C.close() # old frames no longer retained through context
            except BaseException:S.valid=False;raise
        finally:H.close()
