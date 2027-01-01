"""Causal raw-symbol routed copyless positive memory instruments.

One public disjoint complete output sector per operation; each observed
symbol selects exactly one operation, which may consume any tuple of
distinct aliased independent blocks and output one joint block. Different
candidate operations may share input blocks; only observed sector runs.
Local expert K is proper on its ENTIRE sector. Each symbol's old branch
has an actual separately proper effect T_y on exactly the same ports.
Global kernel for y in sector j:
    (1-a) B_y T_{j,y} + a gamma_j K_{j,y}.
Hence sector total=(1-a) B(Y_j)+a gamma_j, independent of hidden inputs.
Target observer needs only exact B_y, not old sector mass. Local Bayes
stage creates one joined result block; untouched independent blocks
remain independent conditional on y. Public address update owner must
respect actual consumed physical handles and new result type.

This is one proper model construction, not arbitrary product approximation.
Actual full stopping law requires decoded old uniform hazard/Lyapunov
certificate. Exact moments/positive representative fallback use actual
typed_stochastic_blocks Plan (closure includes both expert and old
effect bank). Directed source uncertainty in B_y requires a separate
joint interval filter; never call midpoint exact.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from typed_stochastic_blocks import Memory,Block,Pending,_bc,_compress
from bayesian_marked_forest import guard
from latent_rule_provenance import Arena
from joint_latent_parse import Refused

def rational(x):
    if type(x)is int or isinstance(x,F):return F(x)
    raise ValueError("actual exact public probability")

@dataclass(frozen=True)
class Sector:
    symbols:tuple # actual disjoint public raw output IDs
    expert:int # actual proper local Operation emits exactly this sector
    effects:tuple # corresponding (old effect operation ID, singleton emission)
    ports:tuple # actual live physical input handles (aliases preserved)
    new:int # fresh result block, owner updates public handles after commit
    gamma:F # public total expert ticket mass (before target)
    def __post_init__(self):
        if type(self.symbols)is not tuple or not self.symbols or tuple(sorted(set(self.symbols)))!=self.symbols or any(type(y)is not int or y<0 for y in self.symbols):raise ValueError("actual nonempty ordered public sector")
        if type(self.expert)is not int or self.expert<0 or type(self.effects)is not tuple or len(self.effects)!=len(self.symbols)or any(type(e)is not tuple or len(e)!=2 or any(type(i)is not int or i<0 for i in e)for e in self.effects):raise ValueError("actual complete proper old effect dispatch")
        if type(self.ports)is not tuple or any(type(p)is not int or p<0 for p in self.ports)or type(self.new)is not int or self.new<0:raise ValueError("actual pre-observation physical block ports")
        x=rational(self.gamma)
        if not 0<=x<=1:raise ValueError("actual public expert ticket mass")
        object.__setattr__(self,"gamma",x)

@dataclass(frozen=True)
class RoutedTrial:
    owner:object
    inner:object
    @property
    def prob(self):return self.inner.prob
    @property
    def route(self):return self.inner.route
    @property
    def consumed(self):return self.inner.consumed
    @property
    def new(self):return self.inner.new
    @property
    def closed(self):return self.inner.closed
    def close(self):self.inner.close()

class Cut:
    """Actual public launch snapshot. Pure prediction/stage all symbols
    with same immutable route mapping. Commit exactly once selected
    sector on actual observed byte/STOP; old observer and public address
    effect are separately owner-bound and advance exactly once.
    """
    def __init__(self,M,alphabet,sectors,alpha,*,causal_certified=False,stopping_floor=None):
        if not isinstance(M,Memory)or M.closed or causal_certified is not True:raise ValueError("actual complete pretarget sector routing")
        a=rational(alpha);A=tuple(alphabet);S=tuple(sectors)
        if not 0<=a<1 or not A or tuple(sorted(set(A)))!=A or any(type(y)is not int or y<0 for y in A)or not S or any(not isinstance(s,Sector)for s in S)or sum(s.gamma for s in S)!=1:raise ValueError("actual finite raw port and strict public proper mixture")
        if stopping_floor is not None:
            q=rational(stopping_floor)
            if not 0<q<=1:raise ValueError("actual old uniform STOP lower certificate")
            self.stop_floor=(1-a)*q
        else:self.stop_floor=None # one-step law only
        self.M=M;self.P=M.P;self.epoch=M.epoch;self.alpha=a;self.S=S;self.A=A;self.lookup={};self.closed=False;self.held=0
        P=self.P;L=P.L;n=6+len(A)+sum(5+2*len(s.symbols)+len(s.ports)for s in S);L.take(n);self.held=n
        try:
            for j,s in enumerate(S):
                op=P._op(s.expert);sig=(op.ports,op.alias,op.output)
                if op.symbols!=s.symbols or len(s.ports)!=len(op.ports)or s.new in M.blocks:raise ValueError("actual local expert complete sector and fresh joint output")
                U=[]
                for p,k,t in zip(s.ports,op.alias,op.ports):
                    b=M.blocks.get(p)
                    if b is None or b.type!=t:raise ValueError("actual same live typed input")
                    if k==len(U):
                        if p in U:raise ValueError("actual independent physical input blocks")
                        U.append(p)
                    elif U[k]!=p:raise ValueError("actual repeated alias not independent copy")
                for k,(y,(i,z))in enumerate(zip(s.symbols,s.effects)):
                    old=P._op(i);L.charge()
                    if old.symbols!=(z,)or(old.ports,old.alias,old.output)!=sig:raise ValueError("actual proper singleton old effect same consume/output interface")
                    if y in self.lookup:raise ValueError("actual disjoint public sectors")
                    self.lookup[y]=(j,k)
            if tuple(sorted(self.lookup))!=A:raise ValueError("actual complete raw output sector partition")
        except BaseException:self.close();raise
    def check(self):
        if self.closed or self.M.closed or self.M.epoch!=self.epoch:raise ValueError("actual same causal cut and independent block state")
        self.P.L.charge(0)
    def close(self):
        if not self.closed:
            self.closed=True;self.P.L.release(self.held);self.held=0;self.lookup.clear()
    def stage(self,y,old,*,route="auto",solver=None):
        self.check();B=rational(old)
        if not 0<B<=1 or type(y)is not int or y not in self.lookup:raise ValueError("actual old-positive raw target")
        j,k=self.lookup[y];s=self.S[j];i,z=s.effects[k];M=self.M;P=self.P;L=P.L
        T=U=None;A=Arena(L)
        try:
            T=M.stage(i,z,s.ports,s.new,route,solver)
            if T.prob!=1 or T.block is None:raise ArithmeticError("proper singleton old effect required")
            a=(1-self.alpha)*B;b=F(0)
            if self.alpha and s.gamma:
                U=M.stage(s.expert,y,s.ports,s.new,route,solver)
                if U.consumed!=T.consumed or U.new!=T.new:raise ArithmeticError("actual same output joint block witness")
                b=self.alpha*s.gamma*U.prob
            p=a+b;guard(L,a,b,p)
            if not 0<p<=1:raise ArithmeticError("actual normalized positive sector symbol law")
            if not b:q=T.block;r="old-effect"
            elif U.block is None:raise ArithmeticError("positive expert effect")
            else:
                # The whole positive mixture is one output block, not
                # independent draws of its individual coordinates.
                X,Y=T.block,U.block
                if X.type!=Y.type:raise ArithmeticError("actual same joint type")
                x=a/p;v=b/p;guard(L,x,v)
                # Exact positive support alternative when both branches
                # return reps. Deduplicate; optional rank compression.
                R=None
                if X.rep is not None and Y.rep is not None and route!="moment":
                    W={};V0=Arena(L)
                    try:
                        from typed_stochastic_blocks import _vc
                        for Z,w in ((X.rep,x),(Y.rep,v)):
                            for h,q0 in Z:
                                a0=W.get(h);q1=w*q0+(a0 or F(0));guard(L,q1);L.charge()
                                d=2+_vc((q1,))-(0 if a0 is None else 2+_vc((a0,)))
                                if d>0:V0.add(d)
                                W[h]=q1
                                if d<0:V0.drop(-d)
                        _compress(P.B[X.type].B,W,L)
                        R=Block(X.type,(),tuple(sorted(W.items())))
                        A.add(_bc(R))
                    except (MemoryError,Refused):
                        if route=="positive":raise
                        R=None
                    finally:W.clear();V0.close()
                if R is not None and (route=="positive"or _bc(R)<=P.rank[X.type]):
                    q=R;r="positive-mixture"
                else:
                    X0=P.means(X);Y0=P.means(Y)
                    Z=tuple(x*u+v*w for u,w in zip(X0,Y0));guard(L,*Z)
                    H=Block(X.type,Z,None);A.add(_bc(H))
                    if R is not None and _bc(R)<_bc(H):q=R;r="positive-mixture"
                    else:q=H;r="moment-mixture"
            n=_bc(q);L.take(n)
            try:return RoutedTrial(self,Pending(M,M.epoch,T.consumed,s.new,p,q,r,n))
            except BaseException:L.release(n);raise
        finally:
            if T is not None:T.close()
            if U is not None:U.close()
            A.close()
    def probability(self,y,old,**kw):
        T=self.stage(y,old,**kw)
        try:return T.prob
        finally:T.close()
    def law(self,old,**kw):
        B=tuple(map(rational,old))
        if len(B)!=len(self.A)or min(B)<=0 or sum(B)!=1:raise ValueError("actual complete old raw simplex")
        Q=tuple(self.probability(y,p,**kw)for y,p in zip(self.A,B))
        if sum(Q)!=1:raise ArithmeticError("actual complete routed mixture normalization")
        return Q
    def commit(self,T):
        """Owner must commit the pending returned by THIS actual cut
        before updating public aliases/address state. Memory epoch binds
        its consumed blocks; cut close invalidates other staged targets.
        """
        self.check()
        if not isinstance(T,RoutedTrial)or T.owner is not self or T.inner.epoch!=self.epoch or T.closed:raise ValueError("actual selected current staged output")
        self.M.commit(T.inner);self.close()
