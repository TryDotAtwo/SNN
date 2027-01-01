"""Typed latent compositional stack effects, proper raw-byte law.

Public operation dispatch is learned, not a supplied call/return
ontology. After one actual observed byte/STOP, a finite operation
program may push a child conditioned on the current retained parent,
or replace an arbitrary number of top typed blocks by one block using
an arbitrary proper conditional kernel. Compound blocks, deterministic
coordinate maps and arbitrary sparse proper tables are portable.

The exact posterior is represented by a positive chain of parent-child
factors and cached prefix marginals, not independent stack marginals.
A complete call/body/return is an exact matrix-valued effect. Open
frames at arbitrary raw prefix are retained. No future symbol, oracle
labels or stack shape hidden in the source. No all-model efficiency or
quality claim, known automata/stack DP prior art.
"""
from dataclasses import dataclass
from collections import Counter
from itertools import product
from fractions import Fraction as F
from math import gcd,prod
from functools import reduce
from causal_native_package import u,blob,Reader as Code,finish,index
from raw_graph_language import Feature,Clock,STOP,base_jml
from learned_span_operations import SpanBank
from phase194_joint_local import read_jml
from joint_latent_parse import Refused,Arithmetic
from latent_rule_provenance import Arena

def integer(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative integer")
    return x
def parameter(A,key,p):
    # Explicit tied physical probability cell, never tie distinct
    # currently equal values. Numeric ordinary route unchanged.
    return A.parameter(key,p)if key is not None and hasattr(A,"parameter")else A.number(p)

def _primitive(A):
    A=tuple(A)
    if not A or tuple(sorted(A))!=A or len({i for i,n in A})!=len(A)or any(type(i)is not int or i<0 or type(n)is not int or n<=0 for i,n in A):raise ValueError("actual positive sparse ticket row")
    g=reduce(gcd,(n for i,n in A));return tuple((i,n//g)for i,n in A)
@dataclass(frozen=True)
class Tickets:
    terms:tuple
    def __post_init__(self):object.__setattr__(self,"terms",_primitive(self.terms))
    def check(self,K):
        if self.terms[-1][0]>=K:raise ValueError("actual typed row output extent")
    def probs(self,A,key=None):
        n=sum(v for _,v in self.terms)
        return tuple((j,parameter(A,None if key is None else key+(j,),F(v,n)))for j,v in self.terms)
    def wire(self):return u(len(self.terms))+b"".join(u(i)+u(n)for i,n in self.terms)
    @classmethod
    def read(cls,R):return cls(tuple((R.uint(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class Type:
    axes:tuple
    def __post_init__(self):
        if type(self.axes)is not tuple or any(type(k)is not int or k<1 for k in self.axes):raise ValueError("actual positive finite compound carrier")
    @property
    def dim(self):return prod(self.axes)
    def decode(self,v):
        index(v,self.dim);Q=[]
        for k in reversed(self.axes):v,z=divmod(v,k);Q.append(z)
        return tuple(reversed(Q))
    def encode(self,values):
        if len(values)!=len(self.axes):raise ValueError("actual compound carrier extent")
        z=0
        for x,k in zip(values,self.axes):z=z*k+index(x,k)
        return z
    def wire(self):return u(len(self.axes))+b"".join(map(u,self.axes))
    @classmethod
    def read(cls,R):return cls(tuple(R.uint()for _ in range(R.uint())))

@dataclass(frozen=True)
class Emission:
    reserve:int
    extra:tuple=()
    def __post_init__(self):
        if type(self.reserve)is not int or self.reserve<1:raise ValueError("actual strict old byte reserve")
        Q=tuple(self.extra)
        if tuple(sorted(Q))!=Q or len({i for i,n in Q})!=len(Q)or any(type(i)is not int or not 0<=i<=STOP or type(n)is not int or n<1 for i,n in Q):raise ValueError("actual sparse raw byte+STOP tickets")
        g=reduce(gcd,(n for i,n in Q),self.reserve);object.__setattr__(self,"reserve",self.reserve//g);object.__setattr__(self,"extra",tuple((i,n//g)for i,n in Q))
    @property
    def total(self):return self.reserve+sum(n for _,n in self.extra)
    def ratio(self,y,b,A,key=None):
        if not 0<=y<=STOP or b[0]<=0:raise Refused("actual positive old target probability")
        a=parameter(A,None if key is None else key+(-1,),F(self.reserve,self.total));n=dict(self.extra).get(y,0)
        return a if not n else A.add(a,A.div(parameter(A,None if key is None else key+(y,),F(n,self.total)),b))
    def wire(self):return u(self.reserve)+u(len(self.extra))+b"".join(u(i)+u(n)for i,n in self.extra)
    @classmethod
    def read(cls,R):return cls(R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))

@dataclass(frozen=True)
class Head:
    default:Emission
    rows:tuple=()
    def __post_init__(self):
        if not isinstance(self.default,Emission)or type(self.rows)is not tuple or tuple(sorted(i for i,r in self.rows))!=tuple(i for i,r in self.rows)or len({i for i,r in self.rows})!=len(self.rows)or any(type(i)is not int or i<0 or not isinstance(r,Emission)for i,r in self.rows):raise ValueError("actual finite emission row bank")
        object.__setattr__(self,"rows",tuple((i,r)for i,r in self.rows if r!=self.default))
    def check(self,T):
        if self.rows and self.rows[-1][0]>=T.dim:raise ValueError("actual finite emission state")
    def evaluator(self,T,y,b,A,physical=None):
        D=dict(self.rows);cache={}
        def ratio(i):
            A.L.charge();index(i,T.dim);j=i if i in D else -1;r=D.get(i,self.default)
            if j not in cache:cache[j]=r.ratio(y,b,A,None if physical is None else ("head",physical,j))
            return cache[j]
        return ratio
    def wire(self):return self.default.wire()+u(len(self.rows))+b"".join(u(i)+r.wire()for i,r in self.rows)
    @classmethod
    def read(cls,R):return cls(Emission.read(R),tuple((R.uint(),Emission.read(R))for _ in range(R.uint())))

@dataclass(frozen=True)
class Op:
    mode:int # 0 replace any nonempty top block suffix; 1 push child, retain parent
    inputs:tuple
    output:int
    default:object # Tickets for general row bank, None for coordinate map
    rows:tuple=()
    coords:tuple=() # each output axial value = input coord (even) or literal (odd)
    def __post_init__(self):
        if type(self.inputs)is not tuple or not self.inputs or type(self.mode)is not int or self.mode not in(0,1)or self.mode==1 and len(self.inputs)!=1:raise ValueError("actual typed stack operation arity")
        [integer(i)for i in (*self.inputs,self.output)]
        if self.default is None:
            if self.rows or type(self.coords)is not tuple:raise ValueError("actual pure coordinate operation")
            [integer(i)for i in self.coords]
        else:
            if not isinstance(self.default,Tickets)or self.coords or type(self.rows)is not tuple or tuple(sorted(i for i,r in self.rows))!=tuple(i for i,r in self.rows)or len({i for i,r in self.rows})!=len(self.rows)or any(type(i)is not int or i<0 or not isinstance(r,Tickets)for i,r in self.rows):raise ValueError("actual sparse proper operation rows")
            object.__setattr__(self,"rows",tuple((i,r)for i,r in self.rows if r!=self.default))
    def check(self,types):
        D=tuple(types[index(i,len(types))]for i in self.inputs);O=types[index(self.output,len(types))]
        if self.default is None:
            U=tuple(k for t in D for k in t.axes)
            if len(self.coords)!=len(O.axes):raise ValueError("actual operation output coordinate extent")
            for z,k in zip(self.coords,O.axes):
                if z&1:
                    if z//2>=k:raise ValueError("actual literal output coordinate")
                elif U[index(z//2,len(U))]!=k:raise ValueError("actual same typed input coordinate")
        else:
            self.default.check(O.dim)
            if self.rows and self.rows[-1][0]>=prod(t.dim for t in D):raise ValueError("actual joint input row extent")
            for i,r in self.rows:r.check(O.dim)
    def evaluator(self,types,A,physical=None):
        D=tuple(types[i]for i in self.inputs);O=types[self.output]
        if self.default is None:
            def row(X):
                V=tuple(x for t,z in zip(D,X)for x in t.decode(z))
                return ((O.encode(tuple(z//2 if z&1 else V[z//2]for z in self.coords)),A.one),)
            return row
        Q=dict(self.rows);C={}
        def row(X):
            j=0
            for t,z in zip(D,X):j=j*t.dim+index(z,t.dim)
            k=j if j in Q else -1;r=Q.get(j,self.default)
            if k not in C:C[k]=r.probs(A,None if physical is None else ("op",physical,k))
            return C[k]
        return row
    def wire(self):
        a=bytes((self.mode,))+u(len(self.inputs))+b"".join(map(u,self.inputs))+u(self.output)
        if self.default is None:return a+b"\0"+u(len(self.coords))+b"".join(map(u,self.coords))
        return a+b"\1"+self.default.wire()+u(len(self.rows))+b"".join(u(i)+r.wire()for i,r in self.rows)
    @classmethod
    def read(cls,R):
        k=R.raw(1)[0];I=tuple(R.uint()for _ in range(R.uint()));o=R.uint();a=R.raw(1)[0]
        if a==0:return cls(k,I,o,None,(),tuple(R.uint()for _ in range(R.uint())))
        if a==1:return cls(k,I,o,Tickets.read(R),tuple((R.uint(),Tickets.read(R))for _ in range(R.uint())))
        raise ValueError("actual proper operation layout")

@dataclass(frozen=True)
class Rule:
    symbol:object # None wildcard, actual observed byte or STOP
    suffix:tuple # actual public stack type suffix, can be empty
    tests:tuple # actual prebyte Feature index -> raw value (None=missing)
    program:int
    def __post_init__(self):
        if self.symbol is not None and(type(self.symbol)is not int or not 0<=self.symbol<=STOP):raise ValueError("actual observed trigger symbol")
        if type(self.suffix)is not tuple or type(self.tests)is not tuple or tuple(sorted(i for i,w in self.tests))!=tuple(i for i,w in self.tests)or len({i for i,w in self.tests})!=len(self.tests)or any(type(i)is not int or i<0 or w is not None and type(w)is not bytes for i,w in self.tests):raise ValueError("actual causal operation dispatch")
        [integer(i)for i in(*self.suffix,self.program)]
    def wire(self):
        return u(0 if self.symbol is None else self.symbol+1)+u(len(self.suffix))+b"".join(map(u,self.suffix))+u(len(self.tests))+b"".join(u(i)+bytes((int(w is not None),))+(blob(w)if w is not None else b"")for i,w in self.tests)+u(self.program)
    @classmethod
    def read(cls,R):
        y=R.uint();s=tuple(R.uint()for _ in range(R.uint()));T=[]
        for _ in range(R.uint()):
            i,b=R.uint(),R.raw(1)[0]
            if b>1:raise ValueError("actual missing feature tag")
            T.append((i,R.blob()if b else None))
        return cls(y-1 if y else None,s,tuple(T),R.uint())

class Model:
    def __init__(self,old,bank,features,reset,segment_limit,types,initial,prior,heads,ops,programs,rules,mode=0):
        if type(mode)is not int or mode not in(0,1,2):raise ValueError("actual full/detached-neutral/hard-neutral observer")
        self.mode=mode;self.old=bytes(old);p,_,g=read_jml(base_jml(self.old));self.G=g.G;self.bank=bank;self.features=tuple(features);self.reset=integer(reset);self.segment_limit=integer(segment_limit)
        from jmr_online import PPMConfig
        if any(not a or not b for a,b in PPMConfig.read(p).length):raise ValueError("actual positive base byte and STOP hazard")
        self.types=tuple(types);self.initial=index(initial,len(self.types));self.prior=prior;self.heads=tuple(heads);self.ops=tuple(ops);self.programs=tuple(tuple(p)for p in programs);self.rules=tuple(rules)
        if bank.G.wire()!=self.G.wire()or any(not isinstance(x,Type)for x in self.types)or len(self.heads)!=len(self.types)or not isinstance(prior,Tickets):raise ValueError("actual typed latent stream")
        prior.check(self.types[self.initial].dim)
        for j,f in enumerate(self.features):
            if not isinstance(f,Feature):raise ValueError("actual causal public feature")
            if f.tag==7:
                op,I=f.args
                if any(i>=j for i in I)or bank.ops[index(op,len(bank.ops))].arity!=len(I):raise ValueError("actual earlier feature call")
        for h,t in zip(self.heads,self.types):
            if not isinstance(h,Head):raise ValueError("actual proper state head")
            h.check(t)
        for o in self.ops:
            if not isinstance(o,Op):raise ValueError("actual typed operation")
            o.check(self.types)
        for P in self.programs:
            for i in P:index(i,len(self.ops))
        for R in self.rules:
            if not isinstance(R,Rule):raise ValueError("actual causal rule")
            index(R.program,len(self.programs))
            for i in R.suffix:index(i,len(self.types))
            for i,w in R.tests:index(i,len(self.features))
    def shape(self,types,program):
        S=tuple(types)
        for i in program:
            o=self.ops[i];n=len(o.inputs)
            if len(S)<n or S[-n:]!=o.inputs:return None
            S=S+(o.output,)if o.mode else S[:-n]+(o.output,)
        return S
    def dispatch(self,types,features,y,L):
        S=tuple(types)
        for r in self.rules:
            L.charge(1+len(r.suffix)+len(r.tests))
            if r.symbol is not None and r.symbol!=y or r.suffix and S[-len(r.suffix):]!=r.suffix or any(features[i]!=w for i,w in r.tests):continue
            P=self.programs[r.program]
            if self.shape(S,P)is not None:return P
        return () # explicit identity semantic default, not resource refusal
    def structural(self):
        return (self.old,self.bank.wire(),self.features,self.reset,self.segment_limit,self.types,self.initial,tuple((o.mode,o.inputs,o.output)for o in self.ops),self.programs,self.rules,self.mode)
    def wire(self):
        return b"LSP1"+bytes((self.mode,))+blob(self.old)+blob(self.bank.wire())+u(self.reset)+u(self.segment_limit)+u(len(self.features))+b"".join(f.wire()for f in self.features)+u(len(self.types))+b"".join(t.wire()for t in self.types)+u(self.initial)+self.prior.wire()+b"".join(h.wire()for h in self.heads)+u(len(self.ops))+b"".join(o.wire()for o in self.ops)+u(len(self.programs))+b"".join(u(len(p))+b"".join(map(u,p))for p in self.programs)+u(len(self.rules))+b"".join(r.wire()for r in self.rules)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"LSP1":raise ValueError("actual typed latent stack checkpoint")
        mode=R.raw(1)[0];old=R.blob();_,_,g=read_jml(base_jml(old));bank=SpanBank.read(R.blob(),g.G);a,b=R.uint(),R.uint();X=tuple(Feature.read(R)for _ in range(R.uint()));T=tuple(Type.read(R)for _ in range(R.uint()));i=R.uint();p=Tickets.read(R);H=tuple(Head.read(R)for _ in T);O=tuple(Op.read(R)for _ in range(R.uint()));P=tuple(tuple(R.uint()for _ in range(R.uint()))for _ in range(R.uint()));Q=tuple(Rule.read(R)for _ in range(R.uint()))
        M=cls(old,bank,X,a,b,T,i,p,H,O,P,Q,mode);finish(R,M.wire());return M

# Sparse positive matrix rows. Each output support key has one exact
# directed scalar; absent entries exact zero. All inputs immutable.
def _plus(D,j,x,A,H):
    if not x[1]:return
    if j in D:D[j]=A.add(D[j],x)
    else:H.add(3);D[j]=x

def matrix_compose(X,Y,A,H):
    H.add(len(X));R=[]
    for row in X:
        D={}
        for i,x in row:
            for j,y in Y[i]:_plus(D,j,A.mul(x,y),A,H)
        R.append(tuple(sorted(D.items())))
    return tuple(R)

def vector_matrix(v,X,A,H):
    H.add(len(v));D={}
    for i,x in v:
        for j,y in X[i]:_plus(D,j,A.mul(x,y),A,H)
    return tuple(sorted(D.items()))

def weight_matrix(X,E,A,H):
    H.add(len(X));R=[]
    for row in X:
        D={}
        for j,x in row:_plus(D,j,A.mul(x,E(j)),A,H)
        R.append(tuple(sorted(D.items())))
    return tuple(R)

def effect(M,o,links,A,H,physical=None):
    """Exact matrix from oldest consumed block to output block.
    links are actual correlated parent→child path matrices between
    the k consumed blocks, no independence assumption. Arbitrary
    arity/table support direct fallback; does not enumerate ANY lower
    stack variable. Push uses unary empty-links same construction."""
    if len(links)!=len(o.inputs)-1:raise ValueError("actual typed effect links")
    row=o.evaluator(M.types,A,physical);K=M.types[o.inputs[0]].dim;H.add(K);R=[]
    H.add(1+len(links))
    for i in range(K):
        D={};X=[i];stack=[];mass=[A.one]
        if links:stack.append(iter(links[0][i]))
        else:
            for v,q in row((i,)):_plus(D,v,q,A,H)
        while stack:
            j=len(stack)-1;A.L.charge()
            try:v,q=next(stack[-1])
            except StopIteration:
                stack.pop()
                if len(X)>1:X.pop();mass.pop()
                continue
            p=A.mul(mass[-1],q)
            if j+1==len(links):
                for v0,q0 in row(tuple(X)+(v,)):_plus(D,v0,A.mul(p,q0),A,H)
            else:
                X.append(v);mass.append(p);stack.append(iter(links[j+1][v]))
        R.append(tuple(sorted(D.items())))
    return tuple(R)

@dataclass(frozen=True)
class Frame:
    type:int
    link:object # None root; sparse matrix from previous block
    marginal:tuple # sparse row vector, complete unnormalized prefix mass
    @property
    def cells(self):return 3+3*len(self.marginal)+(0 if self.link is None else len(self.link)+3*sum(map(len,self.link)))

class State:
    """Exact online factor-chain state. O(sum actual adjacent carrier
    products) retained coefficients; type tags and rational limbs extra.
    Optional elementary operations have arbitrary finite positive rows.
    Failure poisons the state, never substitutes an invented old law.
    """
    def __init__(self,M,A):
        self.M=M;self.A=A;self.L=A.L;self.H=Arena(self.L);self.frames=[];self.valid=True;self.stats=Counter()
        try:self._replace(0,Frame(M.initial,None,M.prior.probs(A,("prior",))))
        except BaseException:self.close();raise
    def _replace(self,k,f):
        self.H.add(f.cells)
        if k:
            for x in self.frames[-k:]:self.H.drop(x.cells)
            del self.frames[-k:]
        self.frames.append(f);self.stats["peak_depth"]=max(self.stats["peak_depth"],len(self.frames));self.stats["peak_state_cells"]=max(self.stats["peak_state_cells"],self.H.n)
    @property
    def types(self):return tuple(f.type for f in self.frames)
    def mass(self):
        if not self.valid:raise Refused("actual latent memory invalidated")
        return self.A.sum(x for _,x in self.frames[-1].marginal)
    def ratios(self,y,b):
        f=self.frames[-1]
        return self.M.heads[f.type].evaluator(self.M.types[f.type],y,b,self.A,f.type)
    def observer(self,mode=0):
        """Full or neutral marginal, or exact certified canonical MAP.
        Hard mode refuses if directed masses do not decide same MAP;
        no guessed midpoint hidden state."""
        f=self.frames[-1]
        if mode!=2:return f.marginal,self.mass()
        A=self.A
        i,z=max(f.marginal,key=lambda a:(a[1][0],-a[0]))
        if any(j!=i and (x[1]>z[0]or x[1]==z[0]and j<i)for j,x in f.marginal):raise Refused("actual neutral MAP not certified")
        return ((i,A.one),),A.one
    def ratio(self,y,b,mode=0):
        if not self.valid:raise Refused("actual latent memory invalidated")
        A=self.A;b=A.bound(*b);E=self.ratios(y,b);m,z=self.observer(mode)
        return A.div(A.sum(A.mul(x,E(i))for i,x in m),z)
    def probability(self,y,b,mode=0):
        """Exact/directed current target probability, no state mutation."""
        return self.A.mul(self.A.bound(*b),self.ratio(y,b,mode))
    def advance(self,y,b,program,neutral=False):
        if not self.valid or self.M.shape(self.types,program)is None:raise ValueError("actual admitted causal typed operation program")
        A=self.A;H=Arena(self.L)
        try:
            b=A.bound(*b);f=self.frames[-1];H.add(len(f.marginal));E=(lambda i:A.one)if neutral else self.ratios(y,b)
            m=tuple((i,A.mul(p,E(i)))for i,p in f.marginal)
            X=None if f.link is None else weight_matrix(f.link,E,A,H)
            self._replace(1,Frame(f.type,X,m))
            H.close()
            for j in program:
                o=self.M.ops[j];k=len(o.inputs);f=self.frames[-k];links=tuple(x.link for x in self.frames[1-k:]if k>1)
                W=effect(self.M,o,links,A,H,j)
                m=vector_matrix(f.marginal,W,A,H)
                X=W if o.mode else (None if f.link is None else matrix_compose(f.link,W,A,H))
                self._replace(0 if o.mode else k,Frame(o.output,X,m));H.close();self.stats["operations"]+=1
        except BaseException:self.valid=False;raise
        finally:H.close()
    def normalize(self):
        """Exact point online posterior rescaling. Positive global gauge
        applied ONLY to the newest link/root, leaving older cached
        prefix messages unchanged. Never substitute an interval midpoint."""
        if self.A.precision is not None:raise ValueError("actual point posterior normalization route")
        A=self.A;z=self.mass();f=self.frames[-1];H=Arena(self.L)
        try:
            H.add(f.cells);m=tuple((i,A.div(x,z))for i,x in f.marginal)
            X=None if f.link is None else tuple(tuple((j,A.div(x,z))for j,x in row)for row in f.link)
            self._replace(1,Frame(f.type,X,m))
        except BaseException:self.valid=False;raise
        finally:H.close()
    def mixture(self,mode=0):
        """Current normalized exact/directed old reserve coefficient and
        sparse byte/STOP atom shares. One old-law read suffices per row."""
        A=self.A;f=self.frames[-1];h=self.M.heads[f.type];D=dict(h.rows);m,z=self.observer(mode);a=A.zero;H=Arena(self.L);Q={}
        try:
            for i,x in m:
                r=D.get(i,h.default);a=A.add(a,A.mul(x,A.number(F(r.reserve,r.total))))
                for y,n in r.extra:_plus(Q,y,A.mul(x,A.number(F(n,r.total))),A,H)
            return A.div(a,z),tuple((y,A.div(x,z))for y,x in sorted(Q.items()))
        finally:H.close()
    def close(self):self.valid=False;self.frames.clear();self.H.close()

class Engine:
    """Actual causal public clock+latent posterior. Old row supplied by
    owner exact/directed strongest JML observer, ticking each actual byte.
    reset returns complete likelihood ratio of prior segment, otherwise
    prefix ratio only; no per-step normalization approximation."""
    def __init__(self,M,A):
        self.M=M;self.A=A;self.clock=Clock(M,A.L);self.valid=True;self.completed=0;self.detached_mass=A.one
        try:self.state=State(M,A)
        except BaseException:self.clock.close();raise
    def probability(self,y,b):
        if not self.valid:raise Refused("actual latent language engine invalidated")
        return self.state.probability(y,b,self.M.mode)
    def observe(self,y,b):
        if not self.valid or type(y)is not int or not 0<=y<=STOP or not 0<b[0]<=b[1]<=1:raise ValueError("actual observed byte and positive old row")
        try:
            V=self.clock.features();P=self.M.dispatch(self.state.types,V,y,self.A.L)
            if self.M.mode:self.detached_mass=self.A.mul(self.detached_mass,self.state.ratio(y,b,self.M.mode))
            self.state.advance(y,b,P,neutral=bool(self.M.mode))
            z=self.mass();complete=None
            if self.clock.commit(y):
                complete=z;self.completed+=1;self.state.close();self.state=State(self.M,self.A);self.detached_mass=self.A.one
            return complete
        except BaseException:self.valid=False;raise
    def mass(self):return self.detached_mass if self.M.mode else self.state.mass()
    def close(self):self.valid=False;self.state.close();self.clock.close()

class Reader:
    """Portable exact byte/STOP reader with independent actual old
    observer and exact point chain posterior. Separate resource ledgers
    supplied by owner (no implicit free preparation). A.s. field STOP
    follows uniform positive old reserve across finite decoded heads and
    old JML's positive geometric STOP lower in each field."""
    def __init__(self,cp,old_limits,latent_limits,*,old=None,owner_certified_boundary=False):
        from role_capture_local import LocalReader
        from causal_evidence_training import FixedModel,FixedReader
        self.cp=bytes(cp);self.M=Model.read(self.cp);M=self.M
        if M.old.startswith(b"JML1"):
            self.old=LocalReader(M.old,old_limits,external=len(self.cp))if old is None else old
            if not isinstance(self.old,LocalReader)or self.old.cp!=M.old:raise ValueError("actual matching old local observer")
            self.local=self.old
        else:
            X=FixedModel.read(M.old)
            self.old=X.reader(old_limits,external=len(self.cp))if old is None else old
            if not isinstance(self.old,FixedReader)or self.old.M!=X:raise ValueError("actual matching strongest fixed evidence observer")
            self.local=self.old.R
        n=self.local.R.fields
        if self.local.L is not old_limits or self.local.R.prefix or n and(not owner_certified_boundary or not M.reset or n%M.reset)or self.local.phase!=n%2:
            raise ValueError("actual initial or certified resetting latent/source field boundary")
        # At a trained ECI1 boundary prior stack and public feature clock
        # may be freshly started ONLY if actual program reset applies.
        if old is not None:self.local.R.external+=len(self.cp)
        try:self.E=Engine(M,Arithmetic(latent_limits));self.E.clock.fields=n;self.valid=True
        except BaseException:
            if old is not None:self.local.R.external-=len(self.cp)
            raise
    @property
    def phase(self):return self.local.phase
    def _ready(self):
        if not self.valid:raise Refused("actual latent stream reader fail-stop")
    def probability(self,y):
        self._ready()
        if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
        b=self.old.probability(y);z=self.E.probability(y,(b,b))
        if z[0]!=z[1]:raise ArithmeticError("actual exact point posterior")
        return z[0]
    def law(self):
        self._ready();a,B=self.E.state.mixture(self.M.mode);D=dict(B);A=self.old.law();L=self.old.L
        Q=tuple(L.add(L.mul(a[0],p),D.get(y,(0,0))[0])for y,p in enumerate(A))
        if min(Q)<=0 or sum(Q)!=1:raise ArithmeticError("actual proper raw byte/STOP row")
        return Q
    def observe(self,y):
        self._ready()
        try:
            if type(y)is not int or not 0<=y<=STOP:raise ValueError("actual byte or STOP")
            b=self.old.probability(y);q=self.E.probability(y,(b,b));z=self.E.observe(y,(b,b))
            if z is None:
                self.E.state.normalize()
                # Current exact online conditional law no longer needs
                # products of previously consumed detached ratios.
                self.E.detached_mass=self.E.A.one
            if self.old.observe(y)!=b or self.phase!=self.E.clock.phase or q[0]!=q[1]:raise ArithmeticError("actual unchanged old symbol clock")
            return q[0]
        except BaseException:self.valid=False;raise
    def close(self):
        self.valid=False;self.E.close();self.local.R.poison=True
        if hasattr(self.old,"valid"):self.old.valid=False

@dataclass(frozen=True)
class NeutralEvent:
    type:int
    depth:int
    y:int
    old:tuple
    marginal:tuple # (actual top state index, normalized positive probability box)
    operations:tuple
    reset:bool

def neutral_events(M,A,source):
    """Exact all-use neutral transition posterior, no output labels or
    hidden state fitting. source yields actual chronological (byte or
    STOP, directed strongest old target bound), owner binds same CP.
    Neutral head ignored, actual typed dispatch and proper transition
    rows unchanged. The posterior marginals support source emission
    cold/Jensen proposals; actual full finite edit score still authority.
    Yields no future context; each event commits before next.
    """
    C=Clock(M,A.L);S=State(M,A)
    try:
        for y,b in source:
            if type(y)is not int or not 0<=y<=STOP or not 0<b[0]<=b[1]<=1:raise ValueError("actual positive raw source target")
            V=C.features();P=M.dispatch(S.types,V,y,A.L);f=S.frames[-1];z=S.mass();m=tuple((i,A.div(x,z))for i,x in f.marginal);t=f.type;d=len(S.frames)
            S.advance(y,b,P,neutral=True);r=C.commit(y)
            yield NeutralEvent(t,d,y,tuple(b),m,P,r)
            if r:S.close();S=State(M,A)
    finally:S.close();C.close()

