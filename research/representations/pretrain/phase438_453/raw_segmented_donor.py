"""Proper segmented raw donor, actual Phase445 nonempty fragments.

Physical delimiter is learned/declared by owner, not a semantic
parser. A fragment start emits actual original bytes through one or
more nonempty fragment endpoints, preserving ALL raw gaps between
them. First endpoint mandatory, then proper STOP/continue at each
endpoint, final endpoint forced STOP. Empty fragments are not stops
or starts. General actual prior segmentation also supported.

Start weights from shared finite raw controller and/or actual prior
pointer distribution; no target-dependent selection. Proper finite
D law with exact direct prefix row, optional incremental Cursor,
and generic finite donor MAP adapter. Outer owner prices actual
raw memory, delimiter, operation, old reserve and raw-donor mix.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from bisect import bisect_left
from causal_native_package import Reader as Code,u,blob,finish,index
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from raw_finite_operations import STOP,nat,dims,values,Op,MatchOp,vec,readvec
from raw_variable_span_renderer import PortTape
from raw_finite_donor_map import Donor,StateDonor

def _f(x):
    if type(x)not in(int,F):raise ValueError("actual exact rational segment weight")
    return F(x)
def _op(o):
    if type(o)not in(Op,MatchOp):raise ValueError("actual finite segment operation")
    return bytes((int(type(o)is MatchOp),))+o.wire()
def _readop(R):return (Op,MatchOp)[index(R.raw(1)[0],2)].read(R)
def _bits(x):return 1+(x.numerator.bit_length()+x.denominator.bit_length()+63)//64

@dataclass(frozen=True)
class Delimiter:
    raw:bytes
    def __post_init__(self):
        if type(self.raw)is not bytes or not self.raw:raise ValueError("actual physical nonempty delimiter")
    def wire(self):return b"RSD1"+blob(self.raw)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RSD1":raise ValueError("actual delimiter code")
        D=cls(R.blob());finish(R,D.wire());return D
    def fragments(self,w):
        """Leftmost nonoverlapping raw split, no empty fragment.
        Inter-fragment gaps/trailing delimiters are never fabricated."""
        if type(w)is not bytes:raise ValueError("actual completed donor raw bytes")
        A=[];i=0
        while True:
            j=w.find(self.raw,i)
            if j<0:
                if i<len(w):A.append((i,len(w)))
                return tuple(A)
            if i<j:A.append((i,j))
            i=j+len(self.raw)

@dataclass(frozen=True)
class Field:
    raw:bytes
    fragments:tuple
    ports:PortTape
    def __post_init__(self):
        if type(self.raw)is not bytes or type(self.fragments)is not tuple or not isinstance(self.ports,PortTape)or self.ports.n!=len(self.fragments):raise ValueError("actual completed segmented donor")
        b=0
        for r in self.fragments:
            if type(r)is not tuple or len(r)!=2 or any(not nat(x)for x in r)or not b<=r[0]<r[1]<=len(self.raw):raise ValueError("actual ordered disjoint nonempty fragment")
            b=r[1]
    @classmethod
    def build(cls,raw,segments,types,L,ports=None,*,owner_certified=False):
        """Actual physical delimiter or owner-certified general
        segmentation of already completed donor. Returned boundary/
        port storage caller-owned; raw bytes borrowed once."""
        if owner_certified is not True:raise ValueError("actual observed prior segment provider")
        S=segments.fragments(raw)if isinstance(segments,Delimiter)else tuple(segments)
        T=PortTape.build(types,len(S),ports,L);return cls(raw,S,T)
    @property
    def starts(self):return tuple(a for a,b in self.fragments)
    @property
    def ends(self):return tuple(b for a,b in self.fragments)

@dataclass(frozen=True)
class Policy:
    query:tuple
    port:tuple
    hazard:F
    start:object
    init:object=None
    step:object=None
    def __post_init__(self):
        dims(self.query);dims(self.port)
        if not isinstance(self.hazard,F)or not 0<self.hazard<1 or type(self.start)not in(Op,MatchOp)or self.start.ins!=self.query+self.port or len(self.start.outs)!=1 or(self.init is None)!=(self.step is None):raise ValueError("actual proper shared fragment start/STOP control")
        if self.init is not None:
            if type(self.init)not in(Op,MatchOp)or type(self.step)not in(Op,MatchOp)or self.init.ins!=self.query+self.port:raise ValueError("actual typed fragment continuation")
            Z=self.init.outs
            if self.step.ins!=self.query+self.port+Z+self.port or self.step.outs[:-2]!=Z or len(self.step.outs)!=len(Z)+2:raise ValueError("actual typed learned fragment endpoint")
    @classmethod
    def unit(cls,query,port,hazard):return cls(query,port,_f(hazard),Op.constant(query+port,(2,),(1,)))
    def wire(self):
        z=b"RSF1"+vec(self.query)+vec(self.port)+u(self.hazard.numerator)+u(self.hazard.denominator)+_op(self.start)+bytes((self.step is not None,))
        return z if self.step is None else z+_op(self.init)+_op(self.step)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RSF1":raise ValueError("actual paid fragment operation")
        Q,T=readvec(R),readvec(R);h=F(R.uint(),R.uint());S=_readop(R);f=R.raw(1)[0]
        if f not in(0,1):raise ValueError("actual fragment continuation flag")
        P=cls(Q,T,h,S,*((_readop(R),_readop(R))if f else(None,None)));finish(R,P.wire());return P

class Plan:
    """Immutable actual prior segmented fields at one pretarget
    boundary. Row/target do not need to enumerate all fragment spans.
    External start weights, if supplied, are actual nonnegative
    causal pointer masses; pure normalized conditional D, not a
    hidden source-specific parameter or raw target location.
    """
    def __init__(self,P,fields,q,L,*,weights=None,cache=False,owner_certified=False):
        if owner_certified is not True or not isinstance(P,Policy)or type(fields)is not tuple or any(not isinstance(f,Field)or f.ports.types!=P.port for f in fields)or type(cache)is not bool:raise ValueError("actual prior segmented owner")
        values(P.query,q)
        if weights is not None and(type(weights)is not tuple or len(weights)!=len(fields)or any(type(R)is not tuple or len(R)!=len(f.fragments)or any(_f(v)<0 for v in R)for f,R in zip(fields,weights))):raise ValueError("actual prior fragment weight shape")
        self.P=P;self.fields=fields;self.q=q;self.L=L;self.weights=weights;self.H=Arena(L);self.cache=None;self.valid=False;self.Z=F(0);self.stats=dict(starts=0,row_calls=0,target_calls=0,match_visits=0,cursor_rows=0,cursor_advances=0,cursor_group_hits=0,cursor_group_refused=0);self.starts=[];self.ends=[]
        try:
            for f in fields:
                self.H.add(3+2*len(f.fragments));self.starts.append(f.starts);self.ends.append(f.ends)
            self.constant=None;S=P.start
            if type(S)is Op and not S.rows:
                if S.coords is None:self.constant=S.default[0]
                elif not S.coords[0].kind:self.constant=S.coords[0].ref
                elif S.coords[0].ref<len(q):self.constant=q[S.coords[0].ref]
            if self.constant is not None and weights is None:
                n=sum(len(f.fragments)for f in fields);self.stats["starts"]=n;self.Z=self._q(F(n*self.constant))
            else:
                C=[]
                for j,f in enumerate(fields):
                    R=[]
                    for i in range(len(f.fragments)):
                        v=self._weight(j,i);self.stats["starts"]+=1;self.Z=self._q(self.Z+v)
                        if cache:self.H.add(2+_bits(v));R.append(v)
                    if cache:C.append(tuple(R))
                if cache:self.cache=tuple(C)
            self.valid=True
        except BaseException:self.close();raise
    def close(self):
        self.valid=False;self.fields=();self.weights=None;self.cache=None;self.starts=[];self.ends=[];self.H.close()
    def _q(self,x):
        if self.L.bits is not None and(x.numerator.bit_length()>self.L.bits or x.denominator.bit_length()>self.L.bits):raise Refused("actual fragment rational limb cap")
        return x
    def _live(self):
        if not self.valid:raise ValueError("actual live frozen segmented donor")
    def _weight(self,j,i):
        self.L.charge()
        if self.cache is not None:return self.cache[j][i]
        v=self.constant if self.constant is not None else self.P.start.apply(self.q+self.fields[j].ports.get(i))[0]
        return self._q(F(v)*(F(1)if self.weights is None else _f(self.weights[j][i])))
    def start_state(self,j,i):
        if self.P.init is None:return ()
        self.L.charge();return self.P.init.apply(self.q+self.fields[j].ports.get(i))
    def endpoint(self,j,i,k,z):
        """Actual stop after nonempty fragment k, local state updated
        only on continuation. Final endpoint forced independent of
        any learned further action."""
        f=self.fields[j];h=self.P.hazard
        if k==len(f.fragments)-1:return F(1),z
        if self.P.step is None:return h,z
        self.L.charge();R=self.P.step.apply(self.q+f.ports.get(i)+z+f.ports.get(k));s,c=R[-2:]
        if not(s or c):s=c=1
        return self._q(s*h/(s*h+c*(1-h))),R[:-2]
    def _matches(self,j,p):
        f=self.fields[j];A=self.starts[j];m=len(p)
        if not A:return
        if not p:
            for i in range(len(A)):self.L.charge();yield i
            return
        # Actual geometry heuristic chooses exact starts scan or raw
        # C substring search; both retain all overlapping matches.
        if len(A)*m<=len(f.raw):
            for i,a in enumerate(A):
                self.L.charge()
                if a+m<=self.ends[j][-1]and f.raw.startswith(p,a):self.stats["match_visits"]+=1;yield i
        else:
            a=0
            while True:
                self.L.charge();k=f.raw.find(p,a)
                if k<0:return
                a=k+1;i=bisect_left(A,k)
                if i<len(A)and A[i]==k and k+m<=self.ends[j][-1]:self.stats["match_visits"]+=1;yield i
    def _at(self,j,i,m):
        """Actual prefix path cylinder at this prior start, before
        its current endpoint choice (if any)."""
        a=self.starts[j][i];p=a+m;E=self.ends[j];k=bisect_left(E,p,i);w=self._weight(j,i)
        if not w or k>=len(E):return None
        z=self.start_state(j,i)
        if self.P.step is None:v=self._q(w/self.Z*(1-self.P.hazard)**(k-i))
        else:
            v=self._q(w/self.Z)
            for r in range(i,k):
                h,z=self.endpoint(j,i,r,z);v=self._q(v*(1-h))
                if not v:return None
        if not v:return None
        return Path(j,i,p,k,z,v)
    def _branch(self,X):
        """One actual deterministic raw continuation after endpoint
        stop/continue. Raw separators remain literal prior bytes."""
        j,i,p,k,z,v=X.field,X.start,X.pos,X.end,X.state,X.mass;E=self.ends[j];f=self.fields[j];t=F(0)
        if p==E[k]:
            h,z=self.endpoint(j,i,k,z);t=self._q(v*h);v=self._q(v*(1-h));k+=1
        if not v:return t,None
        if p>=E[-1]or k>=len(E):raise ArithmeticError("actual final fragment STOP forced")
        return t,(f.raw[p],Path(j,i,p+1,k,z,v))
    def row(self,p):
        self._live()
        if type(p)is not bytes:raise ValueError("actual predicted raw prefix")
        self.stats["row_calls"]+=1;t=F(0);D={}
        if not self.Z:return t,()
        for j in range(len(self.fields)):
            for i in self._matches(j,p):
                X=self._at(j,i,len(p))
                if X is None:continue
                a,R=self._branch(X);t=self._q(t+a)
                if R is not None:y,V=R;D[y]=self._q(D.get(y,F(0))+V.mass)
        return t,tuple(sorted(D.items()))
    def target(self,w):
        """Exact complete raw donor word probability, source or
        actual prediction scoring, no target-conditioned denominator."""
        self._live()
        if type(w)is not bytes:raise ValueError("actual complete raw word")
        self.stats["target_calls"]+=1;t=F(0)
        if not w or not self.Z:return t
        for j in range(len(self.fields)):
            for i in self._matches(j,w):
                X=self._at(j,i,len(w))
                if X is not None and X.pos==self.ends[j][X.end]:
                    h,z=self.endpoint(j,i,X.end,X.state);t=self._q(t+X.mass*h)
        return t
    def mass(self,prefix):
        p=tuple(prefix)
        if any(not nat(y)or y>STOP for y in p):raise ValueError("actual raw extended prefix")
        if STOP in p[:-1]:return F(0)
        if p and p[-1]==STOP:return self.target(bytes(p[:-1]))
        if not p:return F(1)if self.Z else F(0)
        t,R=self.row(bytes(p));return self._q(t+sum(v for y,v in R))
    def donor(self):
        self._live()
        if not self.Z:raise ValueError("actual empty segmented provider must use declared outer fallback")
        return Donor(lambda p,d:self.row(p),max((E[-1]-A[0]for A,E in zip(self.starts,self.ends)if A),default=0),owner_certified=True)
    def state_donor(self):
        """Actual immutable active-path lease for generic exact MAP,
        no prefix rescan. Same pure D law as direct donor()."""
        self._live()
        if not self.Z:raise ValueError("actual empty segmented provider must use declared outer fallback")
        return StateDonor(lambda:self.cursor(group=True),max((E[-1]-A[0]for A,E in zip(self.starts,self.ends)if A),default=0),owner_certified=True)
    def cursor(self,*,group=False):
        self._live()
        def rows():
            if self.Z:
                for j,f in enumerate(self.fields):
                    for i,a in enumerate(self.starts[j]):
                        w=self._weight(j,i)
                        if w:yield Path(j,i,a,i,self.start_state(j,i),self._q(w/self.Z))
        return Cursor(self,rows(),group=group)
    def receipt(self):
        self._live();return dict(self.stats,fields=len(self.fields),fragments=sum(map(len,self.starts)),active=bool(self.Z),named=self.L.receipt(),scope="actual pure segmented donor; raw fields/outer state owner separately priced")

@dataclass(frozen=True)
class Path:
    field:int
    start:int
    pos:int
    end:int
    state:tuple
    mass:F

class Cursor:
    """Exact immutable incremental prefix state. A physical start
    follows one deterministic raw path (stochastic STOP only), hence
    at a stable MAP prefix antichain it inhabits at most one cursor.
    Optional grouping builds each next path once per expanded parent.
    Named storage refusal of this cache uses exact ordinary rescan,
    never a changed probability/stop decision.
    """
    def __init__(self,P,rows,*,group=False):
        if type(group)is not bool:raise ValueError("actual optional cursor grouping")
        self.P=P;self.H=Arena(P.L);self.G=None;self.valid=False;self.rows=[];self.mass=F(0);self.group=group;self.row_cache=None;self.groups=None
        try:
            for X in rows:
                self.H.add(self.cells(X));self.rows.append(X);self.mass=P._q(self.mass+X.mass)
            self.valid=True
        except BaseException:self.close();raise
    def cells(self,X):return 7+len(X.state)+_bits(X.mass)
    def close(self):
        self.valid=False;self.rows=[];self.groups=None;self.row_cache=None
        if self.G is not None:self.G.close();self.G=None
        self.H.close()
    def _check(self):
        if not self.valid:raise ValueError("actual live incremental segment prefix")
        self.P._live()
    def row(self):
        self._check()
        if self.row_cache is not None:return self.row_cache
        P=self.P;P.stats["cursor_rows"]+=1;t=F(0);D={};G=Arena(P.L)if self.group else None;C={}if G is not None else None
        try:
            for X in self.rows:
                P.L.charge();a,R=P._branch(X);t=P._q(t+a)
                if R is None:continue
                y,V=R;D[y]=P._q(D.get(y,F(0))+V.mass)
                if G is not None:
                    try:G.add(self.cells(V)+(2 if y not in C else 0))
                    except Refused:
                        G.close();G=None;C=None;P.stats["cursor_group_refused"]+=1
                    else:C.setdefault(y,[]).append(V)
            if t+sum(D.values())!=self.mass:raise ArithmeticError("actual incremental donor prefix partition")
            R=tuple(sorted(D.items()))
            try:self.H.add(2+_bits(t)+sum(2+_bits(v)for y,v in R))
            except Refused:
                if G is not None:G.close()
                return t,R # actual completed row, no optional retention
            self.row_cache=t,R
            if G is not None:self.G=G;self.groups={y:tuple(V)for y,V in C.items()};G=None
            return t,R
        finally:
            if G is not None:G.close()
    def advance(self,y):
        self._check()
        if not nat(y)or y>=STOP:raise ValueError("actual continuing raw byte; STOP cuts whole field")
        self.P.stats["cursor_advances"]+=1
        if self.groups is not None:
            self.P.stats["cursor_group_hits"]+=1
            return Cursor(self.P,self.groups.get(y,()),group=self.group)
        def rows():
            for X in self.rows:
                self.P.L.charge();a,R=self.P._branch(X)
                if R is not None and R[0]==y:yield R[1]
        return Cursor(self.P,rows(),group=self.group)
    def __enter__(self):self._check();return self
    def __exit__(self,*e):self.close()

def union(rows,max_length,weights,*,owner_certified=False):
    """Exact normalized finite union of active donor components.
    rows_j(prefix)->(absolute terminal, absolute child masses);
    weights actual positive pretarget branch masses, normalized once.
    Inactive components MUST be resolved by declared outer fallback
    before this call (no target-conditioned renormalization).
    """
    if owner_certified is not True or type(rows)is not tuple or not rows or any(not callable(r)for r in rows)or type(weights)is not tuple or len(weights)!=len(rows)or any(_f(w)<=0 for w in weights):raise ValueError("actual complete active donor union")
    W=tuple(map(_f,weights));Z=sum(W);W=tuple(w/Z for w in W)
    def expand(p,d):
        t=F(0);D={}
        for f,w in zip(rows,W):
            a,R=f(p);a=_f(a);z=a;seen=set()
            if not 0<=a<=1:raise ValueError("actual nonnegative branch terminal mass")
            t+=w*a
            for y,v in R:
                v=_f(v)
                if not nat(y)or y>=STOP or y in seen or not 0<=v<=1:raise ValueError("actual unique branch byte cylinder")
                seen.add(y);z+=v;D[y]=D.get(y,F(0))+w*v
            if z>1 or not p and z!=1:raise ValueError("actual complete normalized branch prefix")
        return t,tuple(sorted((y,v)for y,v in D.items()if v))
    return Donor(expand,max_length,owner_certified=True)

