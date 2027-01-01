"""RECONSTRUCTED source after cloud reset; NOT byte-identical Phase379 file.

Exact all-use source learning of equivariant donor transport.

General arbitrary decoded map/guard model has a complete causal COUNT
BAG fallback: group by actual opaque record, old score-observable age,
and transport state. Every causal post-event operation and renderer
uses only that group signature; merge multiplicities exactly. Strong
same-code current-only control reads one latest PRIOR event, not the
persistent state. Actual rendering & root membership owner remain
fixed; positive new score keeps prior support and old reserve.

Native source-born set/clear operation birth: positive typed projection
equality guard has exact last matching event index per actual bound
record tuple. State1 iff latest winning SET after birth (strict), no
later CLEAR. Thus arbitrary many chronologically grouped donor births
can be scored by weighted prefix counts (binary searches on actual
old clock stamps), not per-occurrence state replay or arbitrary masks.
This is EXACT native representation for these declared operations,
not a restriction of general finite transport. Arbitrary linked maps
use Bag. No target labels or raw occurrence IDs in physical code.

Complete actual source acquisition computes fixed-support ideal U,
per offered marker/current control state score U (optional), signed
all-use source residual proposal and optional sparse exact ratio
panels. All positive two-state score rates covered by two orientations
of old-reserving Bernstein interpolation. Actual full CP fee, selected
exact all-rate/replay remain authority; partial/refused source never
excludes models. No raw loader/run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from math import floor,ceil,gcd
from equivariant_donor_transport import Record,Event,Port,Equal,Guard,Transport,Model,marker
from learned_causal_clock import Score
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from predictive_state_operations import ln2_ticks
from bernstein_recipe_selection import Event as ScoreEvent,Term
from learned_causal_clock_fast import integer_mass


def integer(x):
    if type(x)is not int or x<0:raise ValueError('actual nonnegative source event/clock coordinate')
    return x

def _groups(m):
    while m:
        q=m&-m;yield q.bit_length()-1;m-=q


class Bag:
    """General exact causal count bag fallback for arbitrary maps.
    Actual old age score retained, nonnegative old tick. New transport
    birth AFTER observed transport; old LDP birth timestamp BEFORE
    current tick, hence newly born old age=tick at following read.
    """
    def __init__(self,T,score,L,*,current_only=False):
        if not isinstance(T,Transport)or not isinstance(score,Score)or type(current_only)is not bool:raise ValueError('actual complete donor-state/old score law')
        self.T=T;self.score=score;self.L=L;self.current_only=current_only;self.H=Arena(L);self.D={};self.last=None;self.valid=True;self.events=0
    def close(self):self.D.clear();self.H.close();self.valid=False;self.last=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def weighted_records(self):
        if not self.valid:raise ValueError('actual active donor state bag')
        for r,V in self.D.items():
            b=c=0;s=self.T.instantaneous(r,self.last)if self.current_only else None
            for (a,q),n in V.items():
                self.L.charge();w=self.score.weight(a)*n;b+=w;c+=w*self.T.score[s if self.current_only else q]
                if self.L.bits is not None and max(b.bit_length(),c.bit_length())>self.L.bits:raise Refused('actual donor weight aggregate limb')
            yield r,b,c
    def commit(self,E,births,tick,reset=False):
        if not self.valid or not isinstance(E,Event)or type(reset)is not bool:raise ValueError('actual completed causal event')
        t=integer(tick);H=Arena(self.L);D={}
        def put(r,a,q,n):
            V=D.get(r)
            if V is None:H.add(2+sum(2+len(w)for s,w in r.root+r.donor));V={};D[r]=V
            k=a,q
            if k not in V:H.add(3);V[k]=0
            z=V[k]+n
            if self.L.bits is not None and z.bit_length()>self.L.bits:raise Refused('actual donor multiplicity limb')
            V[k]=z
        try:
            if not reset:
                for r,V in self.D.items():
                    m=None if self.current_only else self.T.maps[self.T.route(r,E)];self.L.charge(1+len(self.T.rules))
                    for (a,q),n in V.items():self.L.charge();put(r,min(self.score.cap,a+t),0 if self.current_only else m(q),n)
                for r,n in births:
                    if not isinstance(r,Record)or type(n)is not int or n<=0:raise ValueError('actual complete positive newly born donor occurrences')
                    self.L.charge();put(r,min(self.score.cap,t),0 if self.current_only else self.T.born(r,E),n)
            self.H.close();self.H=H;self.D=D;H=None;self.last=None if reset else E;self.events+=1
        except BaseException:self.close();raise
        finally:
            if H is not None:H.close()


@dataclass(frozen=True)
class Projection:
    event_type:object
    pairs:tuple # (Port(kind root/donor),actual observed operand index)
    def __post_init__(self):
        if self.event_type is not None:integer(self.event_type)
        if type(self.pairs)is not tuple or self.pairs!=tuple(sorted(set(self.pairs)))or any(not isinstance(p,Port)or p.kind==2 or type(j)is not int or j<0 for p,j in self.pairs):raise ValueError('actual positive typed projection-equality route')
    def guard(self):return Guard(self.event_type,tuple(sorted(Equal(p,Port(2,j))for p,j in self.pairs)))
    def observed(self,E):
        if self.event_type is not None and self.event_type!=E.type_id:return None
        if any(j>=len(E.operands)for p,j in self.pairs):return None
        return tuple(E.operands[j]for p,j in self.pairs)
    def record(self,R):
        A=tuple((R.root if p.kind==0 else R.donor)[p.i]if p.i<len(R.root if p.kind==0 else R.donor)else None for p,j in self.pairs)
        return None if any(v is None for v in A)else A

@dataclass(frozen=True)
class Marker:
    set:Projection
    clear:object=None
    clear_first:bool=True
    def __post_init__(self):
        if not isinstance(self.set,Projection)or self.clear is not None and(not isinstance(self.clear,Projection)or self.clear==self.set)or type(self.clear_first)is not bool:raise ValueError('actual source-born shared set/clear operation pair')
    def transport(self,score=(1,1)):return marker(self.set.guard(),score,None if self.clear is None else self.clear.guard(),clear_first=self.clear_first)
    def point(self,old,rate,*,high=True,current_only=False):
        if type(rate)is not int and not isinstance(rate,F)or not 0<rate<1 or type(high)is not bool:raise ValueError('actual strict positive state score interpolation')
        x=F(rate);V=(x.denominator-x.numerator,x.denominator);return Model(old,self.transport(V if high else V[::-1]),current_only)


def proposals(record_shapes,event_shapes,*,event_types=True,wildcard=True,global_event=False):
    """All actual SAME-TYPE unary projection-equality witnesses from
    known physical role signatures. No raw literals/ontology, no
    arbitrary masks. Multiport witnessed Projection may be added by
    owner; arbitrary finite maps/guards full fallback. Exact finite
    menu scope (typed compatible role port pairs), not all predicates.
    """
    if any(type(x)is not bool for x in(event_types,wildcard,global_event)):raise ValueError('actual finite source structural menu policy')
    P={};record_shapes=tuple(record_shapes);event_shapes=tuple(event_shapes)
    for root,donor in record_shapes:
        for kind,A in enumerate((root,donor)):
            for i,t in enumerate(A):
                for e,B in event_shapes:
                    for j,z in enumerate(B):
                        if t!=z:continue
                        pairs=((Port(kind,i),j),)
                        if event_types:q=Projection(e,pairs);P.setdefault(q,None)
                        if wildcard:q=Projection(None,pairs);P.setdefault(q,None)
    if global_event:
        for e,B in event_shapes:P.setdefault(Projection(e,()),None)
    return tuple(Marker(p)for p in sorted(P,key=lambda p:p.guard().wire()))


class Index:
    """Exact native latest-match index, reverse grouped by actual
    record-port projection. At read enumerate only guards having an
    ACTUAL prior matching tuple, not every candidate×record pair.
    All absent set guards have state0 for every birth. Same-law
    direct per-marker lookup available. Raw keys ephemeral.
    """
    def __init__(self,markers,L):
        self.markers=tuple(markers);P=tuple(dict.fromkeys(p for m in markers for p in (m.set,m.clear)if p is not None));self.P=P;self.L=L;self.H=Arena(L);self.group={p:tuple(q for q,j in p.pairs)for p in P};self.G=tuple(dict.fromkeys(self.group.values()));self.D={g:{}for g in self.G};self.setters={}
        for i,m in enumerate(self.markers):self.setters.setdefault(m.set,[]).append(i)
        self.last=None;self.n=0;self.valid=True;self.inserts=0
    def close(self):self.valid=False;self.D.clear();self.H.close();self.last=None
    @staticmethod
    def key(G,R):
        A=[]
        for p in G:
            V=R.root if p.kind==0 else R.donor
            if p.i>=len(V):return None
            A.append(V[p.i])
        return tuple(A)
    def lookup(self,p,R):
        g=self.group[p];k=self.key(g,R);return self.D[g].get(k,{}).get(p)if k is not None else None
    def boundary(self,m,R):
        a=self.lookup(m.set,R)
        if a is None:return None
        b=None if m.clear is None else self.lookup(m.clear,R)
        if b is not None and (b>a or b==a and m.clear_first):return None
        return a
    def current(self,m,R):
        a=self.boundary(m,R);return self.last is not None and a==self.n-1
    def matches(self,R):
        """Yield marker id, exact persistent boundary, same-guard
        current-only state1. No duplicate marker IDs, no absent-set
        query can contribute a positive marked occurrence.
        """
        for g,D in self.D.items():
            self.L.charge(1+len(g));k=self.key(g,R)
            if k is None:continue
            V=D.get(k)
            if V is None:continue
            for p,a in V.items():
                for i in self.setters.get(p,()):
                    self.L.charge();m=self.markers[i];b=None if m.clear is None else self.lookup(m.clear,R)
                    if b is not None and(b>a or b==a and m.clear_first):continue
                    yield i,a,self.last is not None and a==self.n-1
    def observe(self,E,reset):
        if not self.valid or not isinstance(E,Event)or type(reset)is not bool:raise ValueError('actual complete chronological source event')
        try:
            if reset:
                self.H.close();self.D={g:{}for g in self.G};self.last=None
            else:
                for p in self.P:
                    self.L.charge(1+len(p.pairs));k=p.observed(E)
                    if k is None:continue
                    D=self.D[self.group[p]];V=D.get(k)
                    if V is None:self.H.add(2+sum(2+len(w)for t,w in k));V={};D[k]=V
                    if p not in V:self.H.add(2);self.inserts+=1
                    V[p]=self.n
                self.last=E
            self.n+=1
        except BaseException:self.close();raise

class Timeline:
    """Append-only actual owner birth history; validate each birth
    ONCE, then borrow exact immutable prefixes without O(occurrences)
    copies or rescans per pre-read record. Replace the object on reset
    (never mutate already observed prefix). Caller-owned source input.
    """
    def __init__(self):self._points=[]
    def append(self,ordinal,clock):
        a,b=integer(ordinal),integer(clock)
        if self._points and (a<self._points[-1][0]or b<self._points[-1][1]):raise ValueError('actual chronological donor birth')
        self._points.append((a,b))
    def view(self):return BirthView(self,len(self._points))

@dataclass(frozen=True)
class BirthView:
    timeline:Timeline
    extent:int
    def __post_init__(self):
        if not isinstance(self.timeline,Timeline)or type(self.extent)is not int or not 0<=self.extent<=len(self.timeline._points):raise ValueError('actual immutable observed birth prefix')
    def __len__(self):return self.extent
    def __getitem__(self,i):
        if type(i)is not int:raise ValueError('actual finite birth coordinate')
        j=i+self.extent if i<0 else i
        if not 0<=j<self.extent:raise IndexError(i)
        return self.timeline._points[j]

@dataclass(frozen=True)
class RecordRow:
    record:Record
    births:tuple # actual (event ordinal,old clock stamp BEFORE birth), sorted nondecreasing
    mass:object # all prior renderer paths for ONE occurrence
    hit:object
    mask:int # actual recipe membership mask at current pre-event read
    def __post_init__(self):
        if not isinstance(self.record,Record)or not isinstance(self.births,BirthView)and(type(self.births)is not tuple or any(type(a)is not int or type(b)is not int or a<0 or b<0 for a,b in self.births)or any(a[0]>b[0]or a[1]>b[1]for a,b in zip(self.births,self.births[1:])))or type(self.mask)is not int or self.mask<=0 or type(self.mass)is not int and not isinstance(self.mass,F)or type(self.hit)is not int and not isinstance(self.hit,F)or not 0<=self.hit<=self.mass:raise ValueError('actual immutable grouped prior occurrence row')


def bisect(B,field,x,hi,*,right=False):
    l=0
    while l<hi:
        i=(l+hi)//2;z=B[i][field]
        if z<x or right and z==x:l=i+1
        else:hi=i
    return l

def weighted_prefix(B,clock,score,boundary=None):
    """Exact old positive guard weight of births STRICTLY before
    boundary (set action after birth). No per-occurrence scoring.
    Old age d=clock-before-birth stamp, actual right/left searches.
    """
    if not B:return 0
    if clock<B[-1][1]:raise ValueError('actual causal old clock before prior birth')
    k=len(B)if boundary is None else bisect(B,0,boundary,len(B));z=score.reserve*k
    for g,v in score.guards:
        x=clock-g.threshold
        if g.op==0:n=bisect(B,1,x,k,right=True)-bisect(B,1,x,k)
        elif g.op==1:n=k-bisect(B,1,x,k)
        else:n=bisect(B,1,x,k,right=True)
        z+=v*n
    return z

@dataclass(frozen=True)
class Proposal:
    marker:Marker
    current_only:bool
    high:bool
    derivative:tuple # natural-log ticks at neutral score
    raw_upper:object # directed log2 ticks or None
    fee:int
    paid_upper:object
    cp:bytes
    index:int
    pair:object=None # actual (set marker id,clear marker id) linked birth


class Catalog:
    """Complete actual source shape and target masses only. Optional
    all-candidate exact sparse state ratio retention; named refusal
    drops only optional retention, never score evidence. By default
    complete support ideal bound and conservative linear state U, not
    expensive per-candidate raw log loops. Exact actual candidate fit
    consumes retained profiles or independent source replay.
    """
    def __init__(self,markers,old_score,weights,L,A,W,bits,*,source_token,old_token,owner_certified=False,retain=False,bound_mode='linear',linked=False):
        M=tuple(markers);w=tuple(map(F,weights))
        if owner_certified is not True or source_token is None or old_token is None or not M or len(set(M))!=len(M)or any(not isinstance(m,Marker)for m in M)or not isinstance(old_score,Score)or not w or min(w)<0 or not sum(w)<1 or type(retain)is not bool or bound_mode not in('none','linear','log')or A.log_bits!=bits or type(linked)is not bool or linked and(any(m.clear is not None for m in M)or len({m.set for m in M})!=len(M)):raise ValueError('actual complete source and fixed positive donor score bank')
        self.markers=M;self.old_score=old_score;self.weights=w;self.L=L;self.A=A;self.W=W;self.bits=bits;self.S=1<<bits;self.ln2=ln2_ticks(bits)[0];self.source_token=source_token;self.old_token=old_token;self.bound_mode=bound_mode;self.index=Index(M,L);self.H=Arena(L);self.keep=Arena(L);self.retain=retain;self.base=[];self.rows=[{}for _ in range(2*len(M))];self.stats=[[0,0,0,0]for _ in self.rows];self.linked=linked;self.pair_delta={};self.pair_rows={};self.orders={};self.order_bits=[[0,0]for _ in M];self.valid=True;self.sealed=False;self.n=self.records=self.occurrences=self.hit_events=self.support_U=0;self.recipe_occurrences=self.active_cases=self.hit_cases=0
        try:self.H.add(10*len(M)+len(w))
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.sealed=False;self.index.close();self.H.close();self._drop();self.stats=[];self.pair_delta.clear();self.orders.clear();self.order_bits=[]
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def _drop(self):self.retain=False;self.base=[];self.rows=[];self.pair_rows.clear();self.keep.close()
    def _savebase(self,B,N,H):
        if not self.retain:return
        try:self.keep.add(3+2*len(N));self.base.append((B,tuple(zip(N,H))))
        except (Refused,MemoryError):self._drop()
    def _saverow(self,j,V):
        if not self.retain or not V:return
        try:self.keep.add(2+3*len(V));self.rows[j][self.n]=tuple(V)
        except (Refused,MemoryError):self._drop()
    def _upper(self,x):
        if x<0:raise ArithmeticError('actual independent state-score upper includes neutral')
        if self.bound_mode=='none':return 0
        if self.bound_mode=='log':return self.A.log(self.A.qadd(1,x))[1]
        return ceil(self.A.qdiv(self.A.qmul(x,self.S*self.S),self.ln2))
    def _order(self,i,j,which):
        k=i,j;v=self.orders.get(k)
        if v is None:self.H.add(4);v=[0,0];self.orders[k]=v
        v[which]+=1
    def _order_masks(self,I,J,which):
        # Only existence matters to the physical linked menu; no pair
        # counter increment per donor occurrence. Distinct marker only.
        for i in _groups(I):
            self.L.charge();self.order_bits[i][which]|=J&~(1<<i)
    def _orders_finish(self):
        for i,(a,b)in enumerate(self.order_bits):
            for j in _groups(a|b):
                self.L.charge();self.H.add(4);self.orders[i,j]=[int(bool(a>>j&1)),int(bool(b>>j&1))]
    def _pair_save(self,key,V):
        if not self.retain:return
        try:
            R=self.pair_rows.get(key)
            if R is None:self.keep.add(2);R={};self.pair_rows[key]=R
            # Explicit empty V overrides a nonconstant set-only term.
            self.keep.add(2+3*len(V));R[self.n]=tuple(V)
        except (Refused,MemoryError):self._drop()
    def _common(self,B,N,H,live):
        if any(type(a)is not int for a in (*N,*H)):return None
        L=self.A;V=[L.qdiv(p,L.mul(n,n))if live>>j&1 else F(0)for j,(p,n)in enumerate(zip(self.weights,N))];d=1
        for q in V:d=L.mul(d//gcd(d,q.denominator),q.denominator)
        J=tuple(L.mul(q.numerator,d//q.denominator)for q in V);l=L.qdiv(L.rat(self.S,d),B[1]);u=L.qdiv(L.rat(self.S,d),B[0]);z=max((a.bit_length()+b.bit_length()+j.bit_length()+1 for a,b,j in zip(N,H,J)),default=1)+max(1,len(N).bit_length());wide=z+max(l.numerator.bit_length(),u.numerator.bit_length())<=L.bits
        return J,l,u,wide
    def _frame(self,B,N,H,P,live,X,Y,common):
        L=self.A;d=u=F(0);V=[];v0=0;C=common if all(type(a)is int for a in (*X,*Y))else None
        for k,(p,n,h,a,b)in enumerate(zip(self.weights,N,H,X,Y)):
            if not live>>k&1:continue
            if not 0<=b<=a<=n or not 0<=h-b<=n-a:raise ArithmeticError('actual complete marked prior support partition')
            if not a or a==n or h*a==b*n:continue
            if C is None:
                z=L.qdiv(L.qsub(L.qmul(b,n),L.qmul(h,a)),L.qmul(n,n));d=L.qadd(d,L.qmul(p,z))
            else:
                J,l0,u0,wide=C
                if wide:v0+=J[k]*(b*n-h*a)
                else:v0=L.add(v0,L.mul(J[k],L.sub(L.mul(b,n),L.mul(h,a))))
            if self.bound_mode!='none':
                r=max(L.qdiv(b,a),L.qdiv(h-b,n-a));u=L.qadd(u,L.qmul(p,L.qsub(r,P[k])))
            V.append((k,a,b))
        if not V:return (0,0,0,0),()
        if C is None:
            l=L.qdiv(d,B[0]if d<0 else B[1]);h=L.qdiv(d,B[1]if d<0 else B[0]);a,b=floor(L.qmul(l,self.S)),ceil(L.qmul(h,self.S))
        else:
            J,l,h,wide=C
            if v0<0:l,h=h,l
            x,y=(v0*l.numerator,v0*h.numerator)if wide else(L.mul(v0,l.numerator),L.mul(v0,h.numerator));a,b=x//l.denominator,-((-y)//h.denominator)
        return (a,b,0 if self.bound_mode=='none' else self._upper(L.qdiv(u,B[0])),1),tuple(V)
    def add(self,B,clock,records,observed,reset):
        if not self.valid or self.sealed or not isinstance(observed,Event)or type(reset)is not bool or type(records)is not tuple:raise ValueError('actual complete chronology/immutable prior rows')
        clock=integer(clock);L=self.A;B=L.pair(B);K=len(self.weights);G=2*len(self.markers);N=[0]*K;H=N.copy();Q=[];H0=Arena(self.L)
        try:
            H0.add(6*len(records)+4*K)
            for R in records:
                if not isinstance(R,RecordRow)or R.mask>>K or R.births and R.births[-1][0]>=self.index.n:raise ValueError('actual strictly prior source record/membership')
                z=weighted_prefix(R.births,clock,self.old_score);self.records+=1;self.occurrences+=len(R.births);self.recipe_occurrences+=len(R.births)*R.mask.bit_count()
                self.W.charge(1+len(self.old_score.guards)*max(1,len(R.births).bit_length()),kind='actual grouped donor old score prefix')
                if not z or not R.mass:continue
                m,h=integer_mass(R.mass),integer_mass(R.hit)
                a,b=(L.mul(z,m),L.mul(z,h))if m is not None and h is not None else(L.qmul(z,R.mass),L.qmul(z,R.hit));Q.append((R,z,m,h))
                for j in _groups(R.mask):
                    if type(a)is int and type(N[j])is int:N[j]=L.add(N[j],a);H[j]=L.add(H[j],b)
                    else:N[j]=L.qadd(N[j],a);H[j]=L.qadd(H[j],b)
            self.active_cases+=sum(bool(n)for n in N);self.hit_cases+=sum(bool(h)for h in H);D=base=F(0);live=0;P=[]
            for j,(p,n,h)in enumerate(zip(self.weights,N,H)):
                q=L.qdiv(h,n)if n else F(0);P.append(q);base=L.qadd(base,L.qmul(p,q))
                if n and h and p:live|=1<<j;D=L.qadd(D,L.qmul(p,1-q))
            if base>=B[1]:raise ValueError('actual accepted old target inconsistent with complete prior donor score')
            self.support_U+=L.log(L.qadd(1,L.qdiv(D,B[0])))[1];self._savebase(B,N,H)
            if live:
                self.hit_events+=1;D0={};Removed={};Rect={};Frame={};Memo={};common=self._common(B,N,H,live)
                def put(D,key,w0,R,mass,hit,m):
                    if not w0:return
                    a,b0=(L.mul(w0,mass),L.mul(w0,hit))if mass is not None and hit is not None else(L.qmul(w0,R.mass),L.qmul(w0,R.hit));T=D.get(key)
                    if T is None:H0.add(1+2*K);T=([0]*K,[0]*K);D[key]=T
                    X,Y=T
                    for k in _groups(m):
                        if type(a)is int and type(X[k])is int:X[k]=L.add(X[k],a);Y[k]=L.add(Y[k],b0)
                        else:X[k]=L.qadd(X[k],a);Y[k]=L.qadd(Y[k],b0)
                def merge(D,key,T):
                    V=D.get(key)
                    if V is None:H0.add(1+2*K);V=([0]*K,[0]*K);D[key]=V
                    for X,Y in zip(V,T):
                        for j,a in enumerate(Y):
                            if a:X[j]=L.add(X[j],a)if type(X[j])is int and type(a)is int else L.qadd(X[j],a)
                def frame(X,Y):
                    k=tuple(X),tuple(Y)
                    q=Memo.get(k)
                    if q is None:
                        q=self._frame(B,N,H,P,live,X,Y,common);H0.add(5+2*K+3*len(q[1]));Memo[k]=q
                    return q
                for R,total,mass,hit in Q:
                    m=R.mask&live
                    if not m:continue
                    T=[];Hs=Arena(self.L)
                    try:
                        for i,b,current in self.index.matches(R.record):
                            g=self.markers[i];self.W.charge(1+len(g.set.pairs)+(len(g.clear.pairs)if g.clear is not None else 0)+len(self.old_score.guards)*max(1,len(R.births).bit_length()),kind='actual exact prior witnessed set/clear marker prefix')
                            z=weighted_prefix(R.births,clock,self.old_score,b);v=total if current else 0
                            put(D0,2*i,z,R,mass,hit,m);put(D0,2*i+1,v,R,mass,hit,m)
                            if self.linked:Hs.add(4);T.append((i,b,z,v))
                        if self.linked:
                            # Group actual equivalent latest-event markers.
                            # All members have exactly the same marked
                            # birth-prefix weight/current-only weight.
                            G0={}
                            for i,b,z,v in T:
                                q=(b,z,v);old=G0.get(q)
                                if old is None:Hs.add(4);old=0
                                G0[q]=old|(1<<i)
                            for (a,z,v),I in G0.items():
                                if not z and not v:continue
                                for (b,_,w0),J in G0.items():
                                    self.W.charge(1,kind='actual linked ordered projection rectangle');self.L.charge()
                                    if b>a and z:self._order_masks(I,J,0)
                                    if b<a and z and R.births[0][0]<b:self._order_masks(I,J,1)
                                    if b>=a and z:put(Rect,(0,I,J),z,R,mass,hit,m)
                                    if b==a and v and w0:put(Rect,(1,I,J),v,R,mass,hit,m)
                    finally:Hs.close()
                # Aggregate identical actual rectangle masks BEFORE
                # expanding pairs, exactly preserving all source mass.
                for (mode,I,J),T in Rect.items():
                    for i in _groups(I):
                        for j in _groups(J&~(1<<i)):
                            self.W.charge(1,kind='actual linked rectangle expansion');self.L.charge();merge(Removed,(i,j,mode),T)
                for j,(X,Y)in D0.items():
                    F0,V=frame(X,Y);Frame[j]=F0;v=self.stats[j]
                    for k,x in enumerate(F0):v[k]+=x
                    if V:self._saverow(j,V)
                for key,(X,Y)in Removed.items():
                    i,j,mode=key;p=2*i+mode;A0,B0=D0[p]
                    A1=tuple(L.sub(a,b)if type(a)is int and type(b)is int else L.qsub(a,b)for a,b in zip(A0,X));B1=tuple(L.sub(a,b)if type(a)is int and type(b)is int else L.qsub(a,b)for a,b in zip(B0,Y));F0,V=frame(A1,B1);base=Frame[p];d=self.pair_delta.get(key)
                    if d is None:self.H.add(6);d=[0,0,0,0];self.pair_delta[key]=d
                    # These are sums of exactly the same directed
                    # per-event records, not interval subtraction.
                    for k,(a,b)in enumerate(zip(F0,base)):d[k]+=a-b
                    self._pair_save(key,V)
            self.L.charge(1+len(records));self.index.observe(observed,reset);self.n+=1
        except BaseException:self.close();raise
        finally:H0.close()
    def seal(self,expected,*,owner_certified=False):
        if not self.valid or self.sealed or owner_certified is not True or type(expected)is not int or expected!=self.n or self.index.n!=self.n:raise ValueError('actual complete chronological source extent')
        self.L.charge(0)
        if self.linked:self._orders_finish()
        self.sealed=True
    def shortlist(self,old,*,required=0):
        if not self.valid or not self.sealed or type(old)is not bytes or type(required)is not int:raise ValueError('actual complete source score/physical anchor')
        V=[]
        def offer(m,mode,F0,j,pair=None):
            l,h,u,n=F0;a=m.point(old,F(1,2),high=True,current_only=mode).wire();b=m.point(old,F(1,2),high=False,current_only=mode).wire();fee=8*self.S*(min(len(a),len(b))-len(old));high=l>=-h;cp=a if high else b;D=(l,h)if high else(-h,-l);U=None if self.bound_mode=='none'else u;P=None if U is None else U-fee
            if l>h or n<0 or U is not None and U<0:raise ArithmeticError('actual full pair source endpoint ledger')
            V.append(Proposal(m,mode,high,D,U,fee,P,cp,j,pair))
        for j,F0 in enumerate(self.stats):offer(self.markers[j//2],bool(j&1),F0,j)
        # Actual both strict orders witnessed on live donor histories:
        # no unobserved operation-pair/mask enumeration. Every source
        # score change from these offered pairs accounted, including ties.
        for (i,j),(a,b)in self.orders.items():
            if not a or not b:continue
            m=Marker(self.markers[i].set,self.markers[j].set,True)
            for mode in(0,1):
                p=2*i+mode;d=self.pair_delta.get((i,j,mode),(0,0,0,0));F0=tuple(x+y for x,y in zip(self.stats[p],d));offer(m,bool(mode),F0,p,(i,j))
        Q=tuple(p for p in V if not p.current_only and(p.paid_upper is None or p.paid_upper>required));best=max(Q,key=lambda p:(p.derivative[0],-len(p.cp)),default=None);linked=max((p for p in Q if p.pair is not None),key=lambda p:(p.derivative[0],-len(p.cp)),default=None)
        return dict(offers=tuple(V),best=best,best_linked=linked,support_raw_upper=self.support_U,retained_profiles=self.retain,source_token=self.source_token,old_token=self.old_token)
    def profile(self,p,*,high=None):
        """Actual complete selected positive-score row. Pair inherits
        exact parent set profile except actual changed event rows.
        Omitted invariant terms are exact zero CHANGE; B complete.
        """
        if not self.valid or not self.sealed or not self.retain or not isinstance(p,Proposal)or not 0<=p.index<2*len(self.markers)or bool(p.index&1)!=p.current_only:raise Refused('actual complete selected retained state profile unavailable')
        if p.pair is None:
            if self.markers[p.index//2]!=p.marker:raise ValueError('actual selected source marker owner')
            D={}
        else:
            i,j=p.pair
            if i!=p.index//2 or not 0<=j<len(self.markers)or p.marker!=Marker(self.markers[i].set,self.markers[j].set,True):raise ValueError('actual selected source-linked marker owner')
            D=self.pair_rows.get((i,j,int(p.current_only)),{})
        high=p.high if high is None else high
        if type(high)is not bool:raise ValueError('actual selected state score orientation')
        R=self.rows[p.index]
        for i,(B,T)in enumerate(self.base):
            V={k:(a,b)for k,a,b in (D[i]if i in D else R.get(i,()))};Q=[]
            for k,(n,h)in enumerate(T):
                if k not in V:Q.append(Term((),()));continue
                a,b=V[k]
                if not high:a,b=n-a,h-b
                Q.append(Term((h,b),(n,a)))
            yield ScoreEvent(B,tuple(Q))
    def geometry(self):
        if not self.valid or not self.sealed:raise ValueError('actual complete source marker receipt')
        return dict(events=self.n,grouped_records=self.records,prior_occurrences=self.occurrences,recipe_occurrences=self.recipe_occurrences,active_recipe_cases=self.active_cases,hit_recipe_cases=self.hit_cases,hit_events=self.hit_events,markers=len(self.markers),index_inserts=self.index.inserts,support_raw_upper=self.support_U,retained_profiles=self.retain,changing_frames=tuple(v[3]for v in self.stats),actual_witnessed_order_pairs=len(self.orders),both_order_pairs=sum(bool(a and b)for a,b in self.orders.values()),changed_pair_ledgers=len(self.pair_delta))
