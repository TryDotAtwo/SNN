"""Exact raw renderer for arbitrary positive endpoint measures.

Physical path is actual prior raw field [start,end), then STOP.
Transfer and explicit sparse endpoint providers share the same
prefix law. Direct target/prefix acquisition uses actual active starts
or overlapping KMP, not supplied offsets. Stateful cursor retains
one positive residual vector per viable start, not all endpoints.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import Counter
from raw_substring_donor import Exact,Arena,Refused,STOP,nat,cells
from raw_interval_endpoint import Transfer,Sparse,rational
from raw_conditioned_endpoint import Conditioned,DirectConditioned
from raw_finite_donor_map import Donor,StateDonor,decode

@dataclass(frozen=True)
class Component:
    tag:object
    field:int
    provider:object
    scale:F=F(1)
    def __post_init__(self):
        if not nat(self.field)or type(self.provider)not in(Transfer,Sparse,Conditioned,DirectConditioned):raise ValueError("actual physical endpoint component")
        object.__setattr__(self,"scale",rational(self.scale))

@dataclass(frozen=True)
class StateGroup:
    tag:object
    weight:F
    components:tuple # actual Component rows with UNNORMALIZED within-state weights
    def __post_init__(self):
        if type(self.components)is not tuple or any(type(c)is not Component for c in self.components):raise ValueError("actual complete physical state component extent")
        object.__setattr__(self,"weight",rational(self.weight))

@dataclass(frozen=True)
class Grouped:
    plan:object
    active:F
    inactive:F

def grouped(L,groups,*,owner_certified=False):
    """Actual normalized latent state distribution. Normalize each
    eligible state's complete endpoint measure independently.
    Ineligible state mass returned explicitly; caller's declared
    outer fallback (not target-conditioned renormalization) applies.
    The resulting Plan normalizes only active donor mass.
    """
    if owner_certified is not True or type(groups)is not tuple or any(type(g)is not StateGroup for g in groups)or sum(g.weight for g in groups)!=1:
        raise ValueError("actual normalized pretarget latent state law")
    A=Exact(L);R=[];active=F(0);inactive=F(0)
    for g in groups:
        z=F(0)
        for c in g.components:
            c.provider.check()
            if c.provider.L is not L:raise ValueError("actual same execution resource owner")
            z=A.add(z,A.mul(c.scale,c.provider.Z))
        if not z:inactive=A.add(inactive,g.weight);continue
        if not g.weight:continue
        active=A.add(active,g.weight);q=A.div(g.weight,z)
        for c in g.components:R.append(Component(g.tag,c.field,c.provider,A.mul(q,c.scale)))
    P=Plan(L,tuple(R),owner_certified=True)
    if P.Z!=active or active+inactive!=1:P.close();raise AssertionError("actual complete state normalization")
    return Grouped(P,active,inactive)

def _scan(L,raw,I,p):
    m=len(p);R=[]
    for s in I:
        L.charge(1+min(m,len(raw)-s))
        if s+m<=len(raw)and raw.startswith(p,s):R.append(s)
    return tuple(R)

def _kmp(L,raw,I,p,H):
    m=len(p);pi=[0]*m;j=0
    for i in range(1,m):
        L.charge()
        while j and p[i]!=p[j]:L.charge();j=pi[j-1]
        if p[i]==p[j]:j+=1
        pi[i]=j
    R=[];j=0;k=0
    for i,b in enumerate(raw):
        L.charge()
        while j and b!=p[j]:L.charge();j=pi[j-1]
        if b==p[j]:j+=1
        if j==m:
            s=i+1-m
            while k<len(I)and I[k]<s:L.charge();k+=1
            if k<len(I)and I[k]==s:R.append(s)
            j=pi[j-1]
    return tuple(R)

def matches(L,raw,I,p,mode="auto"):
    """Actual positive physical starts only. KMP optional preparation
    is chosen by declared named visit geometry, not a wall guarantee.
    Both routes preserve every overlapping match.
    """
    if type(p)is not bytes or mode not in("auto","scan","kmp"):raise ValueError("actual raw prefix/matching route")
    if not p:return I
    if not I or len(p)>len(raw):return ()
    d=len(I)*(len(p)+1);k=2*len(p)+2*len(raw)+len(I)
    if mode=="scan"or mode=="auto"and d<=k:return _scan(L,raw,I,p)
    H=Arena(L)
    try:
        try:H.add(len(p)) # optional index admission only
        except Refused:return _scan(L,raw,I,p)
        return _kmp(L,raw,I,p,H)
    finally:H.close()

@dataclass(frozen=True)
class Witness:
    component:int
    tag:object
    field:int
    start:int
    end:int
    lane:object
    mass:F         # absolute normalized donor stopped weight

class Plan:
    """Global positive endpoint weights, normalized once. Borrow
    actual immutable providers; their storage/close belongs to caller.
    Independent branch-specific normalization requires grouped().
    """
    def __init__(self,L,components,*,match="auto",owner_certified=False):
        if owner_certified is not True or type(components)is not tuple or any(type(c)is not Component for c in components)or match not in("auto","scan","kmp"):
            raise ValueError("actual complete endpoint measure")
        self.L=L;self.A=A=Exact(L);self.components=components;self.match=match;self.H=Arena(L);self.live=False;self.Z=F(0);self.active=();self.stats=Counter();self.max_length=0
        try:
            self.H.add(len(components));R=[]
            for i,c in enumerate(components):
                c.provider.check()
                if c.provider.L is not L:raise ValueError("actual same resource owner")
                z=A.mul(c.provider.Z,c.scale);self.Z=A.add(self.Z,z)
                if z:
                    self.H.add(1);R.append(i)
                    self.max_length=max(self.max_length,c.provider.n-c.provider.active[0])
            self.H.add(cells(self.Z));self.active=tuple(R);self.live=True
        except BaseException:self.close();raise
    def check(self):
        if not self.live:raise ValueError("actual live immutable endpoint plan")
        for i in self.active:self.components[i].provider.check()
    def close(self):self.live=False;self.components=();self.active=();self.H.close()
    def _paths(self,p):
        self.check()
        if type(p)is not bytes:raise ValueError("actual raw prefix")
        if len(p)>self.max_length:return
        H=Arena(self.L);cache={};context={}
        try:
            for i in self.active:
                P=self.components[i].provider;key=(P.raw,P.active);R=cache.get(key)
                if R is None:
                    R=matches(self.L,P.raw,P.active,p,self.match);self.stats["matched_start_scans"]+=1
                    try:H.add(2+len(R))
                    except Refused:pass
                    else:cache[key]=R
                C=None
                if type(P)in(Conditioned,DirectConditioned)and P.common is not None:
                    q=(id(P.M),P.common);C=context.get(q)
                    if C is None:
                        C=P.context(p);self.stats["common_prefix_hazard_scans"]+=1
                        try:H.add(4+cells(C.survival))
                        except Refused:pass
                        else:context[q]=C
                for s in R:
                    self.stats["matched_start_visits"]+=1
                    X=P.at_shared(s,s+len(p),C,owner_certified=True)if C is not None else P.at(s,s+len(p))
                    if X is not None:yield i,X
        finally:H.close()
    def row(self,p):
        self.check();self.stats["direct_rows"]+=1
        if not self.Z:return F(0),()
        A=self.A;t=F(0);D={}
        for i,X in self._paths(p):
            c=self.components[i];u,y,v=c.provider.branch(X);t=A.add(t,A.mul(c.scale,u))
            if v:D[y]=A.add(D.get(y,F(0)),A.mul(c.scale,v))
        return A.div(t,self.Z),tuple(sorted((y,A.div(v,self.Z))for y,v in D.items()if v))
    def target(self,w):
        self.check();self.stats["direct_targets"]+=1
        if not self.Z:return F(0)
        A=self.A;z=F(0)
        for i,X in self._paths(w):
            c=self.components[i];z=A.add(z,A.mul(c.scale,c.provider.terminal(X)))
        return A.div(z,self.Z)
    def terminals(self,w,*,lanes=False):
        self.check()
        if type(lanes)is not bool:raise ValueError("actual retained final lane policy")
        if not self.Z:return
        A=self.A
        for i,X in self._paths(w):
            c=self.components[i]
            Q=c.provider.terminal_lanes(X)if lanes else ((None,c.provider.terminal(X)),)
            for lane,t in Q:
                if t:yield Witness(i,c.tag,c.field,X.start,X.pos,lane,A.div(A.mul(c.scale,t),self.Z))
    def mass(self,prefix):
        p=tuple(prefix)
        if any(not nat(y)or y>STOP for y in p):raise ValueError("actual extended raw prefix")
        if STOP in p[:-1]:return F(0)
        if p and p[-1]==STOP:return self.target(bytes(p[:-1]))
        if not p:return F(1)if self.Z else F(0)
        a,R=self.row(bytes(p));return self.A.add(a,sum(v for y,v in R))
    def cursor(self,*,group=True):
        self.check()
        if not self.Z:raise ValueError("actual empty measure uses declared fallback")
        def paths():
            for i in self.active:
                P=self.components[i].provider
                for s in P.active:
                    self.L.charge();yield i,P.root(s)
        return Cursor(self,paths(),group=group)
    def donor(self):
        self.check()
        if not self.Z:raise ValueError("actual empty measure uses declared fallback")
        return Donor(lambda p,d:self.row(p),self.max_length,owner_certified=True)
    def state_donor(self,*,group=True):
        self.check()
        if not self.Z:raise ValueError("actual empty measure uses declared fallback")
        return StateDonor(lambda:self.cursor(group=group),self.max_length,owner_certified=True)
    def receipt(self):
        self.check();return dict(self.stats,components=len(self.components),active_components=len(self.active),
            max_raw_length=self.max_length,named_plan_cells=self.H.n,providers=tuple(self.components[i].provider.receipt()for i in self.active))

class Cursor:
    """Immutable active-start lease. Row continuation mass uses
    backward potential; only admitted child applies row transfer.
    Optional grouping stores path refs and positive continuation
    masses, not a separately allocated vector for every child.
    """
    def __init__(self,P,paths,*,group=True):
        if type(group)is not bool:raise ValueError("actual grouping policy")
        self.P=P;self.group=group;self.H=Arena(P.L);self.G=None;self.valid=False;self.rows=[];self.cache=None;self.groups=None;A=P.A;z=F(0)
        try:
            for i,X in paths:
                c=P.components[i];self.H.add(1+c.provider.path_cells(X));self.rows.append((i,X));z=A.add(z,A.mul(c.scale,X.mass))
            self.mass=A.div(z,P.Z);self.H.add(cells(self.mass));self.valid=True
        except BaseException:self.close();raise
    def check(self):
        self.P.check()
        if not self.valid:raise ValueError("actual live endpoint prefix")
    def close(self):
        self.valid=False;self.rows=[];self.cache=None;self.groups=None
        if self.G is not None:self.G.close();self.G=None
        self.H.close()
    def row(self):
        self.check()
        if self.cache is not None:return self.cache
        P=self.P;A=P.A;t=F(0);D={};G=Arena(P.L)if self.group else None;Q={}if G is not None else None
        try:
            for i,X in self.rows:
                P.L.charge();P.stats["cursor_start_visits"]+=1;c=P.components[i];u,y,v=c.provider.branch(X);t=A.add(t,A.mul(c.scale,u))
                if not v:continue
                D[y]=A.add(D.get(y,F(0)),A.mul(c.scale,v))
                if G is not None:
                    try:G.add(3+cells(v)+(2 if y not in Q else 0))
                    except Refused:G.close();G=None;Q=None;P.stats["group_refused"]+=1
                    else:Q.setdefault(y,[]).append((i,X,v))
            t=A.div(t,P.Z);R=tuple(sorted((y,A.div(v,P.Z))for y,v in D.items()if v))
            if A.add(t,sum(v for y,v in R))!=self.mass:raise AssertionError("actual complete endpoint prefix partition")
            try:self.H.add(2+cells(t)+sum(2+cells(v)for y,v in R))
            except Refused:return t,R
            self.cache=t,R
            if G is not None:self.G=G;self.groups={y:tuple(V)for y,V in Q.items()};G=None
            return self.cache
        finally:
            if G is not None:G.close()
    def advance(self,y):
        self.check()
        if not nat(y)or y>=STOP:raise ValueError("actual continuing raw symbol")
        P=self.P
        def source():
            if self.groups is not None:
                yield from self.groups.get(y,());return
            for i,X in self.rows:
                P.L.charge();c=P.components[i];u,b,v=c.provider.branch(X)
                if v and b==y:yield i,X,v
        def paths():
            for i,X,v in source():
                P.L.charge();P.stats["advanced_starts"]+=1;yield i,P.components[i].provider.advance(X,v)
        return Cursor(P,paths(),group=self.group)
    def terminals(self,*,lanes=False):
        self.check();P=self.P;A=P.A
        for i,X in self.rows:
            c=P.components[i];Q=c.provider.terminal_lanes(X)if lanes else ((None,c.provider.terminal(X)),)
            for lane,t in Q:
                if t:yield Witness(i,c.tag,c.field,X.start,X.pos,lane,A.div(A.mul(c.scale,t),P.Z))

def choose_decoder(P,*,mode="auto",costs=None):
    """Actual same-law direct/stateful MAP. No guessed throughput.
    Direct known reference unless complete applicable cost bounds
    (including active-start leases/old calls) favor stateful route.
    """
    P.check()
    if mode not in("auto","direct","cursor"):raise ValueError("actual endpoint decoder route")
    if mode!="auto":return mode
    if costs is not None:
        d,c=costs
        if len(d)!=2 or len(c)!=2 or not 0<=d[0]<=d[1]or not 0<=c[0]<=c[1]:raise ValueError("actual full cost intervals")
        if c[1]<d[0]:return "cursor"
    return "direct"

def map_decode(P,old,alpha,L,*,mode="auto",costs=None,fallback="full",owner_certified=False):
    """Reuse actual independent branch-and-bound proof/search.
    Empty endpoint mass resolves caller-declared old fallback.
    """
    if owner_certified is not True or P.L is not L:raise ValueError("actual same old/endpoint measure")
    q=choose_decoder(P,mode=mode,costs=costs)
    a=rational(alpha)
    if not a<1:raise ValueError("actual strict old reserve")
    if not P.Z:return decode(None,old,F(0),L,fallback=fallback,owner_certified=True)
    D=P.state_donor()if q=="cursor"else P.donor()
    return decode(D,old,a,L,fallback=fallback,owner_certified=True)

