"""Exact all-use relative-origin transport learner, arbitrary raw fields.

Old uniform copy expert: choose uniformly among ALL start positions
0..len(field) in previous completed raw fields, STOP before each byte
with actual h, forced STOP at field end. For actual observed target w:
 U=(1-h)^|w| (h*m_nonterminal+m_terminal)/Nstarts.

A shared learned translation d maps one retained posterior origin
(field,j) -> same field,j+d if valid (including end), otherwise use
the SAME uniform expert. Any typed origin provider allowed, but it
must be causal before raw output target, full proper owner law.
Outer theta mixes uniform and transported expert, preserves old
other-branch reserve. Copy-target posterior w_i=alpha*U_i/P_i.
Common geometric length factor cancels in relative source derivative:
 D_i(d)=w_i*(sum shifted-hit π_j Nstarts*c_s/T - V_i(d)),
 T=h*m_nonterminal+m_terminal, c_s=h or1 at forced end,
 V=sum valid anchor masses. No hit -> no improvement any theta.

All physical shifts with actual positive support from anchor/hit
differences; every invalid/miss exposure via complete valid interval
difference aggregate. Shared theta objective log(1+theta D_i) concave,
directed tangent/all-rate paid screen and actual rational offers.
No gold offsets or semantics; actual hit list from complete prior raw
fields, not benchmark labels. No arbitrary shift/length/rate grid.
"""
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from math import floor,ceil
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from first_cut_binding_native import SharedLimits
from predictive_state_operations import ticks
from causal_native_package import Reader,u,blob,finish

def nat(x):return type(x)is int and x>=0
def pair(x):
    if type(x)is not tuple or len(x)!=2:raise ValueError("actual directed pair")
    a,b=map(F,x)
    if not 0<=a<=b:raise ValueError("actual nonnegative endpoint pair")
    return a,b
def prob(x):
    a,b=pair(x)
    if a>1:raise ValueError("actual probability endpoint")
    return a,min(F(1),b)
def resolution(total_anchors):
    """At any fixed d at most one target hit and one valid exposure
    term per actual anchor. Rounding each endpoint outward on grid S
    adds <2A/S natural derivative error, <3A/S bit units."""
    if not nat(total_anchors):raise ValueError("actual complete anchor extent")
    return (3*total_anchors+1).bit_length()

@dataclass(frozen=True)
class Frame:
    lengths:tuple # actual previous complete raw fields, order retained
    target_length:int
    hazard:F
    anchors:tuple # (field ID,position,actual normalized posterior pair)
    hits:tuple # (field ID,actual exact target-compatible start)
    copy:tuple # actual posterior alpha*U/P (not arbitrary anchor prior)
    reserve_floor:F # actual other-branch lower (0 only unresolved finite theta=1)
    def __post_init__(self):
        if type(self.lengths)is not tuple or any(not nat(n)for n in self.lengths)or not nat(self.target_length)or type(self.anchors)is not tuple or type(self.hits)is not tuple:raise ValueError("actual prior raw pointer geometry")
        h=F(self.hazard);r=F(self.reserve_floor);w=prob(self.copy)
        if not 0<h<1 or not 0<=r<=1 or w[0]+r>1:raise ValueError("actual proper geometric copy and old reserve posterior bound")
        # Actual w+old branch=1. A verified positive reserve lower
        # tightens copy upper without assuming any new probability.
        w=w[0],min(w[1],1-r)
        def valid(f,j):return nat(f)and f<len(self.lengths)and nat(j)and j<=self.lengths[f]
        A={}
        for f,j,p in self.anchors:
            if not valid(f,j):raise ValueError("actual valid prior origin")
            z=prob(p)
            if z[1]:
                a,b=A.get((f,j),(F(0),F(0)));A[f,j]=(a+z[0],b+z[1])
        if A and not sum(a for a,b in A.values())<=1<=sum(b for a,b in A.values()):raise ValueError("actual conditioned nonzero anchor posterior")
        # Distinct raw start positions (even if word bytes duplicate).
        H=tuple(sorted(set(self.hits)))
        if len(H)!=len(self.hits)or any(not valid(f,j)or j+self.target_length>self.lengths[f]for f,j in H):raise ValueError("actual all distinct complete target-hit starts")
        if not H and w[1]:raise ValueError("no copy support => actual copy target posterior zero")
        object.__setattr__(self,"hazard",h);object.__setattr__(self,"reserve_floor",r);object.__setattr__(self,"copy",w);object.__setattr__(self,"anchors",tuple((f,j,(a,min(F(1),b)))for(f,j),(a,b)in sorted(A.items())));object.__setattr__(self,"hits",H)
    def hit_weights(self):
        """Actual per-start L_s(w)/U(w) for supported target."""
        n=sum(x+1 for x in self.lengths);h=self.hazard;m=sum(j+self.target_length==self.lengths[f]for f,j in self.hits);k=len(self.hits)-m
        if not self.hits:return {}
        T=h*k+m
        return {(f,j):F(n,T)*(1 if j+self.target_length==self.lengths[f]else h)for f,j in self.hits}
    def contrast(self,d,L):
        """Exact all-use directed D_i for one actual shared shift;
        invalid origins contribute uniform fallback, not lost mass."""
        if type(d)is not int:raise ValueError("actual signed relative pointer operation")
        if not self.anchors or not self.copy[1]or not self.hits:return F(0),F(0)
        R=self.hit_weights();nl=nh=hl=hh=F(0)
        for f,j,(a,b)in self.anchors:
            k=j+d
            if 0<=k<=self.lengths[f]:
                nl=L.add(nl,a);nh=L.add(nh,b);z=R.get((f,k),F(0))
                if z:hl=L.add(hl,L.mul(a,z));hh=L.add(hh,L.mul(b,z))
        l=L.add(hl,-min(F(1),nh));h=L.add(hh,-nl);a,b=self.copy
        V=tuple(L.mul(x,y)for x in(l,h)for y in(a,b))
        return max(min(V),-b,self.reserve_floor-1),max(V)

@dataclass(frozen=True)
class Direction:
    offset:int
    derivative:tuple # directed natural derivative integer grid
    rate_upper:int # directed bit upper integer grid all theta∈[0,1]
    hit_pairs:int

class ShiftPanel:
    """Complete actual source inverse support and negative valid-span
    exposure difference atlas. Optional retaining Frames is owner
    physical choice, not needed for acquisition."""
    def __init__(self,L,bits,expected,source_token,old_token,*,retain=False,limbs=None,owner_certified=False):
        if owner_certified is not True or not nat(bits)or not nat(expected)or source_token is None or old_token is None or type(retain)is not bool:raise ValueError("actual complete pointer source and old baseline")
        self.O=L;self.L=SharedLimits(L,limbs);self.H=Arena(L);self.bits=bits;self.S=1<<bits;self.expected=expected;self.source=source_token;self.old=old_token;self.n=0;self.frames=[]if retain else None;self.P={};self.D={};self.Hits=defaultdict(int);self.valid=True;self.sealed=False;self.anchors=0
    def close(self):
        self.valid=False;self.P.clear();self.D.clear();self.Hits.clear();self.frames=None;self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def q(self,p):
        a,b=p;return floor(self.L.mul(a,self.S)),ceil(self.L.mul(b,self.S))
    def add(self,Fm,*,owner_certified=False):
        if not self.valid or self.sealed or owner_certified is not True or not isinstance(Fm,Frame)or self.n>=self.expected:raise ValueError("actual complete source frame order")
        L=self.L;O=self.O
        try:
            if self.frames is not None:self.H.add(5+len(Fm.lengths)+3*len(Fm.anchors)+2*len(Fm.hits));self.frames.append(Fm)
            self.anchors+=len(Fm.anchors);self.n+=1;O.charge()
            if not Fm.anchors or not Fm.copy[1]or not Fm.hits:return
            R=Fm.hit_weights();K=defaultdict(list)
            for (f,j),z in R.items():O.charge();K[f].append((j,z))
            def plus(D,k,a,b):
                if k not in D:self.H.add(3);D[k]=(a,b)
                else:
                    x,y=D[k];D[k]=(x+a,y+b)
            for f,j,(a,b)in Fm.anchors:
                O.charge();p=(L.mul(a,Fm.copy[0]),L.mul(b,Fm.copy[1]));x,y=self.q(p)
                # Exact same-side endpoint subtraction at interval end
                # removes the SAME rounded source term.
                plus(self.D,-j,x,y);plus(self.D,Fm.lengths[f]-j+1,-x,-y)
                Q={}
                for k,z in K.get(f,()):
                    O.charge();v=Q.get(z)
                    if v is None:v=self.q((L.mul(p[0],z),L.mul(p[1],z)));Q[z]=v
                    d=k-j;plus(self.P,d,*v);self.Hits[d]+=1
        except BaseException:self.close();raise
    def seal(self):
        if not self.valid or self.n!=self.expected:raise ValueError("actual complete pointer source only")
        self.sealed=True;return self
    def directions(self):
        if not self.valid or not self.sealed:raise ValueError("actual sealed complete source")
        D=iter(sorted(self.D.items()));v=next(D,None);a=b=0;R=[]
        for d,(x,y)in sorted(self.P.items()):
            self.O.charge()
            while v is not None and v[0]<=d:
                self.O.charge();p,q=v[1];a+=p;b+=q;v=next(D,None)
            if not 0<=a<=b:raise AssertionError("actual nonnegative valid anchor exposure")
            l,h=x-b,y-a
            R.append(Direction(d,(l,h),ceil(F(3*max(h,0),2)),self.Hits[d]))
        return tuple(sorted(R,key=lambda x:(-x.derivative[0],abs(x.offset),x.offset)))
    def contrasts(self,d):
        if not self.valid or not self.sealed or self.frames is None:raise ValueError("actual retained complete source or independent same packet")
        return tuple(f.contrast(d,self.L)for f in self.frames)

@dataclass(frozen=True)
class RatePoint:
    rate:F
    raw:tuple
    derivative:tuple # natural gradient integer directed grid
    upper:int

def neighbors(x,D):
    """Exact closed interval rational neighbors with denominator ≤D,
    no forced exclusion of 1 (base other-branch reserve remains)."""
    x=F(x)
    if not 0<=x<=1 or not nat(D)or not D:raise ValueError("actual physical denominator cap")
    if x.denominator<=D:return(x,)
    a,b,c,d=0,1,1,0;n,m=x.numerator,x.denominator
    while m:
        q=n//m;z=b+q*d
        if z>D:break
        a,b,c,d=c,d,a+q*c,z;n,m=m,n-q*m
    k=(D-b)//d
    return tuple(sorted({F(a+k*c,b+k*d),F(c,d)}))

class RatePanel:
    """One complete actual shift contrast tape. Concave all theta
    upper; finite actual physical small integer rates chosen by
    directed derivative bracket and actual width plateaus, not grid."""
    def __init__(self,L,bits,contrasts,expected,source_token,old_token,*,limbs=None,owner_certified=False):
        if owner_certified is not True or not nat(bits)or not nat(expected)or source_token is None or old_token is None:raise ValueError("actual complete source shift/old tokens")
        self.O=L;self.L=SharedLimits(L,limbs);self.H=Arena(L);self.bits=bits;self.S=1<<bits;self.source=source_token;self.old=old_token;self.X=[];self.points={};self.valid=False
        try:
            for a,b in contrasts:
                a,b=F(a),F(b)
                if len(self.X)>=expected or not -1<=a<=b:raise ValueError("actual directed old reserve relative shift endpoints")
                self.L.check(a);self.L.check(b);self.H.add(2);self.X.append((a,b))
            if len(self.X)!=expected:raise ValueError("actual complete source contrast extent")
            self.endpoint_resolved=all(a>-1 for a,b in self.X);self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.X.clear();self.points.clear();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def point(self,t):
        if not self.valid:raise ValueError("actual complete shift contrast panel")
        t=F(t)
        if not 0<=t<=1:raise ValueError("actual proper old/transport mixture rate")
        if t==1 and not self.endpoint_resolved:raise Refused("actual positive reserve lower unresolved at full transport")
        q=self.points.get(t)
        if q is not None:return q
        L=self.L;S=self.S;lo=hi=a=b=0
        for d,e in self.X:
            self.O.charge();x=L.add(F(1),L.mul(t,d));y=L.add(F(1),L.mul(t,e))
            lo+=ticks(x,self.bits)[0];hi+=ticks(y,self.bits)[1]
            a+=floor(L.mul(S,L.div(d,x)));b+=ceil(L.mul(S,L.div(e,y)))
        gap=max(F(0),(1-t)*b,-t*a);U=hi+ceil(F(3,2)*gap);R=RatePoint(t,(lo,hi),(a,b),U);self.H.add(5);self.points[t]=R;return R
    def fit(self,caps,fee,min_fee,*,owner_certified=False):
        """caps actual physically admitted denominator-width bounds;
        fee(rate) actual complete incremental CP/state bits. Continuous
        upper and finite paid witness separate, not global paid
        rational optimum. Stop proposal refinement at one physical
        byte of raw tangent gap or actual denominator resolution."""
        if not self.valid or owner_certified is not True or not callable(fee)or type(min_fee)is not int or min_fee<0:raise ValueError("actual physical rate tariff")
        C=tuple(sorted(set(caps)))
        if not C or any(not nat(x)or not x for x in C):raise ValueError("actual nonempty physical rate denominator caps")
        l,h=F(0),F(1);a=self.point(l);b=self.point(h)if self.endpoint_resolved else None;R={l,h}if self.endpoint_resolved else{l}
        if a.derivative[1]<=0:h=l
        elif b is not None and b.derivative[0]>=0:l=h
        while h-l>F(1,C[-1]):
            self.O.charge();U=min(p.upper for p in self.points.values());best=max(p.raw[0]for p in self.points.values())
            if U-best<=8*self.S:break
            m=(l+h)/2;q=self.point(m)
            if q.derivative[0]>0:l=m
            elif q.derivative[1]<0:h=m
            else:break # directed uncertainty, no false root claim
        for D in C:
            self.O.charge()
            for x in (l,(l+h)/2,h):R.update(neighbors(x,D))
        out=[]
        for t in R:
            if t==1 and not self.endpoint_resolved:continue
            q=self.point(t);b=fee(t)
            if b is None:continue
            if type(b)is not int:raise ValueError("actual physical candidate fee bits")
            out.append(dict(point=q,fee=b,paid=(q.raw[0]-b*self.S,q.raw[1]-b*self.S)))
        U=min(p.upper for p in self.points.values())
        return dict(best=max(out,key=lambda x:x['paid'][0],default=None),offers=tuple(out),raw_upper=U,active_paid_upper=U-min_fee*self.S,bracket=(l,h),endpoint_resolved=self.endpoint_resolved,scope="same actual fixed shift, all shared rates U; finite physical offers only")

@dataclass(frozen=True)
class OffsetCode:
    old:bytes # actual complete accepted uniform-copy checkpoint
    provider:bytes # actual portable causal origin posterior provider
    offset:int
    rate:F
    def __post_init__(self):
        if type(self.old)is not bytes or not self.old or type(self.provider)is not bytes or type(self.offset)is not int or not 0<=F(self.rate)<=1:raise ValueError("actual physical relative origin wrapper")
        object.__setattr__(self,"rate",F(self.rate))
        if self.rate and not self.provider:raise ValueError("actual paid causal origin provider")
    def wire(self):
        if not self.rate:return self.old
        d=2*self.offset if self.offset>=0 else -2*self.offset-1
        return b'RPO1'+blob(self.old)+blob(self.provider)+u(d)+u(self.rate.numerator)+u(self.rate.denominator)
    @classmethod
    def read(cls,w,verify,*,owner_certified=False):
        if owner_certified is not True or not callable(verify):raise ValueError("actual full old/provider decode certificate")
        R=Reader(w)
        if R.raw(4)!=b'RPO1':raise ValueError("actual active relative pointer wrapper")
        old,p,d=R.blob(),R.blob(),R.uint();x=d//2 if not d&1 else -(d//2)-1;M=cls(old,p,x,F(R.uint(),R.uint()))
        if not M.rate or verify(old,p)is not True:raise ValueError("actual proper old plus causal origin provider")
        finish(R,M.wire());return M

@dataclass(frozen=True)
class StartLaw:
    uniform:F # total uniform-start mixture coefficient
    extra:tuple # actual shifted start IDs (field,pos,positive mass)
    total:int
    def __post_init__(self):
        if not 0<=self.uniform<=1 or not nat(self.total)or not self.total or type(self.extra)is not tuple or any(not nat(f)or not nat(j)or not 0<p<=1 for f,j,p in self.extra)or tuple((f,j)for f,j,p in self.extra)!=tuple(sorted({(f,j)for f,j,p in self.extra}))or self.uniform+sum(p for f,j,p in self.extra)!=1:raise ValueError("actual normalized raw start mixture")

def starts(fields,anchors,d,t):
    """Exact runtime *prior* start law, no target inspections.
    fields actual bytes, anchors exact normalized causal posterior
    (empty -> uniform), d shared proper operation, t physical rate."""
    if type(fields)is not tuple or not fields or any(type(w)is not bytes for w in fields)or type(anchors)is not tuple or type(d)is not int or not 0<=F(t)<=1:raise ValueError("actual prior raw fields/origin posterior")
    t=F(t);N=sum(len(w)+1 for w in fields);k=F(0);C={}
    for f,j,p in anchors:
        p=F(p)
        if not nat(f)or f>=len(fields)or not nat(j)or j>len(fields[f])or p<=0:raise ValueError("actual positive origin posterior state")
        k+=p;s=j+d
        if t and 0<=s<=len(fields[f]):C[f,s]=C.get((f,s),F(0))+t*p
    if anchors and k!=1:raise ValueError("actual normalized nonzero origin posterior")
    return StartLaw(1-sum(C.values(),F(0)),tuple((f,j,p)for(f,j),p in sorted(C.items())),N)

def copy_target(fields,w,h,S):
    """Exact arbitrary observed raw stopped field probability under
    actual prior StartLaw. Overlapping identical substrings add
    occurrence mass; no offset labels. All finite words normalized
    because every start has geometric hazard and forced field end."""
    h=F(h)
    if type(fields)is not tuple or not fields or any(type(x)is not bytes for x in fields)or type(w)is not bytes or not 0<h<1 or not isinstance(S,StartLaw)or S.total!=sum(len(x)+1 for x in fields):raise ValueError("actual full prior raw stopped-copy law")
    n=len(w);a=b=0
    for x in fields:
        if not n:a+=len(x);b+=1;continue
        k=x.find(w)
        while k>=0:
            if k+n==len(x):b+=1
            else:a+=1
            k=x.find(w,k+1)
    z=S.uniform*(h*a+b)/S.total
    for f,j,p in S.extra:
        if f>=len(fields)or j>len(fields[f]):raise ValueError("actual valid transported prior start")
        x=fields[f]
        if j+n<=len(x)and x[j:j+n]==w:z+=p*(1 if j+n==len(x)else h)
    return (1-h)**n*z

