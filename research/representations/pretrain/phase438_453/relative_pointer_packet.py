"""Integer RPT1 pointer source adapter. Private owner packet only.

Header: format RPT1, bits B, frames N, hazard [num,den],
alpha [num,den], optional anchor_fields actual detached domain.
Frame: lengths, target_len, hits [[field,start]], anchors
[[field,pos,lo_int,hi_int]], copy_weight [lo_int,hi_int].
All probability endpoints /2^B. Optional per-frame stop_hazard
[num,den] is actual teacher-forced final raw prefix STOP rate;
common survival up to that prefix MUST be independent of copy start
(owner same raw-prefix hazard), already included in copy_weight.
Optional reserve_floor integer /2^B
or [num,den] exact lower for OLD-other-branch target posterior.
Optional frame.anchor_fields overrides header; owner must certify
detached context-only domain independent of query/target.

No raw corpus reader, offsets or test access. Root provides actual all
raw substring hits and complete causal posterior. Grid G=2^(2B)
exactly represents product of packet endpoints; valid negative mass
no extra rounding, positive per-hit profile floor/ceil. At most one
hit per fixed shift and actual anchor, so extra rounding <=A/G nats
per endpoint. Detached uniform controls use interval/affine difference
ledgers and actual source domains, no enumeration of dummy anchors.
"""
import json
from dataclasses import dataclass
from collections import defaultdict
from fractions import Fraction as F
from math import ceil
from time import monotonic

def nat(x):return type(x)is int and x>=0
def up(a,b):return -(-a//b)
class Refusal(RuntimeError):pass
class Budget:
    """Named source work/records/limbs + actual owner deadline;
    not a whole-process RSS limit."""
    def __init__(self,work,cells,bits,seconds):
        if any(not nat(x)or not x for x in(work,cells,bits))or not seconds>0:raise ValueError("actual physical source resource caps")
        self.work=work;self.cells=cells;self.bits=bits;self.end=monotonic()+seconds;self.used=self.live=self.peak=0
    def charge(self,n=1):
        if not nat(n)or self.used+n>self.work or monotonic()>self.end:raise Refusal("actual named source work/time cap")
        self.used+=n
    def take(self,n):
        if not nat(n)or self.live+n>self.cells:raise Refusal("actual named source record cap")
        self.live+=n;self.peak=max(self.peak,self.live)
    def release(self,n):
        if not nat(n)or n>self.live:raise AssertionError("actual named source extent")
        self.live-=n
    def check(self,*X):
        if any(type(x)is not int or x.bit_length()>self.bits for x in X):raise Refusal("actual source integer limb cap")
    def receipt(self):return dict(work=self.used,peak_named_cells=self.peak,live=self.live)

@dataclass(frozen=True)
class Row:
    lengths:tuple
    target_len:int
    anchors:tuple
    hits:tuple
    w:tuple
    reserve:F
    domain:object
    starts:int
    hit_num:int
    by_field:object

class Packet:
    def __init__(self,path,*,owner_certified=False):
        if owner_certified is not True:raise ValueError("actual authenticated private TRAIN pointer packet")
        self.path=path
        with open(path,'r',encoding='utf8')as f:self.header=json.loads(next(f))
        H=self.header
        if H.get('format')!='RPT1'or not nat(H.get('frames'))or not nat(H.get('bits')):raise ValueError("actual RPT1 header")
        self.frames=H['frames'];self.bits=H['bits'];self.S=1<<self.bits;self.G=self.S*self.S;self.h=F(*H['hazard']);self.alpha=F(*H['alpha'])
        if not 0<self.h<1 or not 0<=self.alpha<1:raise ValueError("actual proper stopped copy and strict old reserve")
        self.domain=H.get('anchor_fields')
    def _row(self,x):
        S=self.S;L=tuple(x['lengths']);n=x['target_len']
        if any(not nat(v)for v in L)or not nat(n):raise ValueError("actual prior complete field lengths")
        a,b=x['copy_weight']
        if not nat(a)or not nat(b)or not a<=b or a>S:raise ValueError("actual copy branch posterior endpoints")
        b=min(b,S);r=x.get('reserve_floor')
        if r is None:r=F(S-b,S)
        elif type(r)is int:r=F(r,S)
        else:r=F(*r)
        if not 0<=r<=1 or F(a,S)+r>1:raise ValueError("actual verified old target posterior lower")
        r=max(r,F(S-b,S))
        # Upper copy weight can be tightened with the same actual
        # verified reserve lower (outward ceil on owner grid).
        b=min(b,ceil((1-r)*S))
        A={};H=set()
        def valid(f,j):return nat(f)and f<len(L)and nat(j)and j<=L[f]
        for f,j,l,h in x['anchors']:
            if not valid(f,j)or not nat(l)or not nat(h)or l>h or l>S:raise ValueError("actual prior origin endpoint")
            if h:
                p,q=A.get((f,j),(0,0));A[f,j]=(p+l,min(S,q+h))
        if A and not sum(l for l,h in A.values())<=S<=sum(h for l,h in A.values()):raise ValueError("actual normalized conditional-nonzero origin posterior")
        for f,j in x['hits']:
            if not valid(f,j)or j+n>L[f]or (f,j)in H:raise ValueError("actual distinct complete raw hit starts")
            H.add((f,j))
        if not H and b:raise ValueError("actual no uniform copy target support")
        m=sum(j+n==L[f]for f,j in H);h=F(*x['stop_hazard'])if 'stop_hazard'in x else self.h
        if not 0<=h<=1:raise ValueError("actual teacher-forced final-prefix STOP hazard")
        T=h.numerator*(len(H)-m)+h.denominator*m
        if not T and b:raise ValueError("zero actual geometric copy target support")
        N=sum(z+1 for z in L);K=defaultdict(list)
        for f,j in sorted(H):
            z=N*(h.denominator if j+n==L[f]else h.numerator)
            if z:K[f].append((j,z))
        V=x.get('anchor_fields',self.domain)
        if V is not None:
            V=tuple(V)
            if tuple(sorted(set(V)))!=V or any(not nat(f)or f>=len(L)for f in V):raise ValueError("actual fixed causal detached anchor domain")
        return Row(L,n,tuple((f,j,l,h)for(f,j),(l,h)in sorted(A.items())),tuple(sorted(H)),(a,b),r,V,N,T,{f:tuple(v)for f,v in K.items()})
    def rows(self,B):
        B.check(self.S,self.G)
        with open(self.path,'r',encoding='utf8')as f:
            if json.loads(next(f))!=self.header:raise ValueError("actual immutable packet header")
            i=0
            for s in f:
                if not s.strip():raise ValueError("actual exact RPT1 extent, no missing rows")
                B.charge(1+len(s));x=self._row(json.loads(s))
                if i>=self.frames:raise ValueError("actual complete RPT1 frame extent")
                i+=1;yield x
            if i!=self.frames:raise ValueError("actual complete RPT1 frame extent")

class Diff:
    """Actual additive endpoint records. Remove the SAME rounded
    endpoint values, not interval subtraction of unrelated terms."""
    def __init__(self,B,width):self.B=B;self.width=width;self.D={}
    def add(self,k,V):
        if len(V)!=self.width:raise ValueError("actual endpoint record")
        self.B.charge()
        if k not in self.D:self.B.take(1+self.width);self.D[k]=tuple(V)
        else:self.D[k]=tuple(x+y for x,y in zip(self.D[k],V))
        self.B.check(*self.D[k])
    def interval(self,l,h,V):
        if l<=h:self.add(l,V);self.add(h+1,tuple(-x for x in V))
    def close(self):self.B.release((1+self.width)*len(self.D));self.D.clear()

@dataclass(frozen=True)
class Direction:
    offset:int
    derivative:tuple
    all_rate_upper:int
    hit_pairs:int
def direction(d,a,b,h):return Direction(d,(a,b),up(3*max(b,0),2),h)

class DetachedAtlas:
    """Exact actual uniform context-start control. Positive hit
    preimage is a constant interval; valid mass triangular affine."""
    def __init__(self,B,S):self.B=B;self.S=S;self.P=Diff(B,3);self.N=Diff(B,4);self.lo=None;self.hi=None;self.frames=0
    def close(self):self.P.close();self.N.close()
    def add(self,r):
        if r.domain is None:raise ValueError("actual owner detached domain required")
        N=sum(r.lengths[f]+1 for f in r.domain);a,b=r.w
        self.frames+=1
        if not N or not b or not r.hit_num:return
        S=self.S
        for f in r.domain:
            n=r.lengths[f];x=a*S//N;y=up(b*S,N);self.B.check(x,y)
            # value at d = (n+1+d)*x within [-n,0],
            # (n+1-d)*x within [1,n]; same-side endpoint removal.
            self.N.interval(-n,0,(x,(n+1)*x,y,(n+1)*y))
            self.N.interval(1,n,(-x,(n+1)*x,-y,(n+1)*y))
            for j,m in r.by_field.get(f,()):
                self.B.charge();l=j-n;h=j;D=N*r.hit_num
                x=a*S*m//D;y=up(b*S*m,D);self.B.check(x,y)
                self.P.interval(l,h,(x,y,1));self.lo=l if self.lo is None else min(self.lo,l);self.hi=h if self.hi is None else max(self.hi,h)
    def directions(self):
        if self.lo is None:return()
        K=iter(sorted(self.P.D.items()));J=iter(sorted(self.N.D.items()));p=next(K,None);q=next(J,None);a=b=c=d=e=f=h=0;R=[]
        for i in range(self.lo,self.hi+1):
            self.B.charge()
            while p is not None and p[0]<=i:
                x,y,z=p[1];a+=x;b+=y;h+=z;p=next(K,None)
            while q is not None and q[0]<=i:
                x,y,z,w=q[1];c+=x;d+=y;e+=z;f+=w;q=next(J,None)
            if h:
                l=c*i+d;u=e*i+f
                if not 0<=l<=u or not 0<=a<=b:raise AssertionError("actual directed uniform context exposure")
                R.append(direction(i,a-u,b-l,h))
        return tuple(R)

def acquire(P,B,*,detached=True,owner_certified=False):
    """One complete integer packet pass. All actual positive shift
    differences and all misses. If d has no hit witness, cannot
    improve current uniform mixture for any theta; if derivative
    upper<=0, concavity strictly excludes positive raw gain. Physical
    active fee can also prune using all_rate_upper/G."""
    if owner_certified is not True or not isinstance(P,Packet)or type(detached)is not bool:raise ValueError("actual source owner scope")
    D=Diff(B,2);H=Diff(B,3);A=DetachedAtlas(B,P.S)if detached else None;C=DetachedAtlas(B,P.S)if detached else None;n=anchors=active=hits=0
    try:
        for r in P.rows(B):
            n+=1;anchors+=len(r.anchors);active+=bool(r.anchors);hits+=len(r.hits)
            if detached:
                A.add(r)
                if r.anchors:C.add(r)
            a,b=r.w
            if not r.anchors or not b or not r.hit_num:continue
            for f,j,l,h in r.anchors:
                B.charge();x=a*l;y=b*h;B.check(x,y);D.interval(-j,r.lengths[f]-j,(x,y))
                Q={}
                for k,m in r.by_field.get(f,()):
                    B.charge()
                    v=Q.get(m)
                    if v is None:
                        B.check(x*m,y*m);v=(x*m//r.hit_num,up(y*m,r.hit_num));Q[m]=v
                    H.add(k-j,(*v,1))
        J=iter(sorted(D.D.items()));z=next(J,None);a=b=0;R=[]
        for d,(x,y,h)in sorted(H.D.items()):
            B.charge()
            while z is not None and z[0]<=d:
                p,q=z[1];a+=p;b+=q;z=next(J,None)
            if not 0<=a<=b:raise AssertionError("actual directed anchored valid mass")
            R.append(direction(d,x-b,y-a,h))
        Z=dict(linked=tuple(R))
        if detached:Z.update(detached=A.directions(),detached_active=C.directions())
        return dict(grid=P.G,bits=2*P.bits,frames=n,anchors=anchors,active_frames=active,raw_hits=hits,complete=True,rounding_per_endpoint_nats=F(anchors,P.G),directions=Z,scope="actual witnessed all shifts; same fixed source hazard/copy rate, all theta tangent upper")
    finally:
        D.close();H.close()
        if detached:A.close();C.close()

def contrasts(P,B,offset,mode,*,owner_certified=False):
    """One exact complete selected source shift. Returned endpoints
    d_i where actual Q/P=1+theta*d_i. No full raw or old replay.
    mode linked, detached (always actual context prior), detached_active
    (matched no-query prior conditional on same anchor availability)."""
    if owner_certified is not True or not isinstance(P,Packet)or type(offset)is not int or mode not in("linked","detached","detached_active"):raise ValueError("actual selected causal offset and control")
    S=P.S
    for r in P.rows(B):
        a,b=r.w
        if not b or not r.hit_num or mode in("linked","detached_active")and not r.anchors:yield F(0),F(0);continue
        if mode=="linked":
            vl=vh=hl=hh=0;J={(f,j):m for f,U in r.by_field.items()for j,m in U}
            for f,j,l,h in r.anchors:
                B.charge();s=j+offset
                if 0<=s<=r.lengths[f]:
                    vl+=l;vh+=h;m=J.get((f,s),0);hl+=l*m;hh+=h*m
            v=(F(vl,S),F(min(S,vh),S));H=(F(hl,S*r.hit_num),F(hh,S*r.hit_num))
        else:
            if r.domain is None:raise ValueError("actual fixed context domain")
            N=sum(r.lengths[f]+1 for f in r.domain)
            if not N:yield F(0),F(0);continue
            k=sum(max(0,r.lengths[f]+1-abs(offset))for f in r.domain);m=0
            for f in r.domain:
                for j,z in r.by_field.get(f,()):
                    B.charge()
                    if 0<=j-offset<=r.lengths[f]:m+=z
            v=(F(k,N),)*2;H=(F(m,N*r.hit_num),)*2
        l=H[0]-v[1];h=H[1]-v[0];Q=tuple(x*F(y,S)for x in(l,h)for y in(a,b))
        yield max(min(Q),-F(b,S),r.reserve-1),max(Q)

def fit(P,B,offset,mode,logbits,caps,fee,min_fee,source_token,old_token,*,owner_certified=False):
    """Reuse exact shared-rate directed source learner; actual CP/state
    fee callback owner materializes. No arithmetic on hidden target."""
    if owner_certified is not True:raise ValueError("actual complete source/physical code binding")
    from relative_pointer_training import RatePanel
    with RatePanel(B,logbits,contrasts(P,B,offset,mode,owner_certified=True),P.frames,source_token,old_token,owner_certified=True)as R:
        return R.fit(caps,fee,min_fee,owner_certified=True)

def summary(X):
    def rows(R):
        return [dict(offset=x.offset,derivative=x.derivative,all_rate_upper=x.all_rate_upper,hit_pairs=x.hit_pairs)for x in R if x.derivative[1]>0]
    V={}
    for k,R in X["directions"].items():
        V[k]=dict(witnesses=len(R),positive_lower=sum(x.derivative[0]>0 for x in R),open_upper=sum(x.derivative[1]>0 for x in R),all_rate_upper=max((x.all_rate_upper for x in R),default=0),offers=rows(R))
    return {**{k:(str(v)if isinstance(v,F)else v)for k,v in X.items()if k!="directions"},"controls":V}

