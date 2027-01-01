"""Compact exact directed two-query-anchor / raw interval source scan.

Actual packet per source frame (owner private, no raw loader):
 length n: context physical raw bytes; boundaries 0..n.
 events T: actual observed query event IDs 0..T-1.
 anchors: sorted unique (pos,t,lo,hi), pos<n, positive QFC
          copy-origin submass directed /2^bits for actual query event.
 starts: n+1 directed /2^bits actual old raw start subprobabilities
         for this context (all-field normalization already included).
 hazards: n exact fractions, old nonempty-prefix STOP at boundary k<n.
          Starting cut h0=0; terminal n forced, even empty at n.
 end_weights: optional tuple bool n+1, actual fixed end predicate;
          STOP extraction multiplied by mask, surveillance/CONT unchanged.
 context_Z: optional independent actual same masked context mass grid.
 hits: sorted distinct (start,end,lo,hi), actual complete CONTEXT raw
       target path mass under same old start/STOP law /2^bits.
 All actual target misses excluded only from H, Z covers ALL spans.

Pair = two distinct query events and distinct physical positions
k<k'. Linked t<u; reverse t>u; symmetric no-order distinct sums both.
Zone per physical anchor: B if k<start, I if start<=k<end, A otherwise.
Six physically ordered zone pairs BB,BI,BA,II,IA,AA. Before/inside/
after scan with anchor channels none, first(zone,t), second(zonepair);
at each boundary split actual start/end BEFORE anchor choice.
First-selection at k happens AFTER second-selection calculations,
so distinct physical positions. Positive prefix/suffix scan for
strict query order, no subtractive endpoint cancellation.

Complete Z in O(n*T + actual anchor* T), H from actual sparse hit
intervals via same anchor-only zone scan × actual full path mass.
No all-span enumeration or arbitrary pair/offset sweep. Positive
dyadic lower/upper, integer products explicitly checked 128-bit and
endpoints 64-bit; no unverified wrap. Python reference, native route
can use same ABI. Internal grid may refine packet grid exactly.
No user data or held-out by helper; root actual run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from relative_pointer_packet import Budget,Refusal,nat
from math import ceil

PAIRS=((0,0),(0,1),(0,2),(1,1),(1,2),(2,2))
ZERO=(0,0)
MAX64=(1<<64)-1
MAX128=(1<<128)-1

def ceildiv(a,b):return a//b+bool(a%b)

class Grid:
    def __init__(self,B,bits,grid_bits):
        if not isinstance(B,Budget)or not nat(bits)or not nat(grid_bits)or not bits<=grid_bits<=63:raise ValueError("actual admitted dyadic packet/internal precision")
        self.B=B;self.S=1<<grid_bits;self.shift=grid_bits-bits
    def check(self,a,b):
        if not 0<=a<=b<=MAX64:raise Refusal("actual positive uint64 directed endpoint overflow")
        return a,b
    def input(self,a,b):
        if not nat(a)or not nat(b)or not 0<=a<=b<=self.S>>self.shift:raise ValueError("actual directed input probability grid")
        return self.check(a<<self.shift,b<<self.shift)
    def add(self,a,b):
        return self.check(a[0]+b[0],a[1]+b[1])
    def mul(self,a,b):
        if not a[1]or not b[1]:return ZERO
        x=a[0]*b[0];y=a[1]*b[1]
        if y>MAX128:raise Refusal("actual checked uint128 product")
        return self.check(x//self.S,ceildiv(y,self.S))
    def rate(self,a,p,q):
        if not a[1]or not p:return ZERO
        if p==q:return a
        x=a[0]*p;y=a[1]*p
        if y>MAX128:raise Refusal("actual checked uint128 hazard product")
        return self.check(x//q,ceildiv(y,q))
    def sum(self,V):
        z=ZERO
        for a in V:z=self.add(z,a)
        return z

@dataclass(frozen=True)
class Stats:
    prior:tuple
    Z:tuple # six directed positive integer denominators
    H:tuple # six observed raw target numerators
    def ratios(self,S,fallback):
        """Proper six zone-conditioned expert target probability
        boxes. Exact zero upper uses fallback; zero lower with positive
        upper returns [0,1], not a false fallback or resolved point."""
        O=[];F0=tuple(map(F,fallback))
        if len(F0)!=2 or not 0<=F0[0]<=F0[1]<=1:raise ValueError("actual proper same old raw fallback")
        for z,h in zip(self.Z,self.H):
            if not z[1]:
                if h[1]:raise ValueError("actual target subset zero denominator")
                O.append(F0);continue
            if not z[0]:O.append((F(0),F(1)));continue # positive support/lower unresolved, never silently fallback
            a,b=F(h[0],z[1]),min(F(1),F(h[1],z[0]))
            if a>b:raise ValueError("actual normalized raw target subset")
            O.append((a,b))
        return tuple(O)

class Scan:
    def __init__(self,T,G):
        self.T=T;self.G=G;self.q=1+3*T+12;self.link=1+3*T;self.reverse=self.link+6;self.pair={z:i for i,z in enumerate(PAIRS)}
    def empty(self):
        V=[ZERO]*self.q;V[0]=(self.G.S,self.G.S);return V
    def select(self,V,z,marks):
        """Skip current physical position or choose exactly one
        actual query event origin. OLD first arrays for second;
        prefix/suffix actual query t order, then first update."""
        if not marks:return
        G=self.G;T=self.T;G.B.charge((z+1)*(2*T+2*len(marks))+len(marks))
        for a in range(z+1):
            i=1+a*T;j=self.pair[a,z];p=0;v=ZERO
            x=V[self.link+j]
            for t,w in marks:
                while p<t:v=G.add(v,V[i+p]);p+=1
                x=G.add(x,G.mul(v,w))
            V[self.link+j]=x
            p=T-1;v=ZERO;x=V[self.reverse+j]
            for t,w in reversed(marks):
                while p>t:v=G.add(v,V[i+p]);p-=1
                x=G.add(x,G.mul(v,w))
            V[self.reverse+j]=x
        i=1+z*T;a=V[0]
        for t,w in marks:V[i+t]=G.add(V[i+t],G.mul(a,w))
    def pair_only(self,positions,start,end):
        V=self.empty()
        for k,P in positions:
            self.G.B.charge();self.select(V,0 if k<start else 1 if k<end else 2,P)
        return tuple(V[self.link:self.reverse]),tuple(V[self.reverse:])
    def spans(self,n,starts,hazards,positions,end_weights):
        """Complete context span normalizer, scalar inherited raw
        STOP depth1 law with h0=0. I is used/positive-length at
        current boundary. Fresh starts at k<n must continue one
        byte. All old used and newly injected paths at k=n end."""
        G=self.G;q=self.q;P=dict(positions);B=self.empty();I=[ZERO]*q;A=[ZERO]*q
        for k in range(n):
            G.B.charge(3*q);h=hazards[k];p,d=h.numerator,h.denominator
            # End before physical anchor at k; continued old & fresh
            # starts both have zone I. Before-start B retained.
            for j in range(q):
                v=I[j]
                if end_weights[k]:A[j]=G.add(A[j],G.rate(v,p,d))
                I[j]=G.add(G.rate(v,d-p,d),G.mul(B[j],starts[k]))
            marks=P.get(k)
            if marks:
                self.select(B,0,marks);self.select(I,1,marks);self.select(A,2,marks)
        # terminal boundary no eligible anchor pos=n, forced stop
        G.B.charge(q)
        if end_weights[n]:
            for j in range(q):A[j]=G.add(A[j],G.add(I[j],G.mul(B[j],starts[n])))
        return tuple(A[self.link:self.reverse]),tuple(A[self.reverse:])

def base_span(starts,hazards,end_weights,G):
    """Independent scalar masked complete context interval mass.
    Start predicate already in starts. End mask suppresses extraction
    only, NEVER changes actual old hazard continuation. Terminal mask
    may remove forced ending mass from this unnormalized component."""
    I=A=ZERO;n=len(hazards)
    for k,h in enumerate(hazards):
        G.B.charge();p,q=h.numerator,h.denominator
        if end_weights[k]:A=G.add(A,G.rate(I,p,q))
        I=G.add(G.rate(I,q-p,q),starts[k])
    if end_weights[n]:A=G.add(A,G.add(I,starts[n]))
    return A

def overlap(A,B):return max(A[0],B[0])<=min(A[1],B[1])

def profile(packet,bits,B,*,grid_bits=None,native=None,owner_certified=False):
    """Actual complete one-frame source packet; output link/reverse/
    symmetric zone Z,H boxes and pair prior, exact no-pair states.
    Owner actual packet source/old law binding external; no file read."""
    if owner_certified is not True or not isinstance(packet,dict):raise ValueError("actual complete private QFC/raw source receipt")
    n=packet["length"];T=packet["events"];A=packet["anchors"];S=packet["starts"];H=packet["hazards"];X=packet["hits"]
    if not nat(n)or not nat(T)or type(A)is not tuple or type(S)is not tuple or len(S)!=n+1 or type(H)is not tuple or len(H)!=n or type(X)is not tuple:raise ValueError("actual complete source extents")
    E=packet.get('end_weights',(True,)*(n+1))
    if type(E)is not tuple or len(E)!=n+1 or any(type(x)is not bool for x in E):raise ValueError('actual complete fixed end predicate')
    G=Grid(B,bits,bits if grid_bits is None else grid_bits);C=Scan(T,G)
    cells=8*(n+1)+4*len(A)+4*len(X)+8*C.q;B.take(cells)
    try:
        starts=tuple(G.input(l,h)for l,h in S);startZ=G.sum(starts)
        if startZ[0]>G.S:raise ValueError("actual context start SUBprobability")
        hazards=tuple(map(F,H))
        if any(not 0<=h<=1 or h.numerator>MAX64 or h.denominator>MAX64 for h in hazards):raise ValueError("actual proper nonempty-prefix STOP rate")
        baseZ=base_span(starts,hazards,E,G)
        if all(E):
            if not overlap(baseZ,startZ):raise ValueError("actual all-end proper start normalization")
            baseZ=max(baseZ[0],startZ[0]),min(baseZ[1],startZ[1])
        if "context_Z" in packet:
            Q=G.input(*packet["context_Z"])
            if not overlap(baseZ,Q):raise ValueError("actual independent masked context normalizer parity")
            baseZ=max(baseZ[0],Q[0]),min(baseZ[1],Q[1])
        D={};prev=None
        for k,t,l,h in A:
            B.charge()
            if not nat(k)or k>=n or not nat(t)or t>=T or prev is not None and(k,t)<=prev:raise ValueError("actual sorted distinct physical position/query event origin")
            prev=k,t;w=G.input(l,h)
            if not w[1]:raise ValueError("actual positive copy-origin support")
            D.setdefault(k,[]).append((t,w))
        P=tuple((k,tuple(v))for k,v in D.items())
        if tuple(k for k,v in P)!=tuple(sorted(k for k,v in P)):raise AssertionError("actual chronological source positions")
        hits=[];prev=None;length=None
        for s,e,l,h in X:
            B.charge()
            if not nat(s)or not nat(e)or not s<=e<=n or prev is not None and(s,e)<=prev or length is not None and e-s!=length:raise ValueError("actual complete distinct matched raw target intervals")
            prev=s,e;length=e-s;w=G.input(l,h)
            # Input old raw path masses can already be masked or not;
            # actual complete start/end predicates applied once here.
            if starts[s][1] and E[e]:hits.append((s,e,w))
        baseH=G.sum(w for s,e,w in hits)
        if baseH[0]>baseZ[1]:raise ValueError("actual context target subset of all raw spans")
        if native is not None and all(E):
            lp,rp,ZL,ZR,HL,HR=native.run(n,T,G.S,starts,hazards,P,tuple(hits),B)
        else:
            p,r=C.pair_only(P,n,n);lp=G.sum(p);rp=G.sum(r)
            # Exact inactive pair case needs no whole span scan.
            if not lp[1]and not rp[1]:ZL=ZR=HL=HR=(ZERO,)*6
            else:
                ZL,ZR=C.spans(n,starts,hazards,P,E);L=[ZERO]*6;R=[ZERO]*6
                for s,e,w in hits:
                    B.charge();a,b=C.pair_only(P,s,e)
                    for j in range(6):L[j]=G.add(L[j],G.mul(w,a[j]));R[j]=G.add(R[j],G.mul(w,b[j]))
                HL,HR=tuple(L),tuple(R)
        # Independent normalization parity: pair prior independent
        # of chosen span; all six zone labels partition all pairs.
        for z,h,p in((ZL,HL,lp),(ZR,HR,rp)):
            if not overlap(G.sum(z),G.mul(baseZ,p))or not overlap(G.sum(h),G.mul(baseH,p))or any(y[0]>x[1]for x,y in zip(z,h)):raise ValueError("actual full ordered pair source coverage/parity")
        def row(p,z,h):return Stats(p,z,tuple((y[0],min(y[1],x[1]))for x,y in zip(z,h)))
        link=row(lp,ZL,HL);reverse=row(rp,ZR,HR);sym=row(G.add(lp,rp),tuple(G.add(a,b)for a,b in zip(ZL,ZR)),tuple(G.add(a,b)for a,b in zip(HL,HR)))
        return dict(grid=G.S,linked=link,reverse=reverse,symmetric=sym,baseZ=baseZ,baseH=baseH,pair_active=(bool(lp[1]),bool(rp[1])),pair_resolved=(bool(lp[0]),bool(rp[0])),events=T,anchors=len(A),hits=len(X),masked_hits=len(hits),states=C.q,end_masked=not all(E))
    finally:B.release(cells)

