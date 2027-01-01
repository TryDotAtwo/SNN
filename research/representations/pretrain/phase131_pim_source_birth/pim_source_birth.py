"""Source-ready endogenous proper instrument births from actual relative
moment evidence and a shared bound OLD DGR target ledger.

No source/test access when imported. Actual private preflight receipt
binds raw/FIT framing and underlying DGR, prior corrected moments are
proposals only (not likelihood under today's strongest DGR). Construct
rational complete classically diagonal Kraus maps, then actual cold
unrounded PSD moments from one sparse neutral run pass over packed R32.
New semantic update IS the emitted effect's subsequent conditional
operator, not a standalone fitted output head or fixed state trace.
Full rounded PIM decoded source score belongs to the trainer.
"""
from time import perf_counter
START=perf_counter()
from dataclasses import dataclass
from fractions import Fraction as F
from math import lcm,isqrt,gcd
from functools import reduce
from collections import defaultdict,Counter
from hashlib import sha256
from struct import Struct
from heapq import heappush,heappop
from time import perf_counter
import json,os
from joint_predictive_instrument import Mode,Bank,Channel,effect_equal,eye
from portable_predictive_instrument import Model,canonical_Z,shift,default_channel
from pst_memory_bridge import Gate
from predictive_state_operations import Refused

R32=Struct('<QqQq');U64=Struct('<Q')
def f(x):
    if isinstance(x,bool)or not isinstance(x,(int,F)):raise ValueError("actual rational birth")
    return F(x)
def rat(x):
    n,d=x
    if type(n)is not int or type(d)is not int or d<=0:raise ValueError("actual prior rational candidate")
    return F(n,d)
def digest(x):return sha256(x).hexdigest()
def charge(W,n=1,r=0,k="actual causal instrument birth"):
    if W is not None:W.charge(n,r,kind=k)
def mat(A):
    X=tuple(tuple(map(f,r))for r in A)
    if not X or len(X)!=len(X[0])or any(len(r)!=len(X)for r in X)or any(v<0 for r in X for v in r):raise ValueError("actual nonnegative relative action")
    return X
def column(A,j):return sum(r[j]for r in A)
def transpose(A):return tuple(zip(*A))
def colnorm(A):
    n=len(A);Z=tuple(column(A,j)for j in range(n))
    if min(Z)<=0:raise ValueError("actual positive action column")
    return tuple(tuple(v/Z[j]for j,v in enumerate(r))for r in A)
def common(A):
    d=1
    for r in A:
        for x in r:d=lcm(d,x.denominator)
    return d,tuple(tuple(int(x*d)for x in r)for r in A)
def squares(m):
    """Two constructive finite exact integer sum-of-squares routes:
    decreasing greedy square and binary powers. No factoring/four
    square search, no arbitrary candidate count. Actual payload later."""
    if type(m)is not int or m<0:raise ValueError("actual integer transition mass")
    A=[];z=m
    while z:
        a=isqrt(z);A.append(a);z-=a*a
    B=[];z=m
    while z:
        p=z.bit_length()-1;a=1<<(p//2);B.extend((a,)*(1+p%2));z-=1<<p
    # named coefficient-record size proxy only; actual Mode wire is
    # compared again over exact equivalent representations.
    def price(A):return (sum(1+(2*a).bit_length() for a in A),len(A),tuple(A))
    return tuple(min((A,B),key=price))

def diagonal_coefficients(M,y,m):
    """Actual complete map certificate on the diagonal cone, not
    a presumed rank-one decomposition. Return integer output-input
    table and common scale iff each input-diagonal basis remains
    diagonal, including cancellations across actual Kraus blocks."""
    n=M.n;A=M.D.get(y,());C=[]
    for i in range(m):
        C.append(tuple(sum(B[i][j]**2 for B in A)for j in range(n)))
    for i in range(m):
        for k in range(i+1,m):
            for j in range(n):
                if sum(B[i][j]*B[k][j]for B in A):return None
    return M.scale,tuple(C)

def classical_mode(P,W=None):
    """Any actual rational classical joint emission/update bank,
    listed outcome matrices column-nonnegative with total column
    mass1. Compile as exact complete integer Kraus payload, no
    irrational sqrt. Same semantic law in both physically compared
    common-scale constructions."""
    A={y:mat(X)for y,X in P.items()}
    if not A:raise ValueError("actual nonempty classical outcome bank")
    n=len(next(iter(A.values())))
    if any(type(y)is not int or not 0<=y<256 or len(X)!=n for y,X in A.items())or any(sum(column(X,j)for X in A.values())!=1 for j in range(n)):raise ValueError("actual total stochastic outcome columns")
    C=1
    for X in A.values():
        for r in X:
            for x in r:C=lcm(C,x.denominator)
    out=[]
    # Both C and C² represent exactly the same positive map masses.
    # The canonical actual matrix code decides, not arbitrary bit cap.
    for den in dict.fromkeys((C,C*C)):
        D={}
        for y,X in A.items():
            B=[]
            for i in range(n):
                for j in range(n):
                    m=int(X[i][j]*den)
                    for a in squares(m):
                        B.append(tuple(tuple(a if (s,t)==(i,j)else 0 for t in range(n))for s in range(n)))
                        charge(W,n*n,n*n*len(B),"actual integer Kraus construction")
            if B:D[y]=tuple(B)
        Q=Mode.build(n,(),D,W)
        # Exact actual decoded diagonal coefficients (all offdiagonal
        # input dependence killed by coordinate rank-one blocks).
        for y,X in A.items():
            s,Z=diagonal_coefficients(Q,y,n)
            if tuple(tuple(F(a,s)for a in r)for r in Z)!=X:raise AssertionError("actual classical-to-Kraus identity")
        out.append(Q)
    return min(out,key=lambda M:(len(M.wire()),M.wire()))

@dataclass(frozen=True)
class Birth:
    origin:str
    bank:Bank
    overrides:tuple
    counts:tuple
    old_sha:str
    source:tuple # source identity sorted pairs
    def __post_init__(self):
        n=self.bank.dims[0]
        if len(self.bank.dims)!=1 or len(self.counts)!=n or any(type(x)is not int or x<1 for x in self.counts):raise ValueError("actual single-mode coordinate birth")
        object.__setattr__(self,"counts",canonical_Z(self.counts))
        D={}
        for (t,y),U in self.overrides:
            if t!=0 or U.mode.n!=n or U.out!=n:raise ValueError("actual neutral channel shape")
            z=diagonal_coefficients(U.mode,0,n)
            if z is None:raise ValueError("actual diagonal shadow invariant")
            den,A=z
            if any(sum(A[i][j]for i in range(n))!=den for j in range(n)):raise AssertionError("actual neutral shadow mass")
            if A!=tuple(tuple(den*int(i==j)for j in range(n))for i in range(n)):D[y]=z
        object.__setattr__(self,"shadow_coeffs",D)
    @property
    def initial(self):
        return tuple(self.counts[i]if i==j else 0 for i in range(len(self.counts))for j in range(i,len(self.counts)))
    def model(self,old,grids,gates,limits=None):
        if digest(old)!=self.old_sha:raise ValueError("actual same old birth law")
        grids=tuple(grids);gates=tuple(gates)
        if len(grids)!=1 or max(self.counts)>grids[0]+shift(len(self.counts)):
            # Do not silently change initial state and reuse cold proof.
            raise Refused("actual grid cannot represent certified initial density")
        return Model(old,self.bank,grids,gates,0,self.initial,self.overrides)
    def semantic(self):
        n=len(self.counts);D={}
        for y,A in self.bank.modes[0].outputs:
            S,T=diagonal_coefficients(self.bank.modes[0],y,n)
            D[y]=tuple(tuple(F(x,S)for x in r)for r in T)
        return D
    def dynamic_effect(self):
        # Exact full reachable diagonal model effect test. A scalar
        # effect per outcome makes this entire private state a static
        # calibration for every raw history (same gate).
        return any(len({column(A,j)for j in range(len(A))})>1 for A in self.semantic().values())

def make_birth(P,U,counts,origin,old_sha,source,W):
    n=len(counts);M=classical_mode(P,W);B=Bank((n,),(M,));A=[]
    I=eye(n)
    for y,T in sorted(U.items()):
        if T==I:continue
        C=Channel(classical_mode({0:T},W),n)
        if C!=default_channel(n,n):A.append(((0,y),C))
    return Birth(origin,B,tuple(A),tuple(counts),old_sha,source)

def from_moments(actions,T,counts,exposure,origin,old_sha,source,W):
    """Observed nonnegative relative row-action evidence. Transpose
    I+T to a column update; shadow conditional column-normalized.
    Semantic bank normalizes all ACTUAL selected outcome column
    masses jointly, with source action exposure as rate proposal.
    Unsupported bytes get zero semantic mass, old positive reserve.
    """
    A=tuple(actions);n=len(counts)
    if len(A)!=len(T)or any(exposure[c]<=0 for c in A):raise ValueError("actual action exposure")
    M={c:tuple(tuple(x+int(i==j)for j,x in enumerate(r))for i,r in enumerate(transpose(mat(K))))for c,K in zip(A,T)}
    U={c:colnorm(X)for c,X in M.items()}
    Z=tuple(sum(exposure[c]*column(X,j)for c,X in M.items())for j in range(n))
    P={c:tuple(tuple(exposure[c]*x/Z[j]for j,x in enumerate(r))for r in X)for c,X in M.items()}
    return make_birth(P,U,counts,origin,old_sha,source,W)

def births(plan_bytes,relative_bytes,old,raw,O,W=None):
    """Private previous raw witness and optional relative receipt,
    same underlying DGR/actual FIT framing. Corrected ICP1 moment
    proposal can be used even though current reference is DGR;
    it is NOT reused as current likelihood or derivative evidence.
    """
    if type(raw)is not bytes or not O or O[0]!=0 or O[-1]!=len(raw)or any(type(x)is not int for x in O)or any(a>b for a,b in zip(O,O[1:])):raise ValueError("actual immutable FIT source/framing")
    source=dict(sha256=digest(raw),bytes=len(raw),docs=len(O)-1,offsets_sha256=digest(b''.join(U64.pack(x)for x in O)))
    S=tuple(sorted(source.items()));p=json.loads(plan_bytes);h=digest(old)
    if p.get("source")!=source or p.get("old_cp_sha256")!=h or not old.startswith((b"DGR1",b"DPR1")):raise ValueError("actual prior raw witness/current DGR identity")
    if p.get("plan")is None:return ()
    V=p["witness"];A=tuple(V["actions"]);d=tuple(V["core_counts"]);Z=tuple(tuple(tuple(r)for r in X)for X in V["action_counts"])
    n=len(d)
    if n<1 or not A or len(A)!=len(Z)or len(A)!=len(set(A))or any(type(c)is not int or not 0<=c<256 for c in A)or any(type(x)is not int or x<1 for x in d)or any(len(X)!=n or any(len(r)!=n or any(type(x)is not int or x<0 for x in r)for r in X)for X in Z):raise ValueError("actual empirical moment support")
    if n==2 and len(A)==2:
        # Actual Phase128 rank2 support evidence; verify, but do not
        # require this particular witness for generic from_moments.
        masks=tuple(sum(1<<(2*i+j)for i in range(2)for j in range(2)if X[i][j])for X in Z)
        if masks!=tuple(V["action_support_masks"]):raise ValueError("actual recorded support masks")
        i,k,j=V["path"]
        if any(type(x)is not int or not 0<=x<n for x in (i,k,j)):raise ValueError("actual support path coordinates")
        p0=Z[0][i][k];p1=Z[1][k][j]
        if not p0 or not p1 or any(Z[1][i][l] and Z[0][l][j]for l in range(n))or min(*d,p0,p1)!=V["min_actual_witness_path_count"]:raise ValueError("actual ordered support witness")
    E={c:raw.count(bytes([c]))for c in A};a=p["positive_count_offer"]
    if tuple(a["actions"])!=A or tuple(a["actual_action_counts"])!=tuple(E[c]for c in A):raise ValueError("actual source action exposure")
    R=tuple(tuple(tuple(F(x,d[i])for x in row)for i,row in enumerate(X))for X in Z)
    D=[("raw-count relative action",R)]
    if relative_bytes is not None:
        Q=json.loads(relative_bytes)
        if Q.get("source")!=source or Q.get("old_cp_sha256")!=h or Q.get("corrected_cp_sha256")!=p.get("corrected_cp_sha256")or Q.get("plan_sha256")!=digest(plan_bytes):raise ValueError("actual matched prior relative receipt")
        if Q.get("complete")is True:
            if tuple(Q["actions"])!=A:raise ValueError("actual prior moment action order")
            B=tuple(tuple(tuple(rat(x)for x in r)for r in X)for X in Q["candidate_matrices"])
            H=tuple(tuple(tuple(tuple(rat(x)for x in q)for q in r)for r in X)for X in Q["relative_matrices"])
            if len(B)!=len(A)or len(H)!=len(A)or any(len(X)!=n or any(len(r)!=n for r in X)for X in (*B,*H))or any(len(q)!=2 for X in H for r in X for q in r):raise ValueError("actual relative matrix shape")
            if any(not 0<=H[k][i][j][0]<=B[k][i][j]<=H[k][i][j][1]for k in range(len(A))for i in range(n)for j in range(n)):raise ValueError("actual prior rational offer outside directed moments")
            D.append(("prior corrected relative rational action",B))
    seen=set();out=[]
    for tag,T in D:
        X=from_moments(A,T,d,E,tag,h,S,W);key=X.bank.wire(),tuple((k,U.mode.wire(),U.out)for k,U in X.overrides),X.counts
        if key not in seen:seen.add(key);out.append(X)
    return tuple(out)

class IntCap:
    """Finite nonnegative integer source-moment accumulator.
    State and probability reciprocals scaled by actual declared
    binary precision; no growing denominator products."""
    def __init__(self,bits):
        if type(bits)is not int or bits<1:raise ValueError("actual cold magnitude cap")
        self.bits=bits;self.peak=0
    def ck(self,x):
        if type(x)is not int or x<0 or x.bit_length()>self.bits:raise Refused("actual cold integer cap")
        self.peak=max(self.peak,x.bit_length());return x
    def add(self,a,b):
        self.ck(a);self.ck(b)
        if a and b and max(a.bit_length(),b.bit_length())+1>self.bits:raise Refused("actual cold sum cap")
        return self.ck(a+b)
    def mul(self,a,b):
        self.ck(a);self.ck(b)
        if not a or not b:return 0
        if a==1:return b
        if b==1:return a
        if a.bit_length()+b.bit_length()>self.bits:raise Refused("actual cold product cap")
        return self.ck(a*b)
    def pow2(self,k):
        if type(k)is not int or k<0 or k+1>self.bits:raise Refused("actual cold dyadic shift cap")
        return self.ck(1<<k)
    def sum(self,X):
        a=0
        for x in X:a=self.add(a,x)
        return a
def ceildiv(a,b):return a//b+int(bool(a%b))
def recip_scaled(m,e,bits,up,I):
    """Native positive R32 endpoint m*2^e. Directed integer
    reciprocal at scale 2^bits; no Fraction conversion per byte."""
    if type(m)is not int or m<=0 or type(e)is not int:raise Refused("actual unresolved positive R32")
    k=bits-e
    if k<0:return int(up)
    q,r=divmod(I.pow2(k),m);return I.ck(q+int(up and bool(r)))

class Neutral:
    def __init__(self,B,N,O,exposure,score_bits,I):
        self.B=B;self.n=len(B.counts);self.I=I
        active=sum(exposure.get(c,0)for c in B.shadow_coeffs)
        # Width sum of normalized probability bracket grows ≤2n
        # integer ticks per nonidentity stochastic operation + n
        # initial ticks; achieve mass uncertainty≤2^-score_bits on
        # the actual full offered source horizon. No contraction assumed.
        self.precision=score_bits+(2*self.n*(active+len(O)+1)).bit_length()
        self.S=I.pow2(self.precision);self.Q=I.pow2(score_bits);self.scale=I.mul(self.S,self.Q)
        self.L=[[0]*self.n for _ in range(256)];self.H=[[0]*self.n for _ in range(256)]
        self.maxwidth=0;self.uses=0;self.dL=self.dH=None;self.minhi=None;self.maxlo=None;self.reset()
    def reset(self):
        n=sum(self.B.counts);I=self.I
        self.lo=tuple(I.mul(self.S,x)//n for x in self.B.counts)
        self.hi=tuple(ceildiv(I.mul(self.S,x),n)for x in self.B.counts)
    def doc_start(self,retain):
        self.dL=[[0]*self.n for _ in range(256)]if retain else None
        self.dH=[[0]*self.n for _ in range(256)]if retain else None
    def step(self,c):
        A=self.B.shadow_coeffs.get(c)
        if A is None:return
        d,P=A;I=self.I;S=self.S
        L=tuple(I.sum(I.mul(a,b)for a,b in zip(r,self.lo))//d for r in P)
        H=tuple(ceildiv(I.sum(I.mul(a,b)for a,b in zip(r,self.hi)),d)for r in P)
        l,h=sum(L),sum(H)
        # Exact simplex consistency tightening, no hidden state draw.
        self.lo=tuple(max(0,a,S-(h-b))for a,b in zip(L,H))
        self.hi=tuple(min(S,b,S-(l-a))for a,b in zip(L,H))
        if any(a>b for a,b in zip(self.lo,self.hi))or not sum(self.lo)<=S<=sum(self.hi):raise AssertionError("actual directed neutral posterior")
        self.maxwidth=max(self.maxwidth,sum(b-a for a,b in zip(self.lo,self.hi)));self.uses+=1
    def add_run(self,R,W):
        I=self.I;ok=True
        if R:
            self.minhi=self.hi if self.minhi is None else tuple(min(a,b)for a,b in zip(self.minhi,self.hi))
            self.maxlo=self.lo if self.maxlo is None else tuple(max(a,b)for a,b in zip(self.maxlo,self.lo))
        for y,(a,b)in R.items():
            for j in range(self.n):
                l=I.mul(a,self.lo[j]);h=I.mul(b,self.hi[j])
                self.L[y][j]=I.add(self.L[y][j],l);self.H[y][j]=I.add(self.H[y][j],h)
                if self.dL is not None:
                    try:self.dL[y][j]=I.add(self.dL[y][j],l);self.dH[y][j]=I.add(self.dH[y][j],h)
                    except MemoryError:self.dL=self.dH=None;ok=False
            charge(W,self.n*(2 if self.dL is not None else 1),256*self.n*2,"actual neutral source moment run")
        return ok
    def result(self,N,Slo,Shi,docs=None,static_docs=None,doc_counts=None,width=None):
        return Evidence(self.B,N,self.scale,tuple(tuple(x)for x in self.L),tuple(tuple(x)for x in self.H),
                        self.Q,tuple(Slo),tuple(Shi),self.precision,self.maxwidth,self.uses,
                        0 if self.minhi is None else max(0,max(a-b for a,b in zip(self.maxlo,self.minhi))),docs,static_docs,doc_counts,width)

@dataclass(frozen=True)
class Evidence:
    birth:Birth
    N:int
    scale:int
    lower:tuple # 256 x actual latent coordinate
    upper:tuple
    reciprocal_scale:int
    static_lower:tuple
    static_upper:tuple
    state_precision:int
    state_width_ticks:int
    action_uses:int
    source_state_separation_ticks:int
    docs:tuple|None=None
    static_docs:tuple|None=None
    doc_counts:tuple|None=None
    doc_width:int|None=None
    def assignment(self):
        n=len(self.birth.counts)
        return tuple(max(range(256),key=lambda y:(self.lower[y][j],-y))for j in range(n))
    def static_symbol(self):return max(range(256),key=lambda y:(self.static_lower[y],-y))
    def bounds(self):
        n=len(self.birth.counts);A=self.assignment();b=sum(self.lower[y][j]for j,y in enumerate(A));u=sum(max(r[j]for r in self.upper)for j in range(n))
        l0=max(self.static_lower);u0=max(self.static_upper)
        return dict(dynamic_proposal_first_lower=F(b,self.scale),all_real_effect_first_upper=F(u,self.scale),
            static_best_first_lower=F(l0,self.reciprocal_scale),static_best_first_upper=F(u0,self.reciprocal_scale),
            dynamic_proposal_over_static_lower=F(b,self.scale)-F(u0,self.reciprocal_scale),
            chosen_distinct_outcomes=len(set(A)))
    def first_coeff(self,B):
        """Actual unrounded cold C1 enclosure under the SAME neutral
        initial/shadow state. Dimension-one static rows need no
        latent approximation, use shared exact target-only ledger."""
        X=self.birth
        if B.old_sha!=X.old_sha or B.source!=X.source:raise ValueError("actual same source/reference")
        A=B.semantic();n=len(B.counts);l=h=F(0)
        if n==1:
            for y,M in A.items():
                a=M[0][0];l+=a*F(self.static_lower[y],self.reciprocal_scale);h+=a*F(self.static_upper[y],self.reciprocal_scale)
        else:
            if B.counts!=X.counts or B.overrides!=X.overrides:raise ValueError("actual same neutral posterior birth")
            for y,M in A.items():
                for j in range(n):
                    a=column(M,j);l+=a*F(self.lower[y][j],self.scale);h+=a*F(self.upper[y][j],self.scale)
        return l,h
    def doc_first_coeff(self,B,W=None):
        """Private retained complete per-document directed moments.
        No per-doc source values belong in a public report. None
        means retention explicitly deferred, never a zero coefficient."""
        if self.docs is None or self.static_docs is None:return None
        X=self.birth;n=len(B.counts);A=B.semantic()
        if B.old_sha!=X.old_sha or B.source!=X.source or n!=1 and(B.counts!=X.counts or B.overrides!=X.overrides):raise ValueError("actual same bound neutral source")
        P=self.static_docs if n==1 else self.docs;scale=self.reciprocal_scale if n==1 else self.scale
        out=[]
        for N,w in zip(self.doc_counts,P):
            l=h=F(0)
            for y,R,H in unpack_doc(w,n,self.doc_width):
                B0=A.get(y)
                if B0 is None:continue
                for j in range(n):
                    v=column(B0,j);l+=v*F(R[j],scale);h+=v*F(H[j],scale)
                charge(W,n,256*n,"actual private doc coefficient")
            out.append((N,l,h))
        if len(out)!=len(self.doc_counts):raise AssertionError("actual complete doc coefficient extent")
        return tuple(out)
    def candidates(self,W=None):
        """State-coordinate optimal effect proposal from actual raw
        lower cold moments. All-real effect optimum upper accounts
        every non-diagonal POVM because G is diagonal. Three ACTUAL
        same-effect poststate semantics, not separate readouts.
        At wider gate actual Bayesian state depends on this choice."""
        B=self.birth;n=len(B.counts);Y=self.assignment();I=eye(n);U={}
        for y,(d,A)in B.shadow_coeffs.items():U[y]=tuple(tuple(F(x,d)for x in r)for r in A)
        z=tuple(F(x,sum(B.counts))for x in B.counts)
        out=[];seen=set()
        if len(set(Y))>1:
            for mode in ("measurement hold","measurement transport","measurement reset"):
                P={}
                for y in set(Y):
                    A=I if mode=="measurement hold"else U.get(y,I)if mode=="measurement transport"else tuple((v,)*n for v in z)
                    P[y]=tuple(tuple(x if Y[j]==y else F(0)for j,x in enumerate(r))for r in A)
                M=Bank((n,),(classical_mode(P,W),))
                X=Birth(B.origin+" / "+mode,M,B.overrides,B.counts,B.old_sha,B.source)
                k=M.wire()
                if k not in seen:
                    if out and not effect_equal(out[0].bank,X.bank,W):raise AssertionError("actual same-effect poststate controls")
                    seen.add(k);out.append(X)
        # True static strongest point cold control, no private state.
        # Also proper full empirical categorical static controls can be
        # fitted by the trainer with actual finite gate/source replay;
        # cold point alone is not all-rate optimum.
        y=self.static_symbol();M=Bank((1,),(classical_mode({y:((F(1),),)},W),))
        out.append(Birth("same-source best static cold point",M,(),(1,),B.old_sha,B.source))
        return tuple(out)

def doc_payload_upper(B,docs,bit_cap):
    """Exact worst sparse packed doc retention geometry, excludes
    Python wrapper objects and actual other resident state."""
    B=tuple(B)
    if type(docs)is not int or docs<0 or type(bit_cap)is not int or bit_cap<1:raise ValueError("actual doc payload contract")
    w=(bit_cap+7)//8
    return docs*256*((1+2*w)+sum(1+2*len(x.counts)*w for x in B))
def doc_size(L,H,width):
    return sum(1+2*len(a)*width for a,b in zip(L,H)if any(b))
def pack_doc(L,H,width):
    A=bytearray()
    for y,(a,b)in enumerate(zip(L,H)):
        if any(b):
            A.append(y)
            for x,z in zip(a,b):A.extend(x.to_bytes(width,'little'));A.extend(z.to_bytes(width,'little'))
    return bytes(A)
def unpack_doc(w,n,width):
    d=1+2*n*width
    if len(w)%d:raise ValueError("actual packed doc moment extent")
    for i in range(0,len(w),d):
        a=[];b=[];y=w[i];i+=1
        for j in range(n):
            a.append(int.from_bytes(w[i:i+width],'little'));i+=width
            b.append(int.from_bytes(w[i:i+width],'little'));i+=width
        yield y,tuple(a),tuple(b)

def cold_collect(B,packet,bits,bit_cap,W=None,doc_bytes=None):
    """Actual one shared packed DGR target pass; no raw state tape.
    Unrounded neutral state evolves only on observed nonidentity
    action bytes, not on every default identity event. Aggregate
    directed inverse-probability sums by raw target in each actual
    constant-state run. Rounded PIM default identity may NOT have
    this property: this is a proposal/certificate for UNROUNDED only.
    """
    B=tuple(B)
    if not B or type(bits)is not int or bits<2 or doc_bytes is not None and(type(doc_bytes)is not int or doc_bytes<1):raise ValueError("actual nonempty neutral evidence/optional doc cap")
    packet.require_complete();raw=packet.raw;O=tuple(packet.O);N=len(raw)
    packet.bind(packet.cp,raw,O);h=digest(packet.cp);S=tuple(sorted(packet.receipt["source"].items()))
    if any(b.old_sha!=h or b.source!=S for b in B):raise ValueError("actual bound old target/source birth identity")
    # The actual source exposure counts determine available
    # arithmetic accuracy and sparse action scheduling.
    I=IntCap(bit_cap);acts=tuple(sorted(set(y for M in B for y in M.shadow_coeffs)))
    exposure={c:raw.count(bytes([c]))for c in acts}
    T=[Neutral(x,N,O,exposure,bits,I)for x in B];G=[0]*256;H=[0]*256
    retain=doc_bytes is not None;retained_bytes=0;width=(bit_cap+7)//8;docs=[[]for _ in T];static_docs=[];counts=[];DG=DH=None
    def drop():
        nonlocal retain,retained_bytes,DG,DH
        retain=False;retained_bytes=0;DG=DH=None;static_docs.clear();counts.clear()
        for A,M in zip(docs,T):A.clear();M.doc_start(False)
    view=packet.targets;runs=events=updates=0;t0=perf_counter()
    if len(view)!=32*N or not view.readonly:raise ValueError("actual immutable complete R32 packet")
    # Work/deadline checked at one actual memory-page of packed
    # endpoint rows (not a guessed statistical sample/score threshold).
    page=max(1,os.sysconf("SC_PAGE_SIZE")//R32.size)
    def scan(a,b):
        nonlocal events,runs
        if a>=b:return
        R={}
        for p in range(a,b,page):
            q=min(b,p+page);charge(W,q-p,len(T)*512*max(x.n for x in T)+len(R)*2,"actual packed cold source scan")
            for i in range(p,q):
                # R32 lower/upper: reciprocal order reverses.
                x,e,z,d=R32.unpack_from(view,32*i);lo=recip_scaled(z,d,bits,False,I);hi=recip_scaled(x,e,bits,True,I)
                if lo>hi:raise ValueError("actual directed reciprocal endpoint order")
                y=raw[i];l,k=R.get(y,(0,0));R[y]=(I.add(l,lo),I.add(k,hi))
        for y,(a0,b0)in R.items():
            G[y]=I.add(G[y],a0);H[y]=I.add(H[y],b0)
            if retain:
                try:DG[y]=I.add(DG[y],a0);DH[y]=I.add(DH[y],b0)
                except MemoryError:drop()
        okay=True
        for M in T:okay=M.add_run(R,W) and okay
        if not okay:drop()
        events+=b-a;runs+=1
    try:
        for a,b in zip(O,O[1:]):
            for M in T:M.reset()
            try:
                for M in T:M.doc_start(retain)
                if retain:DG=[0]*256;DH=[0]*256
            except MemoryError:drop()
            Q=[]
            for y in acts:
                w=bytes([y]);i=raw.find(w,a,b)
                if i>=0:heappush(Q,(i,y,w))
            p=a
            while Q:
                i,y,w=heappop(Q);scan(p,i+1)
                for M in T:M.step(y)
                updates+=1;p=i+1;j=raw.find(w,p,b)
                if j>=0:heappush(Q,(j,y,w))
            scan(p,b)
            if retain:
                try:
                    L=tuple((x,)for x in DG);U=tuple((x,)for x in DH)
                    z=doc_size(L,U,width)+sum(doc_size(M.dL,M.dH,width)for M in T)
                    if retained_bytes+2*z>doc_bytes:drop()
                    else:
                        # Exact actual packed bytes across all retained
                        # origins; no per-doc Python integers retained.
                        P=pack_doc(L,U,width);Q=tuple(pack_doc(M.dL,M.dH,width)for M in T)
                        if len(P)+sum(map(len,Q))!=z:raise AssertionError("actual doc moment physical payload")
                        static_docs.append(P);counts.append(b-a)
                        for A,w in zip(docs,Q):A.append(w)
                        retained_bytes+=z
                except MemoryError:drop()
    finally:view.release()
    if events!=N:raise AssertionError("actual all-source cold scan")
    if retain and(len(counts)!=len(O)-1 or any(len(A)!=len(counts)for A in docs)):raise AssertionError("actual complete doc moment retention")
    Q=tuple(static_docs)if retain else None;C=tuple(counts)if retain else None
    return tuple(M.result(N,G,H,tuple(A)if retain else None,Q,C,width if retain else None)for M,A in zip(T,docs)),dict(events=N,runs=runs,actual_nonidentity_occurrences=updates,
        origins=len(B),reciprocal_bits=bits,actual_integer_peak_bits=I.peak,seconds=perf_counter()-t0,
        doc_retention_complete=retain,doc_retention_bytes=retained_bytes,doc_retention_cap=doc_bytes,doc_payload_upper=doc_payload_upper(B,len(O)-1,bit_cap),
        scope="actual directed UNROUNDED neutral shadow moments; rounded state requires actual PIM replay")

def arithmetic_offer(B,packet,W=None,physical_limit=None,retain_docs=False):
    """Actual integer bit capacity from the already certified DGR
    prefix packet. No additional old query, no guessed 256-bit cap.
    The native per-byte NLL upper is for p_LO (dgr_target_ledger.cpp
    nll_upper), so also bounds the R32 reciprocal integer shift.
    """
    B=tuple(B);N=packet.N;bits=packet.bits;O=tuple(packet.O)
    if type(bits)is not int or bits<2 or not B or N!=len(packet.raw):raise ValueError("actual bound target ledger")
    P=packet.upper_prefix;t0=perf_counter();last=0;U=0;page=max(1,os.sysconf("SC_PAGE_SIZE")//8)
    if len(P)!=N+1 or P[0]!=0:raise ValueError("actual prefix upper extent")
    try:
        for a in range(1,N+1,page):
            b=min(N+1,a+page);charge(W,b-a,0,"actual old prefix magnitude bound")
            for i in range(a,b):
                v=int(P[i])
                if v<last:raise ValueError("actual monotone prefix upper")
                U=max(U,v-last);last=v
    finally:P.release()
    if last!=packet.raw_upper:raise ValueError("actual complete NLL upper identity")
    u=ceildiv(U,1<<bits);prec=max(bits+(2*len(x.counts)*(N+len(O)+1)).bit_length()for x in B)
    # Reciprocal numerator 2^(bits-e), actual mantissa m<2^64;
    # -e <= ceilNLL + 64. Each inverse sum <= N*2^(bits+u+1).
    # Product+addition conservative checks add their actual one-bit
    # margins. Shadow coefficient and initial count widths observed.
    cb=max((1,*(max([d.bit_length()]+[v.bit_length()for r in A for v in r])
        for x in B for d,A in x.shadow_coeffs.values())))
    ib=max(v.bit_length()for x in B for v in x.counts);nmax=max(len(x.counts)for x in B)
    C=dict(reciprocal_shift=bits+u+65,
        all_inverse_state_moment=N.bit_length()+bits+u+prec+5,
        stochastic_shadow_product=cb+prec+nmax.bit_length()+4,
        initial_count_product=ib+prec+3,scales=prec+bits+3)
    cap=max(C.values());width=(cap+7)//8
    # Global moments+statics, one actual sparse run accumulator,
    # neutral state vectors and optional current-doc counterpart.
    lanes=2*256*(1+sum(len(x.counts)for x in B))+2*256+8*sum(len(x.counts)for x in B)
    if retain_docs:lanes+=2*256*(1+sum(len(x.counts)for x in B))
    named=lanes*width;upper=doc_payload_upper(B,len(O)-1,cap);single=doc_payload_upper(B,1,cap)
    room=None;doc_cap=None
    if physical_limit is not None:
        from dgr_target_ledger import _hard_cap,_head
        cap_as=_hard_cap(physical_limit,None);head,extent=_head(cap_as,None,named);room=head
        if retain_docs:
            # Retained bytes plus transient extra one doc; already
            # mapped raw/old/ledger reflected in actual process AS.
            x=min(max(0,head-named),upper+single)
            if x>0:doc_cap=x
    elif retain_docs:
        # No actual physical headroom contract: optional retention
        # deferred, no fabricated AS/RSS allowance.
        doc_cap=None
    return cap,doc_cap,dict(bits=bits,bit_cap=cap,maximum_old_nll_upper_ticks=U,maximum_old_nll_bit_ceiling=u,
         state_precision_upper=prec,bit_components=C,named_packed_current_int_bytes=named,
         actual_as_headroom=room,doc_payload_upper=upper,doc_transient_single_upper=single,doc_cap=doc_cap,
         bound_seconds=perf_counter()-t0,scope="actual max native p_LO NLL bound + typed source geometry; named packed int payload not Python RSS")

def birth_record(B):
    from portable_predictive_instrument import channel_wire
    return dict(origin=B.origin,bank=B.bank.wire().hex(),
       shadow=tuple((t,y,channel_wire(U).hex())for (t,y),U in B.overrides),
       counts=B.counts,old_cp_sha256=B.old_sha,source=dict(B.source))
def birth_from_record(R):
    from portable_predictive_instrument import channel_read
    return Birth(R["origin"],Bank.read(bytes.fromhex(R["bank"])),
        tuple(((t,y),channel_read(bytes.fromhex(w)))for t,y,w in R["shadow"]),
        tuple(R["counts"]),R["old_cp_sha256"],tuple(sorted(R["source"].items())))
def exact_pair(q):return q.numerator,q.denominator

def prepare_source(packet,plan_bytes,relative_bytes,W,physical_limit=None,retain_docs=False):
    """Root source integration: one actual cold evidence pass;
    private candidate bank+C1 receipts for independent gate solver.
    No candidate is accepted here; no rounded law gain assumed."""
    B=births(plan_bytes,relative_bytes,packet.cp,packet.raw,packet.O,W)
    if not B:raise Refused("no previous admitted actual moment support")
    cap,dcap,R=arithmetic_offer(B,packet,W,physical_limit,retain_docs)
    E,V=cold_collect(B,packet,packet.bits,cap,W,dcap)
    C=[];D=[];seen={}
    for X in E:
        R0=X.bounds();r={k:exact_pair(v)if isinstance(v,F)else v for k,v in R0.items()}
        r.update(origin=X.birth.origin,latent_dimension=len(X.birth.counts),source_state_separation=exact_pair(F(X.source_state_separation_ticks,1<<X.state_precision)),
                 state_interval_width_upper=exact_pair(F(X.state_width_ticks,1<<X.state_precision)),
                 actual_action_uses=X.action_uses,
                 cold_all_real_effect_can_beat_old=R0["all_real_effect_first_upper"]>X.N,
                 cold_proposal_strict_vs_every_static=R0["dynamic_proposal_over_static_lower"]>0)
        D.append(r)
        for A in (X.birth,*X.candidates(W)):
            key=A.bank.wire(),tuple((k,U.mode.wire(),U.out)for k,U in A.overrides),A.counts
            l,h=X.first_coeff(A);docs=X.doc_first_coeff(A,W)
            if key in seen:
                # Same actual law/initial/shadow, intersect genuine
                # complete independent enclosures. Do not claim
                # distinct representation is new semantic evidence.
                k=seen[key];v=C[k];a,b=map(rat,v["first_coeff"])
                q=max(l,a),min(h,b)
                if q[0]>q[1]:raise AssertionError("actual duplicate cold interval intersection")
                v["first_coeff"]=tuple(map(exact_pair,q));continue
            n=len(A.counts);g=max(1,max(A.counts)-shift(n))
            M=A.model(packet.cp,(g,),(Gate(1,1),));fee=len(M.wire())-len(packet.cp)
            # Least grid that preserves this ACTUAL initial integer
            # state and minimal positive primitive gate fields, not
            # a bound on attainable rounded loss.
            row=dict(birth=birth_record(A),first_coeff=(exact_pair(l),exact_pair(h)),
              minimum_grid=g,minimum_extra_cp_bytes=fee,
              structural_nonstatic_effect=A.dynamic_effect(),
              doc_first_coeff=None if docs is None else tuple((N,exact_pair(a),exact_pair(b))for N,a,b in docs))
            seen[key]=len(C);C.append(row)
    # Public/aggregate only; no raw labels, per-doc values or moment arrays.
    stats=[]
    for v in C:
        l,h=map(rat,v["first_coeff"]);stats.append(dict(origin=v["birth"]["origin"],
            latent_dimension=len(v["birth"]["counts"]),minimum_grid=v["minimum_grid"],minimum_extra_cp_bytes=v["minimum_extra_cp_bytes"],
            structural_nonstatic_effect=v["structural_nonstatic_effect"],
            cold_derivative_lower=exact_pair(l-packet.N),cold_derivative_upper=exact_pair(h-packet.N)))
    plan=dict(source=packet.receipt["source"],old_cp_sha256=digest(packet.cp),plan_sha256=digest(plan_bytes),
              relative_sha256=None if relative_bytes is None else digest(relative_bytes),bounds="complete unrounded directed C1 from same old DGR",
              events=packet.N,bits=packet.bits,candidates=C)
    report=dict(complete=True,source=packet.receipt["source"],old_cp_sha256=digest(packet.cp),
                arithmetic=R,cold_scan=V,origins=D,candidate_summaries=stats,
                scope="actual unrounded cold evidence and actual proper CP body proposals; no finite rounded source gain/acceptance yet")
    return plan,report

def main():
    import argparse,resource,math
    from pathlib import Path
    from phase131_dgr_frozen_ledger import FrozenLedger,meta_source,atomic_bytes
    from predictive_state_operations import Work
    from predictive_state_operations_cli import atomic_json,nowusage
    from semantic_shared_renewal_io import Unresolved
    p=argparse.ArgumentParser()
    for k in ("packet-root","base","raw","meta","plan","out","report"):p.add_argument("--"+k,required=True)
    p.add_argument("--relative");p.add_argument("--seconds",type=float,required=True);p.add_argument("--as-limit",type=int,required=True)
    p.add_argument("--work",type=int);p.add_argument("--records",type=int);p.add_argument("--retain-docs",action="store_true")
    a=p.parse_args()
    if not math.isfinite(a.seconds)or a.seconds<=0 or a.as_limit<1 or any(x is not None and x<1 for x in(a.work,a.records)):raise ValueError("actual cold source resource contract")
    soft,hard=resource.getrlimit(resource.RLIMIT_AS);cap=min([a.as_limit]+[v for v in(soft,hard)if v!=resource.RLIM_INFINITY]);resource.setrlimit(resource.RLIMIT_AS,(cap,hard))
    W=None;report=dict(complete=False,actual_as_limit=cap,seconds_contract=a.seconds)
    try:
        raw,O,S=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes()
        report.update(source=S,old_cp_sha256=digest(old));W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,START+a.seconds-perf_counter())
        with FrozenLedger(a.packet_root,old,raw,O)as P:
            plan,report=prepare_source(P,Path(a.plan).read_bytes(),None if a.relative is None else Path(a.relative).read_bytes(),W,cap,a.retain_docs)
        # Private learned operator bytes and optional per-doc bounds;
        # never publish. Existing ledger atomic mode0600/no overwrite.
        atomic_bytes(a.out,json.dumps(plan,separators=(",",":")).encode())
    except (Refused,Unresolved,MemoryError,RecursionError,OSError)as e:
        report["complete"]=False;report["refused"]=str(e)or type(e).__name__
    report.update(actual_as_limit=cap,seconds_contract=a.seconds,full_seconds_before_finalization=perf_counter()-START,
        named_work=None if W is None else W.n,named_peak_records=None if W is None else W.peak,**nowusage())
    atomic_json(a.report,report);print(json.dumps({k:v for k,v in report.items()if k not in ("origins","candidate_summaries")},separators=(",",":")),flush=True)
if __name__=="__main__":main()
