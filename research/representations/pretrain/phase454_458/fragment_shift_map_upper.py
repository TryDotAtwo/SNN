"""Complete physical fragment-shift family target-v MAP upper.

An output w is an arbitrary raw continuation, with actual complete
finite aligned fragment start hit masses G_w(f,j) (zero otherwise).
The proper nonempty stopped-copy donor has uniform target mass U_w
over all prior starts. A linked shift of ANY integer d gives
 D_d(w)=(1-V_d)U_w + sum_{a valid} A(a) G_w(a+d),
where V_d=sum valid actual normalized origin posterior weights, and
invalid/empty reservoir uses the SAME uniform copy fallback.

For y actual raw TRAIN continuation and v a real raw competitor,
 let u=upper(U_y-U_v), c_j=upper(G_y(j)-G_v(j)).
Because 1-V>=0, true donor margin<=u+sum valid A(a)(c_{a+d}-u).
For each anchor, add signed upper(-u A) over its WHOLE integer
validity interval. At target OR competitor hit differences replace
that SAME endpoint with signed upper((c-u)A). All no-hit offsets
included; unlike NLL, a no-target-hit operation may help MAP by
suppressing a distractor. Shared denominator LCM -> integer exact
directed difference ledger. Max at finite breakpoints or uniform
outside. Detached uniform context-start control has affine triangle
valid counts and signed hit preimage intervals; maximum at endpoints
of actual affine cells, not an arbitrary displacement grid.

Maximum across all actual providers and detached/uniform columns is
a rigorous per-frame necessary upper for ANY convex common physical
mixture of these proper operators, even query-specific/data-specific
rates (a relaxation). Add fixed raw donor/old margin upper and actual
fragment mixture weight. If total <0, y cannot be MAP while v exists,
regardless of likelihood improvement or all shared ticket training.
One competitor enough for impossibility, NOT enough for MAP success.
No data loader/answer offsets/held-out, arbitrary prior fields.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from collections import defaultdict
from relative_pointer_packet import Budget,Diff,Refusal,nat

ZERO=(F(0),F(0))
def frac(x):
    if type(x)is not int and not isinstance(x,F):raise ValueError("actual exact rational donor mass endpoint")
    return F(x)
def box(x):
    if type(x)is int or isinstance(x,F):a=b=frac(x)
    else:
        if len(x)!=2:raise ValueError("actual directed donor mass pair")
        a,b=map(frac,x)
    if not 0<=a<=b<=1:raise ValueError("actual proper conditional raw donor probability")
    return a,b
def plus(a,b):return a[0]+b[0],a[1]+b[1]
def sub(a,b):return a[0]-b[1],a[1]-b[0]
def signed_upper(k,l,h):return k*(h if k>=0 else l)
def nearest(a,b):return 0 if a<=0<=b else a if a>0 else b

@dataclass(frozen=True)
class Output:
    hits:tuple # sorted unique (actual f,j,positive conditional target mass or box)
    def __post_init__(self):
        if type(self.hits)is not tuple:raise ValueError("actual complete prior aligned output support")
        A=[]
        for f,j,w in self.hits:
            if not nat(f)or not nat(j):raise ValueError("actual prior start coordinate")
            a,b=box(w)
            if b:A.append((f,j,(a,b)))
        if tuple((f,j)for f,j,w in A)!=tuple(sorted({(f,j)for f,j,w in A})):raise ValueError("actual distinct ordered physical start hits")
        object.__setattr__(self,"hits",tuple(A))
    @classmethod
    def from_hits(cls,lengths,target_len,h,hits,*,owner_certified=False):
        """Actual nonempty fragment donor, target_len=k-1 for k
        nonempty fragments, lengths[f]=m_f-1 for m_f prior starts.
        h constant geometric STOP, forced physical field end; actual
        complete raw alignment verified by source owner. If raw output
        cannot be rendered as complete fragments use Output(()).
        General start-independent prefix hazard may supply Output
        with actual conditional masses instead.
        """
        if owner_certified is not True or not nat(target_len)or not isinstance(lengths,tuple)or any(not nat(n)for n in lengths):raise ValueError("actual complete prior fragment geometry")
        h=frac(h)
        if not 0<=h<=1:raise ValueError("actual proper STOP hazard")
        P=(1-h)**target_len;R=[]
        for f,j in hits:
            if not nat(f)or f>=len(lengths)or not nat(j)or j+target_len>lengths[f]:raise ValueError("actual aligned complete raw output start")
            R.append((f,j,P*(1 if j+target_len==lengths[f]else h)))
        return cls(tuple(sorted(R)))

@dataclass(frozen=True)
class Bound:
    upper:F # absolute conditional donor target-v probability margin
    offset:object # actual maximizing upper plateau representative or None uniform fallback
    plateaus:int
    entries:int

@dataclass(frozen=True)
class Result:
    uniform:tuple
    linked:tuple # (actual provider ID, Bound)
    detached:object # Bound or None
    upper:F
    witness:tuple # ("uniform",None,None) or ("linked",id,d) or ("detached",None,d)
    geometry:dict

def _plateaus(D,B,base,affine):
    """Max all integer offsets, uniform fallback outside finite
    support. Each sorted adjacent breakpoint cell constant/affine."""
    best=base;arg=None;count=0;prev=None;a=b=0
    B.take(len(D.D))
    try:
        for p,V in sorted(D.D.items()):
            B.charge()
            if prev is not None and prev<p:
                d=(p-1 if a>0 else prev if a<0 else nearest(prev,p-1))if affine else nearest(prev,p-1)
                v=base+a*d+b;B.check(v)
                if v>best or v==best and arg is not None and(abs(d),d)<(abs(arg),arg):best=v;arg=d
                count+=1
            if affine:x,y=V;a+=x;b+=y
            else:b+=V[0]
            B.check(a,b);prev=p
        if a or b:raise AssertionError("actual complete signed interval ledger must close")
        return best,arg,count
    finally:B.release(len(D.D))

def _lcm(x,y,B):
    q=x//gcd(x,y)
    if q.bit_length()+y.bit_length()-1>B.bits:raise Refusal("actual common donor coefficient denominator limb cap")
    z=q*y;B.check(z);return z

class Geometry:
    """One actual raw target/competitor directional upper, fixed prior
    donor fields. Coefficients exact scaled integers from complete
    directed hit mass boxes. No private data extraction.
    """
    def __init__(self,lengths,y,v,B,*,owner_certified=False):
        if owner_certified is not True or not isinstance(B,Budget)or not isinstance(y,Output)or not isinstance(v,Output)or type(lengths)is not tuple or not lengths or any(not nat(n)for n in lengths):raise ValueError("actual same prior donor and complete raw output support")
        self.lengths=lengths;self.B=B;self.starts=sum(n+1 for n in lengths);self.cells=0;self.valid=False;self.by={};D={};Y=V=ZERO
        B.take(7*(len(y.hits)+len(v.hits)));temp=7*(len(y.hits)+len(v.hits))
        try:
            for k,O in enumerate((y,v)):
                for f,j,w in O.hits:
                    B.charge();B.check(*(z for a in w for z in(a.numerator,a.denominator)))
                    if f>=len(lengths)or j>lengths[f]:raise ValueError("actual valid prior donor start")
                    p=D.setdefault((f,j),[ZERO,ZERO]);p[k]=w
                    if k:V=plus(V,w)
                    else:Y=plus(Y,w)
            U=sub(Y,V);self.uniform=(U[0]/self.starts,U[1]/self.starts)
            Q={p:sub(*w)[1]for p,w in D.items()}
            # Each conditional probability box has same raw output
            # support. u and c use chosen upper endpoints, since
            # (1-V_d) and anchor coefficients are nonnegative.
            K=self.uniform[1].denominator
            for c in Q.values():B.charge();K=_lcm(K,c.denominator,B)
            self.K=K;self.u=int(self.uniform[1]*K);B.check(self.u,K)
            C=defaultdict(list)
            for(f,j),c in Q.items():
                B.charge();z=int(c*K);B.check(z)
                if z:C[f].append((j,z))
            n=sum(len(s)for s in C.values());B.take(3*n+len(C));self.cells=3*n+len(C)
            self.by={f:tuple(sorted(s))for f,s in C.items()};self.hits=(len(y.hits),len(v.hits));self.nonzero=n;self.valid=True
        except BaseException:self.close();raise
        finally:B.release(temp)
    def close(self):
        self.by.clear();self.B.release(self.cells);self.cells=0;self.valid=False
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def linked(self,anchors,S,*,owner_certified=False):
        if owner_certified is not True or not self.valid or not nat(S)or not S or type(anchors)is not tuple:raise ValueError("actual normalized causal origin grid")
        B=self.B;B.check(S,self.K*S)
        if not anchors:return Bound(self.uniform[1],None,0,0)
        a=b=0;prev=None
        for f,j,l,h in anchors:
            B.charge()
            if not nat(f)or f>=len(self.lengths)or not nat(j)or j>self.lengths[f]or not nat(l)or not nat(h)or not 0<=l<=h<=S or not h or prev is not None and(f,j)<=prev:raise ValueError("actual positive distinct sorted normalized anchor endpoints")
            a+=l;b+=h;prev=f,j
        if not a<=S<=b:raise ValueError("actual normalized positive anchor law necessary enclosure")
        D=Diff(B,1);base=self.u*S;entries=0
        try:
            for f,j,l,h in anchors:
                B.charge();n=self.lengths[f];q=signed_upper(-self.u,l,h);B.check(q)
                if q:D.interval(-j,n-j,(q,));entries+=1
                for p,c in self.by.get(f,()):
                    B.charge();v=signed_upper(c-self.u,l,h)-q;B.check(v)
                    if v:D.interval(p-j,p-j,(v,));entries+=1
            z,d,m=_plateaus(D,B,base,False)
            return Bound(F(z,S*self.K),d,m,entries)
        finally:D.close()
    def detached(self,domain,*,owner_certified=False):
        if owner_certified is not True or not self.valid or type(domain)is not tuple or tuple(sorted(set(domain)))!=domain or any(not nat(f)or f>=len(self.lengths)for f in domain):raise ValueError("actual prior no-query context domain")
        B=self.B;N=sum(self.lengths[f]+1 for f in domain)
        if not N:return Bound(self.uniform[1],None,0,0)
        D=Diff(B,2);base=self.u*N;entries=0;B.check(base,N*self.K)
        try:
            for f in domain:
                B.charge();n=self.lengths[f]
                if self.u:
                    # Negative valid-count *u, slopes on each side.
                    D.interval(-n,0,(-self.u,-self.u*(n+1)));entries+=1
                    if n:D.interval(1,n,(self.u,-self.u*(n+1)));entries+=1
                for j,c in self.by.get(f,()):
                    B.charge();D.interval(j-n,j,(0,c));entries+=1
            z,d,m=_plateaus(D,B,base,True)
            return Bound(F(z,N*self.K),d,m,entries)
        finally:D.close()

def max_margin(lengths,target,competitor,providers,S,domain,B,*,owner_certified=False):
    """Complete physical integer shift family per actual frame.
    providers mapping {actual provider ID: tuple (f,j,lo,hi)} same
    grid S, normalized or empty fallback. domain tuple or None
    for actual no-query uniform start control. The uniform column
    is always included (or equivalent all-invalid shifts).
    """
    if owner_certified is not True or not hasattr(providers,"items"):raise ValueError("actual complete prior provider roster")
    with Geometry(lengths,target,competitor,B,owner_certified=True)as G:
        U=G.uniform;best=U[1];arg=("uniform",None,None);R=[]
        for k,A in providers.items():
            B.charge();v=G.linked(A,S,owner_certified=True);R.append((k,v))
            if v.upper>best:best=v.upper;arg=("linked",k,v.offset)
        D=G.detached(domain,owner_certified=True)if domain is not None else None
        if D is not None and D.upper>best:best=D.upper;arg=("detached",None,D.offset)
        return Result(U,tuple(R),D,best,arg,dict(starts=G.starts,hit_targets=G.hits[0],hit_competitor=G.hits[1],signed_nonzero_starts=G.nonzero,denominator_bits=G.K.bit_length()))

def full_upper(R,fixed_margin_hi,fragment_weight,*,owner_certified=False):
    """Actual fixed raw/old other-branch TARGET minus same real
    competitor upper (already mixture-weighted) plus fixed shared
    fragment branch ticket. Absolute full probability margin,
    NOT old-relative log mass or target-only hit score."""
    if owner_certified is not True or not isinstance(R,Result):raise ValueError("actual complete current model/competitor binding")
    a,w=frac(fixed_margin_hi),frac(fragment_weight)
    if not -1<=a<=1 or not 0<=w<=1:raise ValueError("actual signed fixed margin / fragment mixture ticket")
    return a+w*R.upper

def outer_rate_upper(R,old_margin_hi,lo=0,hi=1,*,owner_certified=False):
    """If the ONLY shared outer gate is (1-rate) fixed proper old +
    rate fragment family, relax independently per frame. Same actual
    raw competitor evaluated at old; fixed allowed gate interval."""
    if owner_certified is not True or not isinstance(R,Result):raise ValueError("actual complete same raw competitor model binding")
    a,l,h=map(frac,(old_margin_hi,lo,hi))
    if not -1<=a<=1 or not 0<=l<=h<=1:raise ValueError("actual proper convex outer gate")
    return max((1-r)*a+r*R.upper for r in(l,h))

