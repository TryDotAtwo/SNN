"""Exact conservative full-vs-detached broad role feedback bound.

Actual fixed public schedule BPM mode1 neutral-reference construction:
each emitted root independently conditioned on old raw observation;
all nonemitted internal gates retain actual normalized rows, express
their randomness as independent seeds. Emission factors w_i>0 are
conditional target prior / neutral prior. Full likelihood E prod w;
detached product E w. Every oscillator MUST bound over rectangular
root combinations after independent splitting, not only old reachable
worlds. Hard public controls are separate. No corpus/run.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from predictive_state_operations import Refused,ticks

def frac(x):
    if type(x)is not int and not isinstance(x,F):raise ValueError('actual exact rational bound required')
    return F(x)

def product(R,limbs):
    z=F(1)
    for r in R:
        if max(z.numerator.bit_length()+r.numerator.bit_length(),
               z.denominator.bit_length()+r.denominator.bit_length())>limbs:
            raise Refused('actual exact split-ratio product limbs')
        z*=r
    return z

@dataclass(frozen=True)
class Root:
    kind:int=0 # 0 unrestricted; 1 binary p box; 2 modal lower atom
    l:F=F(0)
    h:F=F(1)
    def __post_init__(self):
        p,q=frac(self.l),frac(self.h)
        if self.kind not in(0,1,2)or not 0<=p<=q<=1:raise ValueError('actual independent root probability')
        object.__setattr__(self,'l',p);object.__setattr__(self,'h',q)
    @classmethod
    def binary_mean(cls,lo,hi,scale):
        if not -scale<=lo<=hi<=scale:raise ValueError('actual observed binary mean')
        return cls(1,F(scale-hi,2*scale),F(scale-lo,2*scale))
    @classmethod
    def modal(cls,m):return cls(2,frac(m),F(1))

def binary_box(R,p,q,limbs,W):
    """Upper for R(p) and lower proposal. Monotone derivative test
    yields exact endpoint max when possible. Interior interval upper
    uses actual rational product endpoints, no guessed precision."""
    A=product(R,limbs)-1;D=tuple(r-1 for r in R)
    def den(x):
        W.charge(len(D)+1,kind='actual root product envelope')
        return product((1+x*d for d in D),limbs)
    def value(x):return (1+x*A)/den(x)
    def slope(x):
        W.charge(len(D)+1,kind='actual monotone split-root derivative')
        # increasing F(x), log derivative sign is -F(x)
        z=F(0)
        for d in D:
            k=d*(1+x*A)/(1+x*d)
            if max(z.numerator.bit_length()+k.denominator.bit_length(),k.numerator.bit_length()+z.denominator.bit_length(),z.denominator.bit_length()+k.denominator.bit_length())>limbs:
                raise Refused('actual exact split derivative limbs')
            z+=k
        return z-A
    if p==q:
        v=value(p);return v,v
    a,b=value(p),value(q);lo=max(a,b)
    if slope(p)>=0:return a,a
    if slope(q)<=0:return b,b
    return lo,(1+q*A)/den(p)

def root_bound(R,info,bits,limbs,W):
    """Complete root-wise upper log2 consistency gain in integer ticks.
    Direct positive product arithmetic only if actual limb contract
    permits; otherwise rigorous coarse sum of remaining oscillations.
    """
    R=tuple(frac(r)for r in R if r!=1)
    if any(r<1 for r in R)or not isinstance(info,Root)or type(limbs)is not int or limbs<1 or bits<2:
        raise ValueError('actual positive factor oscillation bounds')
    if len(R)<=1 or info.kind==1 and info.l==info.h and info.l in(0,1)or info.kind==2 and info.l==1:
        return 0,'exact singleton'
    j=max(range(len(R)),key=R.__getitem__)
    upper=sum(ticks(r,bits)[1]for i,r in enumerate(R)if i!=j)
    W.charge(len(R),kind='actual coarse reused-root oscillation ceiling')
    if info.kind==0:return upper,'coarse'
    # A positive root-specific bound can only improve this fallback.
    # Check operand widths also before constructing F combinations.
    try:
        P=product(R,limbs)
        if info.kind==1:
            v=max(binary_box(R,info.l,info.h,limbs,W)[1],
                  binary_box(R,1-info.h,1-info.l,limbs,W)[1])
        else:
            e=1-info.l
            v=(info.l+e*P)/product((info.l+e/r for r in R),limbs)
        if v<1:raise ArithmeticError('actual consistency upper >=1')
        return min(upper,ticks(v,bits)[1]),'root-specific'
    except Refused as e:
        if not str(e).startswith('actual exact split'):raise
        return upper,'coarse limbs'

class Bounds:
    """Actual independent dependency-root scopes. Caller provides
    uniformly valid oscillation for each emitted factor. A root can
    occur in many distinct factors, once PER factor. Source document
    reset makes these independent across documents as well.
    """
    def __init__(self,W,bits,records,limbs):
        self.W=W;self.bits=bits;self.cap=records;self.limbs=limbs;self.D={};self.I={};self.n=0
    def register(self,r,info):
        if r in self.I or not isinstance(info,Root):raise ValueError('actual unique independent root')
        if self.n+len(self.I)+1>self.cap:raise Refused('actual independent root records')
        self.I[r]=info
    def factor(self,scope,osc):
        q=frac(osc)
        if q<1:raise ValueError('actual factor oscillation')
        if q==1:return
        A=set(scope)
        if any(r not in self.I for r in A):raise ValueError('actual known independent root')
        if self.n+len(self.I)+len(A)>self.cap:raise Refused('actual root-factor incidence records')
        for r in A:self.D.setdefault(r,[]).append(q)
        self.n+=len(A);self.W.charge(1+len(A),self.n+len(self.I),'actual root-factor oscillation incidence')
    def finish(self):
        U=0;routes={};used=0
        for r,R in self.D.items():
            a,b=root_bound(R,self.I[r],self.bits,self.limbs,self.W)
            U+=a;routes[b]=routes.get(b,0)+1;used+=len(R)>1
        return dict(upper=U,bits=self.bits,reused_roots=used,incidences=self.n,routes=routes,
                    scope='full/actual neutral-reset detached, fixed positive emitted kernels')

def graph_bound(gates,root_info,osc,W,bits,records,limbs,*,deterministic_internal=None):
    """Consumes actual BPM Source stream. root_info(r) for emitted
    neutral posterior or independent input seed (gate.op=None).
    General internal gates conservatively add independent seed,
    unless caller certifies its outputs deterministic on EVERY
    rectangular argument combination. Actual public fixed topology.
    Drops only actual provider/compiled lifetime events.
    Complete or explicit refusal, not an unsafe partial bound.
    """
    if deterministic_internal is None:deterministic_internal=lambda r:False
    B=Bounds(W,bits,records,limbs);doc=None;P={};n=0;tot=0;R={};inc=0;roots=0
    def finish_doc():
        z=B.finish();return z
    def account(z):
        nonlocal tot,inc,roots
        tot+=z['upper'];inc+=z['incidences'];roots+=z['reused_roots']
        for k,v in z['routes'].items():R[k]=R.get(k,0)+v
    for g in gates:
        if g.doc!=doc:
            if doc is not None:account(finish_doc())
            if doc is not None and g.doc<=doc:raise ValueError('actual chronological document graph')
            doc=g.doc;B=Bounds(W,bits,records,limbs);P={};n=0
        if g.gate is not None:
            v=g.gate
            if v.id in P:raise ValueError('actual unique latent gate')
            A=set()
            for a in v.args:
                for t in a.ids:
                    if t not in P:raise ValueError('actual live latent input')
                    D=P[t]
                    if n+B.n+len(B.I)+len(A)+len(D)>records:raise Refused('actual ancestor temporary records')
                    A.update(D)
            if g.role is not None:
                # All emitted variables independent in P0, but actual
                # emitted likelihood factor also reads argument roots.
                r=v.id;info=root_info(g);B.register(r,info)
                if v.op is not None:B.factor(A|{r},osc(g))
                D=frozenset((r,))
            elif v.op is None:
                # Actual independent internal seed, possibly clamped.
                r=v.id;B.register(r,root_info(g));D=frozenset((r,))
            else:
                if not deterministic_internal(g):
                    r=v.id;B.register(r,Root());A.add(r)
                D=frozenset(A)
            n+=len(D)+1
            if n+B.n+len(B.I)>records:raise Refused('actual complete ancestor closure records')
            P[v.id]=D;W.charge(1+len(D),n+B.n+len(B.I),'actual neutral dependency frontier')
        for t in g.drop:
            if t not in P:raise ValueError('actual live scope retirement')
            n-=len(P[t])+1;del P[t]
    if doc is not None:account(finish_doc())
    return dict(upper=tot,bits=bits,reused_roots=roots,incidences=inc,routes=R,
                scope='full/actual BPM mode1 neutral-reset, exact fixed public Source topology')

