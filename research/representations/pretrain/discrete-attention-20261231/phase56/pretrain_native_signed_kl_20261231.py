"""Finite-bit signed Lorentz reader with certified one-way expected
raw stopped-law KL (teacher P || rounded Q), not arbitrary per-prefix.
Explicit positive rank-one smoothing only if active support floor zero."""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C
import pretrain_native_signed_cone_deploy_20261231 as D
import pretrain_native_signed_grid_20261231 as G
import pretrain_native_relative_kernel_20261231 as W

def floor_margin(cone,c):
    a=c[0];s=cone.H*C.qform(cone.GI,c[1:])
    if not cone.dual(c):raise ValueError('positive readout needed')
    if not s:return a
    if a*a==s:return F(0)
    # Rational lower gap from exact squared slack; optionally improve
    # via the independently certified square-root upper.
    return max(a-G.sqrt_up(s),(a*a-s)/(2*a))

def floor_active(M):
    v=tuple(C.mv(T,M.C.xi) for T in M.T)+(M.stop,)
    ix=tuple(i for i,c in enumerate(v) if any(c))
    if not ix:raise ArithmeticError('normalization')
    return min(floor_margin(M.C,v[i]) for i in ix),ix,tuple(floor_margin(M.C,c) for c in v)

def logfactor(lam):
    if not 0<lam<=1:raise ValueError('positive support floor')
    # ln(1/lam) <= ceil(log2(1/lam)) since ln2<1.
    return F(1+G.ceil_log2(1/lam))

def payload_lower(cone,p):
    q=G.two(-p)
    M=tuple(G.sqrt_floor(cone.H*cone.GI[i][i]/(q*q)) for i in range(len(cone.G)))
    from math import prod
    b=(prod(2*m+1 for m in M)-1).bit_length()
    return (b+7)//8,b,p

def gridp(cone,d):
    if not len(cone.G):return 0
    a=sum((abs(x) for row in cone.G for x in row),F(0))
    return (G.ceil_log2(a/(d*d*cone.H))+1)//2

class Plan:
    """Certified KL plan. Positive source model plus optional full
    support categorical fallback reset at cone center; chosen smoothing
    and grid profile deterministic from tolerance and actual bound.
    No arbitrary fitted hyperparameters."""
    def __init__(self,M,cert,kappa,*,base=None,max_smoothing_steps=None,frozen=None):
        t=perf_counter()
        if cert.M is not M or not cert.ok:raise ValueError('proper certified source')
        self.old=M;self.cert=cert;self.kappa=C.f(kappa)
        if self.kappa<=0:raise ValueError('explicit positive KL budget in nats; exact fallback for zero')
        if max_smoothing_steps is not None and (type(max_smoothing_steps)is not int or max_smoothing_steps<0):raise ValueError('smoothing search cap')
        cone=M.C;h=cert.h if cert.h is not None else C.scale(cone.xi,1/cert.margin)
        if not M.validate_potential(h):raise ArithmeticError('old potential')
        self.h=h;self.E=G.sqrt_up(cone.H*C.qform(cone.GI,h[1:]));self.H=h[0]+self.E;self.hmin=max(F(1),h[0]-self.E)
        self.A=self.H*h[0]/self.hmin
        self.lambda0,self.active,self.margins=floor_active(M)
        n=len(M.A)+1
        self.base=tuple(F(1,n) for _ in range(n)) if base is None else C.vec(base)
        if len(self.base)!=n or any(x<=0 for x in self.base) or sum(self.base,F(0))!=1:raise ValueError('strictly positive normalized fallback')
        self.rmin=min(self.base[i] for i in self.active)
        self.B0=(1-self.base[-1])*h[0] # potential after fallback emits
        self.C0=max(F(0),1+self.B0-self.hmin)
        self.K=self.H-1+self.B0
        self.B=1+self.H*self.K/self.hmin
        self.p0=G.dyadic_exponent(M.alpha[1:]);self.trials=0;self.offers=0;self.complete_width_search=False;self.ledger=[];best=None
        def offer(eta,kind,d,L,g,lam):
            nonlocal best
            if d<=0:return
            pr=G.Profile(cone,d,M.alpha,self.H/g,self.E/g,self.p0 if kind=='exact_initial' else None)
            kl=L*(self.A*(pr.initial_error+d*(pr.steps-1))+eta*self.B*pr.steps)
            if kl>self.kappa:raise ArithmeticError('KL certificate')
            self.offers+=1
            z=dict(eta=eta,kind=kind,profile=pr,KL=kl,lam=lam,L=L,base_drift=g)
            key=(pr.bytes,pr.bits,pr.p)
            self.ledger.append(dict(eta=eta,kind=kind,grid_p=pr.p,payload_bytes=pr.bytes,payload_bits=pr.bits,KL_upper=kl))
            if best is None or key<best[0]:best=(key,z)
        def candidates(eta,L,g,lam):
            num=self.kappa*g-L*self.H*eta*self.B
            if num<=0:return
            dg=min(F(1),num/(L*self.H*self.A+self.kappa*self.E))
            offer(eta,'generic_initial',dg,L,g,lam)
            if self.p0 is not None:
                den=L*self.A*(self.H-g+self.E)+self.kappa*self.E
                de=min(F(1),num/den) if den else F(1)
                offer(eta,'exact_initial',de,L,g,lam)
        self.frozen=frozen is not None
        if frozen is not None:
            eta,d,kind=frozen;eta,d=C.f(eta),C.f(d)
            if not 0<=eta<=1 or not 0<d<=1 or kind not in ('generic_initial','exact_initial') or kind=='exact_initial' and self.p0 is None:raise ValueError('frozen certified grid')
            lam=(1-eta)*self.lambda0+eta*self.rmin;g=1-eta*self.C0
            if lam<=0 or g<=0:raise ValueError('frozen support/drift')
            offer(eta,kind,d,logfactor(lam),g,lam)
        elif self.lambda0:
            self.trials=1;candidates(F(0),logfactor(self.lambda0),F(1),self.lambda0)
            self.complete_width_search=True # declared no-smoothing profiles
        else:
            # Exact dyadic smoothing menu. For support-zero case λ=η rmin.
            # As η halves, L rises. Future deltas are bounded by dropping
            # nonnegative smoothing terms and g<=1. If their finest
            # potential grid p cannot improve incumbent p, stop safely.
            eta=F(1,2)
            while True:
                if max_smoothing_steps is not None and self.trials>=max_smoothing_steps:break
                lam=eta*self.rmin;L=logfactor(lam)
                if best is not None:
                    ub=min(F(1),self.kappa/(L*self.H*self.A+self.kappa*self.E))
                    p=gridp(cone,ub)
                    if self.p0 is not None:
                        den=L*self.A*(self.H-1+self.E)+self.kappa*self.E
                        ub0=min(F(1),self.kappa/den) if den else F(1)
                        p=min(p,max(self.p0,gridp(cone,ub0)))
                    if payload_lower(cone,p)>=best[0]:
                        self.complete_width_search=True;break
                g=1-eta*self.C0;self.trials+=1
                if g>0:candidates(eta,L,g,lam)
                eta/=2
        if best is None:raise C.Limit('no certified KL grid within smoothing search cap')
        z=best[1];self.eta=z['eta'];self.kind=z['kind'];self.profile=z['profile'];self.KL=z['KL'];self.lam=z['lam'];self.L=z['L'];self.g=z['base_drift']
        # Actual positive mixture of old certified maps + center reset.
        # No learned hidden source/extra state. Certify by convexity,
        # rather than solving new S-lemma for each positive sum.
        if self.eta:
            reset=(F(1),)+C.zero(cone.d-1);T=[]
            for b,A in zip(self.base,M.T):
                V=tuple(C.scale(reset,x*self.eta*b) for x in cone.xi)
                T.append(tuple(C.add(C.scale(r,1-self.eta),s) for r,s in zip(A,V)))
            self.M=C.Model(cone,M.A,M.alpha,tuple(T))
            # New exact operator positivity follows by nonnegative
            # mixture of old positive and reset. Check normalized STOP
            # and drift directly on the actual constructed matrix.
            h0=C.scale(h,1/self.g)
            if not self.M.validate_potential(h0):raise ArithmeticError('mixture potential certificate')
            if not all(cone.margin(C.mv(self.M.T[i],cone.xi) if i<len(M.A) else self.M.stop,self.lam) for i in self.active):raise ArithmeticError('actual fallback support floor')
        else:self.M=M
        self.TV=(self.profile.initial_error+self.profile.delta*(self.profile.steps-1)+2*self.eta*self.profile.steps)/2
        self.seconds=perf_counter()-t
    def report(self):
        return dict(requested_one_way_KL_nats=self.kappa,certified_one_way_KL_upper=self.KL,whole_raw_TV_upper=self.TV,
            old_support_floor=self.lambda0,old_active_readout_indices=self.active,old_per_column_rational_margins=self.margins,
            selected_support_floor=self.lam,cat_KL_per_TV_upper=self.L,proper_old_potential=self.h,Hmax=self.H,hmin=self.hmin,
            mass_zero_error_sensitivity=self.E,weighted_frontier_coefficient=self.A,smoothing_frontier_coefficient=self.B,
            fallback_next_potential=self.B0,smoothing_drift_loss=self.C0,eta=self.eta,route=self.kind,
            certified_base_drift=self.g,grid=self.profile.report(),smoothing_trials=self.trials,offered_profiles=self.offers,
            complete_declared_width_search=self.complete_width_search,frozen_profile=self.frozen,profile_ledger=tuple(self.ledger),seconds=self.seconds)

def pack(P):
    w=D.pack(P.old,P.cert);uni=all(x==P.base[0] for x in P.base)
    return b'SGK1'+W.uint(len(w))+w+D.rat(P.kappa)+(b'\0' if uni else b'\1'+D.vwire(P.base))+D.rat(P.eta)+D.rat(P.profile.delta)+(b'\1' if P.kind=='exact_initial' else b'\0')
def unpack(w):
    r=W.Reader(w)
    if r.get(4)!=b'SGK1':raise ValueError('wire')
    M,cert=D.unpack(r.get(r.u()));k=D.read_rat(r);tag=r.get(1)
    if tag==b'\0':b=None
    elif tag==b'\1':b=tuple(D.read_rat(r) for _ in range(len(M.A)+1))
    else:raise ValueError('fallback tag')
    eta,d=D.read_rat(r),D.read_rat(r);kind=r.get(1)
    if kind not in (b'\0',b'\1'):raise ValueError('profile tag')
    P=Plan(M,cert,k,base=b,frozen=(eta,d,'exact_initial' if kind==b'\1' else 'generic_initial'))
    if r.i!=len(w) or pack(P)!=w:raise ValueError('canonical')
    return P
