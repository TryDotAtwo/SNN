"""Complete univariate algebraic feasibility of the Lorentz S-lemma
pencil under a declared exact symbolic resource contract. Rational
fast path is preferable. No assumption that a rational multiplier
exists. Uses SymPy exact QQ polynomial/root-count/isolation only."""
from fractions import Fraction as F
from time import perf_counter
import pretrain_native_signed_cone_20261231 as C

def asF(x):return F(int(x.p),int(x.q))
def polys(C0,T,max_degree=None):
    import sympy as S
    w=S.symbols('lam');t=S.symbols('t')
    J=C0.J;M=C.mm(C.mm(T,J),C.tr(T));n=C0.d
    lo=F(0);hi=M[0][0]/J[0][0]
    for i in range(1,n):lo=max(lo,M[i][i]/J[i][i])
    if lo>hi:return (lo,hi),None,(),None
    # PSD iff all coefficients of det(t I + (M-lam J)) >= 0.
    if max_degree is not None and n*(n+1)//2+2>max_degree:raise C.Limit('prospective coefficient-product degree cap')
    B=S.Matrix([[S.Rational(M[i][j])-w*S.Rational(J[i][j]) for j in range(n)] for i in range(n)])
    p=tuple(S.Poly(c,w,domain=S.QQ) for c in (-B).charpoly(t).all_coeffs()[1:])
    Q=S.Poly((w-S.Rational(lo))*(w-S.Rational(hi)),w,domain=S.QQ)
    for q in p:
        if not q.is_zero and q.degree()>0:Q*=q
    Q=Q.sqf_part().monic()
    return (lo,hi),Q,p,w

def sign(v):return 1 if v>0 else -1 if v<0 else 0

def root_signs(Q,p,a,b):
    """An isolating interval in the product root set, endpoints not
    roots for irrational singleton. Check every coefficient sign with
    exact gcd and root count; no algebraic numerical approximation."""
    if a==b:
        if Q.eval(a)!=0:return None
        return tuple(sign(q.eval(a)) for q in p)
    if Q.eval(a)==0 or Q.eval(b)==0 or Q.count_roots(a,b)!=1:return None
    R=[]
    for q in p:
        if q.is_zero:R.append(0);continue
        z=Q.gcd(q)
        if z.degree()>0 and z.count_roots(a,b):R.append(0)
        else:
            v=q.eval(a);R.append(sign(v))
    return tuple(R)

class Algebraic:
    """Decide real feasibility completely when symbolic caps permit.
    Rational certificate if any sampled sign-open interval works;
    otherwise exact isolated algebraic root witness. A valid witness
    does not change rational transition probabilities."""
    def __init__(self,C0,T,*,max_degree=None,max_refinements=None,verify_interval=None):
        t=perf_counter();self.ok=None;self.lam=None;self.interval=None;self.rank=None;self.reason=None;self.signs=None;self.degree=None;self.coeff_records=None;self.coeff_bits=None;self.refinements=0;self.root_intervals=0;self.checks=0
        if any(x is not None and (type(x)is not int or x<0) for x in (max_degree,max_refinements)):raise ValueError('symbolic caps')
        T=C0.matrix(T)
        if not C0.dual(C.mv(T,C0.xi)):self.ok=False;self.reason='mass not dual-positive';self.seconds=perf_counter()-t;return
        try:
            bounds,Q,p,w=polys(C0,T,max_degree)
        except C.Limit as e:self.reason=str(e);self.seconds=perf_counter()-t;return
        lo,hi=bounds;self.bounds=bounds
        if lo>hi:self.ok=False;self.reason='diagonal multiplier bounds empty';self.seconds=perf_counter()-t;return
        import sympy as S
        self.degree=Q.degree();self.coeff_records=sum(len(q.all_coeffs()) for q in (Q,)+p)
        self.coeff_bits=sum(abs(asF(v).numerator).bit_length()+asF(v).denominator.bit_length() for q in (Q,)+p for v in q.all_coeffs())
        def test(a,b=None):
            self.checks+=1
            if b is None:
                s=tuple(sign(q.eval(a)) for q in p)
            else:s=root_signs(Q,p,a,b)
            if s is None or any(v<0 for v in s):return False
            self.ok=True;self.signs=s
            if b is None or a==b:
                self.lam=asF(a);self.rank=C0.certificate(T,self.lam)[1]
                if not C0.certificate(T,self.lam)[0]:raise ArithmeticError('polynomial PSD vs exact rational')
            else:self.interval=(asF(a),asF(b))
            return True
        a,b=S.Rational(lo),S.Rational(hi)
        if verify_interval is not None:
            u,v=map(S.Rational,verify_interval)
            if not a<=u<v<=b or not test(u,v):
                self.ok=False;self.reason='invalid isolated multiplier witness'
            self.seconds=perf_counter()-t;return
        if a==b:
            if not test(a):self.ok=False;self.reason='only multiplier violates PSD'
            self.seconds=perf_counter()-t;return
        # Complete disjoint rational isolators. Exact isolation is
        # delegated to SymPy's rational VAS routine, not an SDP solver.
        # Halving requested isolator width ends since there are finitely
        # many distinct roots and nonrational roots are not endpoints.
        eps=b-a
        while True:
            if max_refinements is not None and self.refinements>=max_refinements:
                self.reason='root-isolation refinement cap';self.seconds=perf_counter()-t;return
            I=tuple((z[0][0],z[0][1]) for z in Q.intervals(eps=eps,inf=a,sup=b));self.refinements+=1
            if I and I[0]==(a,a) and I[-1]==(b,b) and all(u==v or Q.eval(u)!=0 and Q.eval(v)!=0 for u,v in I) and all(I[k][1]<I[k+1][0] for k in range(len(I)-1)):break
            eps/=2
        self.root_intervals=len(I)
        # Open intervals between consecutive algebraic roots have
        # constant sign pattern; rational midpoints of their disjoint
        # isolators suffice. Prefer rational portable witnesses.
        for i in range(len(I)-1):
            u=I[i][1];v=I[i+1][0]
            if test((u+v)/2):break
        if self.ok is None:
            for u,v in I:
                if test(u,v):break
        if self.ok is None:self.ok=False;self.reason='all exact real sign cells infeasible'
        self.seconds=perf_counter()-t
    def report(self):
        return dict(positive=self.ok,multiplier=self.lam,algebraic_interval=self.interval,PSD_rank=self.rank,coefficient_signs=self.signs,
            bounds=getattr(self,'bounds',None),isolation_degree=self.degree,coefficient_records=self.coeff_records,coefficient_bits=self.coeff_bits,
            refinements=self.refinements,root_intervals=self.root_intervals,checks=self.checks,reason=self.reason,prior_rational=getattr(self,'prior_rational',None),seconds=self.seconds)
