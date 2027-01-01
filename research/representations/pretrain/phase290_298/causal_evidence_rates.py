"""Source-directed scalar rate optimization with actual causal groups.

Numerical concave derivative root is PROPOSAL only. All physical
rational width neighbors are scored on complete directed source
contrast boxes, using exact source RLI1 endpoints only if quantization
loses positive denominator. Each actual point has a rigorous
all-continuum upper from concavity + global strong-curvature moment.
Same actual event subset across recurrent/boundary controls shares
one rate panel; no repeated old-law traversal or answer labels.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import floor,ceil,isfinite
from array import array
from collections import defaultdict
from causal_evidence_training import Machine,Moments,FixedModel,_pair
from predictive_state_operations import ticks,ln2_ticks
from joint_latent_parse import Refused
from prequential_group_evidence import REFUSALS
from latent_rule_provenance import Arena


def boundary_machine():
    # Initial state1; after a byte state0, after an observed STOP
    # state1. Actual upcoming-field boundary, no evidence tag or
    # hidden length consulted.
    return Machine.boundary()


def neighbors(x,D):
    """Exact bounding fractions around actual rational proposal x,
    denominator ≤D (continued-fraction semiconvergents). This is
    NOT a claimed optimum of the uncertain source derivative.
    """
    x=F(x)
    if not 0<=x<=1 or type(D)is not int or D<1:raise ValueError('actual rational rate width')
    if x==1:return (F(D-1,D),)
    if x.denominator<=D:return (x,)
    p0,q0,p1,q1=0,1,1,0;n,d=x.numerator,x.denominator
    while d:
        a=n//d;q2=q0+a*q1
        if q2>D:break
        p0,q0,p1,q1=p1,q1,p0+a*p1,q2;n,d=d,n-a*d
    k=(D-q0)//q1;A=(F(p0+k*p1,q0+k*q1),F(p1,q1))
    return tuple(sorted({z if z<1 else F(D-1,D)for z in A}))


@dataclass(frozen=True)
class Point:
    rate:F
    raw:tuple
    derivative:tuple # natural log derivative, ticks scale
    upper:int


class Group:
    """Actual exact source occurrence subset. Indices are chronological;
    only observed raw rate ledger used, unchanged across controls."""
    def __init__(self,P,indices,A):
        self.P=P;self.I=indices;self.n=len(indices);self.H=Moments();self.points={}
        for i in indices:self.H.add(*P.D[3*i:3*i+3])
        self.moment_upper=self.H.upper(P.g,P.bits)[0];self.upper=self.moment_upper
        self.A=A
    def numeric_root(self):
        import numpy as np
        P=self.P;n=self.n
        if not n:return P.g
        # Actual source-derived complete contrast data only.
        # float path does not authorize exclusions or acceptance.
        H=Arena(P.L)
        try:
            H.add(5*n);a=np.fromiter(((P.D[3*i]+P.D[3*i+1])/(2*P.S)for i in self.I),dtype=np.float64,count=n)
            g=float(P.g);dlo=np.nextafter(-1/(1-g),float('inf'));dhi=np.nextafter(1/g,float('-inf'));a=np.clip(a,dlo,dhi)
            D=1+3*n//8
            def der(x):
                P.W.charge(n,kind='actual numeric concave evidence rate proposal')
                with np.errstate(over='ignore',divide='ignore',invalid='ignore'):
                    z=float(np.sum(a/(1+(x-g)*a),dtype=np.float64))
                return z
            u,v=der(0.),der(1.)
            if isfinite(u)and u<=0:return F(0)
            if isfinite(v)and v>=0:return F(1)
            l,h=0.,1.
            while h-l>1/D:
                m=(l+h)/2;z=der(m)
                if not isfinite(z):return self.H.upper(P.g,P.bits)[1]
                if z>0:l=m
                else:h=m
            return F((l+h)/2)
        finally:H.close()
    def candidates(self):
        x=self.numeric_root();D=1+3*self.n//8;caps=[];z=127
        while z<D+2:caps.append(z);z=128*(z+1)-1
        caps.append(min(z,D+2));R={self.P.g}
        for d in caps:R.update(neighbors(x,d))
        # Strict reserve near continuous alpha=1; direct alpha=0
        # may be the exact physical best endpoint.
        if x==0:R.add(F(0))
        return tuple(sorted(R,key=lambda a:(len_rate(a),abs(a-x),a)))
    def score(self,a):
        a=F(a)
        if a in self.points:return self.points[a]
        P=self.P;S=P.S;x=a-P.g;p,q=x.numerator,x.denominator;den=q*S;lo=hi=dl=dh=0
        if not 0<=a<1:raise ValueError('actual strict positive PPM reserve rate')
        if a==P.g:
            dl,dh=self.H.dl,self.H.dh
        else:
            for i in self.I:
                l=P.D[3*i];h=P.D[3*i+1];L=den+p*l;H=den+p*h;P.W.charge(1,kind='actual directed per-context rate point')
                if min(L,H)<=0:
                    # Fixed-point contrast may touch a theoretical
                    # zero endpoint at alpha=0/near1. Original true
                    # positive RLI1 interval is authoritative.
                    r,t=_pair(P.rli,i,P.L);v=((1-a+a*r)/(1-P.g+P.g*r),(1-a+a*t)/(1-P.g+P.g*t));b,c=min(v),max(v);d=(r-1)/(1-a+a*r);e=(t-1)/(1-a+a*t)
                    dl+=floor(S*d);dh+=ceil(S*e)
                else:
                    b,c=F(min(L,H),den),F(max(L,H),den)
                    dl+=S*q*l//L;dh+=-(-S*q*h//H)
                lo+=ticks(b,P.bits)[0];hi+=ticks(c,P.bits)[1]
        # Exact tangent plus global curvature −C_g over all alpha.
        A=[F(0)];C=self.H.c
        for d,r in ((dh,1-a),(-dl,a)):
            if d<=0 or not r:continue
            z=min(r,F(d,C))if C else r;A.append(z*d-F(C,2)*z*z)
        lnlo=ln2_ticks(P.bits)[0]
        U=min(self.moment_upper,hi+ceil(max(A)*S/lnlo));R=Point(a,(lo,hi),(dl,dh),U)
        self.A.add(5);self.points[a]=R;self.upper=min(self.upper,U);return R
    def fit(self):
        for a in self.candidates():self.score(a)
        return tuple(sorted(self.points.values(),key=lambda p:(-p.raw[0],len_rate(p.rate),p.rate)))


def len_rate(a):
    from causal_native_package import u
    return len(u(a.numerator))+len(u(a.denominator))


class Panel:
    """Actual finite set of source group programs and exact shared
    physical group occurrence subsets. Group assignments certified
    by causal Machine replay on SAME frozen RLI1 source.
    """
    def __init__(self,P,machines):
        self.P=P;self.A=Arena(P.L);self.groups=[];self.members={};self.M=tuple(machines)
        D={}
        try:
            for M in self.M:
                R=defaultdict(lambda:array('I')if array('I').itemsize==4 and P.N<1<<32 else [])
                for i,k in enumerate(P.groups(M)):
                    P.W.charge(1,kind='actual causal rate group partition');R[k].append(i)
                A={}
                for k,z in sorted(R.items()):
                    key=z.tobytes()if isinstance(z,array)else tuple(z)
                    j=D.get(key)
                    if j is None:self.A.add(2+2*len(z));j=len(self.groups);D[key]=j;self.groups.append(Group(P,z,self.A))
                    A[k]=j
                self.members[M]=A
        except BaseException:self.close();raise
    def close(self):self.groups.clear();self.members.clear();self.A.close()
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
    def run(self):
        for g in self.groups:g.fit()
        return self
    def rates(self,M):
        return (self.P.g,*sorted({p.rate for j in self.members[M].values()for p in self.groups[j].points.values()}-{self.P.g}))
    def upper(self,M):return sum(self.groups[j].upper for j in self.members[M].values())
    def fixed(self,M,*,physical=None,records=None):
        """Exact best witnessed paid fixed group assignment over
        actual offered point bank, shared physical rate code. Upper
        prunes only when below robust best LOWER; all-rate tangent
        upper separately available. Missing/unvisited choices not
        claimed a global real optimum.
        """
        P=self.P;S=P.S;G=M.groups*(2 if M.phase else 1);A=tuple(sorted(self.members[M].items()));R=tuple(tuple(sorted(self.groups[j].points.values(),key=lambda p:-p.raw[0]))for k,j in A)
        if any(not z for z in R):raise ValueError('actual complete group rate offers needed')
        U=[0]*(len(A)+1)
        for i in reversed(range(len(A))):U[i]=U[i+1]+max(p.raw[1]for p in R[i])
        D=[P.g]*G;best=None;offers=[];visited=0;reason=None
        def go(i,lo,hi):
            nonlocal best,visited
            visited+=1;P.W.charge(1,kind='actual fixed group-rate physical assignment')
            if records is not None and visited>records:raise Refused('actual fixed rate assignment records')
            if best is not None and hi+U[i]<=best['paid'][0]:return
            if i==len(A):
                rates=(P.g,*sorted(set(D)-{P.g}));I={a:j for j,a in enumerate(rates)};m=FixedModel(P.base,M,rates,tuple(I[a]for a in D));cp=m.wire();d=8*S*(len(cp)-len(P.base))
                if physical is not None and len(cp)>physical:return
                if FixedModel.read(cp)!=m:raise AssertionError('actual canonical fixed-rate decode')
                r=dict(model=m,cp=cp,raw=(lo,hi),paid=(lo-d,hi-d));offers.append(r)
                if best is None or r['paid'][0]>best['paid'][0]:best=r
                return
            k,_=A[i]
            for p in R[i]:D[k]=p.rate;go(i+1,lo+p.raw[0],hi+p.raw[1])
            D[k]=P.g
        try:go(0,0,0)
        except REFUSALS as e:reason=str(e)
        return dict(best=best,offers=tuple(sorted(offers,key=lambda r:-r['paid'][0])),upper=self.upper(M),visited=visited,reason=reason,groups=len(A))


def fixed_ratio_rows(P,cp):
    """Actual source chronological old-relative ratio for strongest
    fixed boundary or recurrent context CP. No new old traversal.
    """
    M=FixedModel.read(cp)
    if M.base!=P.base:raise ValueError('actual same strongest initial old CP')
    for i,k in enumerate(P.groups(M.machine)):
        a=M.rates[M.assignment[k]];l,h=_pair(P.rli,i,P.L);z=((1-a+a*l)/(1-P.g+P.g*l),(1-a+a*h)/(1-P.g+P.g*h));yield min(z),max(z)
