"""All-use learning of a positive typed conditional donor mapping.

One actual causal invocation sees an input cell x and COMPLETE prior
output-donor cell masses a_c (including the actual old reserve cell -1).
Physical class maps z=phi(role,x), j=psi(role,c) are pure on actual
structural feature cells, NOT current target labels. Choice weight
a_c*t[z,j]/sum a*t. Neutral t=1 is EXACT same direct prior donor law.
Alternative class maps alter only weights, not support, provider, or
deterministic latent effects; source owner must certify this.

Acquire actual full raw-source posterior once at neutral/direct point.
C(role,x,c) actual expected selected counts; U(role,x,a) expected uses
of each proportional canonical full exposure. These are sufficient for
ALL deterministic input/output maps factoring retained cells. Regroup
counts and exposures, no repeated path parse or target source replay.
Jensen complete-path finite edit lower, not observed all-rate upper.
Matched direct phi constant + SAME psi/exposures, independent raw score.
Actual physical classifier/row code and full decoded replay sole authority.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict
from math import floor,ceil
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from first_cut_binding_native import SharedLimits
from first_cut_training import box,primitive
from predictive_state_operations import ticks

OLD=-1
def nat(x):return type(x)is int and x>=0
def cell(x):return type(x)is int and x>=OLD
def signed_product(C,L):
    a,b=C;l,h=L;V=(a*l,a*h,b*l,b*h);return min(V),max(V)

@dataclass(frozen=True)
class Invocation:
    role:tuple # actual physical typed operator/role key
    input:int # actual pure structural source cell ID
    exposure:tuple # sorted (output feature-cell ID, fixed positive donor mass)
    chosen:tuple # sorted (cell, directed posterior expected count)
    def __post_init__(self):
        A=tuple((c,F(a))for c,a in self.exposure);C=tuple((c,box(z))for c,z in self.chosen)
        if type(self.role)is not tuple or not nat(self.input)or not A or any(not cell(c)or a<=0 for c,a in A)or tuple(c for c,a in A)!=tuple(sorted({c for c,a in A}))or A[0][0]!=OLD or any(not cell(c)for c,z in C)or tuple(c for c,z in C)!=tuple(sorted({c for c,z in C}))or not {c for c,z in C}<={c for c,a in A}:raise ValueError("actual complete positive prior mapping exposure/old reserve")
        n=sum(a for c,a in A);object.__setattr__(self,"exposure",tuple((c,a/n)for c,a in A));object.__setattr__(self,"chosen",C)

@dataclass(frozen=True)
class Classifier:
    input:object # (actual role key, input structural cell)->physical class int
    output:object # (actual role key, donor structural cell)->physical class int
    cp:bytes # actual paid structural code not analysis IDs
    def __post_init__(self):
        if not callable(self.input)or not callable(self.output)or type(self.cp)is not bytes:raise ValueError("actual pure paid classifier")

@dataclass(frozen=True)
class Offer:
    tickets:tuple # ((physical (role,z), ordered categories, integer row),...)
    jensen:tuple
    cp:bytes
    paid_lower:int # actual full-source proxy baseline + Jensen - complete fee

class Panel:
    def __init__(self,L,bits,expected,cp,source_token,old_token,*,limbs=None,owner_certified=False):
        if owner_certified is not True or not nat(bits)or not nat(expected)or type(cp)is not bytes or source_token is None or old_token is None:raise ValueError("actual complete neutral source posterior scope")
        self.L=SharedLimits(L,limbs);self.O=L;self.H=Arena(L);self.bits=bits;self.S=1<<bits;self.expected=expected;self.cp=cp;self.source_token=source_token;self.old_token=old_token;self.C={};self.U={};self.n=self.uses=0;self.failed=False;self.sealed=False;self.L.check(self.S)
    def close(self):self.failed=True;self.C.clear();self.U.clear();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _add(self,D,k,z,n):
        self.L.charge()
        if k not in D:self.H.add(n)
        l,h=D.get(k,(0,0));a,b=(self.L.mul(x,self.S)for x in z);l+=floor(a);h+=ceil(b);self.L.check(l);self.L.check(h);D[k]=(l,h)
    def event(self,I,*,owner_certified=False):
        if owner_certified is not True or self.failed or self.sealed or self.n>=self.expected or type(I)is not tuple or any(not isinstance(u,Invocation)for u in I):raise ValueError("actual complete raw source posterior event receipts")
        try:
            for u in I:
                self.O.charge(1+len(u.exposure)+len(u.chosen));self.uses+=1
                if len(u.exposure)==1:continue # only old, normalized choice cancels
                for c,a in u.exposure:self.L.check(a)
                # Expected total invocation count = sum selected expected
                # counts over actual successful raw posterior paths.
                n=h=F(0)
                for c,z in u.chosen:
                    a,b=z
                    if not b:continue
                    n=self.L.add(n,a);h=self.L.add(h,b);self._add(self.C,(u.role,u.input,c),z,5)
                if h:self._add(self.U,(u.role,u.input,u.exposure),(n,h),5+2*len(u.exposure))
            self.n+=1
        except BaseException:self.failed=True;raise
    def seal(self):
        if self.failed or self.n!=self.expected:raise ValueError("complete actual source posterior only")
        self.sealed=True;return self
    def _ready(self):
        if self.failed or not self.sealed:raise ValueError("sealed complete actual source neutral panel")
    def residual(self,apply):
        """Exact signed interval derivative at neutral for ANY actual
        perturbation t(x,c)=1+epsilon*apply(role,x,c), finite derivative
        proposal only. Interactions u(x)*v(c) vs direct u=constant."""
        self._ready();L=self.L;lo=hi=F(0)
        for (r,x,c),(a,b)in self.C.items():
            v=F(apply(r,x,c));p,q=(a*v,b*v)if v>=0 else(b*v,a*v);lo=L.add(lo,p);hi=L.add(hi,q)
        for (r,x,A),(a,b)in self.U.items():
            v=F(0)
            for c,p in A:v=L.add(v,L.mul(p,F(apply(r,x,c))))
            p,q=(-b*v,-a*v)if v>=0 else(-a*v,-b*v);lo=L.add(lo,p);hi=L.add(hi,q)
        return floor(lo),ceil(hi) # natural log derivative in grid ticks
    def compile(self,C,*,owner_certified=False):
        self._ready()
        if owner_certified is not True or not isinstance(C,Classifier):raise ValueError("actual complete pure structural classifier replay")
        return Compiled(self,C)

class Compiled:
    def __init__(self,P,C):
        self.P=P;self.classifier=C;self.L=P.L;self.O=P.O;self.H=Arena(P.O);self.valid=False;self.rows={};self.C={};self.U={};self.byrow={}
        try:
            I={};J={};R=defaultdict(set)
            def x(r,c):
                k=r,c
                if k not in I:
                    a=C.input(r,c)
                    if not nat(a):raise ValueError("actual physical input class")
                    self.H.add(3);I[k]=a
                return r,I[k]
            def y(r,c):
                if c==OLD:return OLD
                k=r,c
                if k not in J:
                    a=C.output(r,c)
                    if not nat(a):raise ValueError("actual physical donor class")
                    self.H.add(3);J[k]=a
                return J[k]
            def put(D,k,z,n):
                self.O.charge()
                if k not in D:self.H.add(n)
                a,b=D.get(k,(0,0));a+=z[0];b+=z[1];self.L.check(a);self.L.check(b);D[k]=(a,b)
            for (r,i,A),z in P.U.items():
                k=x(r,i);D={}
                for c,p in A:
                    j=y(r,c);D[j]=self.L.add(D.get(j,F(0)),p)
                V=tuple(sorted(D.items()));R[k].update(D);put(self.U,(k,V),z,4+2*len(V))
            for (r,i,c),z in P.C.items():
                k=x(r,i);j=y(r,c)
                if k not in R or j not in R[k]:raise ValueError("actual chosen count lacks complete exposure support")
                put(self.C,(k,j),z,4)
            for k,S in R.items():
                if OLD not in S:raise ValueError("actual strictly retained old reserve")
                self.H.add(3+len(S));self.rows[k]=tuple(sorted(S))
            # Only actual nonzero exposure incidence; no dense
            # row-category × invocation expansion.
            J={k:{c:i for i,c in enumerate(R)}for k,R in self.rows.items()}
            self.H.add(sum(len(R)+1 for R in self.rows.values()))
            for (k,V),z in self.U.items():
                self.H.add(3+2*len(V));self.byrow.setdefault(k,[]).append((tuple((J[k][c],p)for c,p in V),z))
            self.valid=True
        except BaseException:self.close();raise
    def close(self):self.valid=False;self.rows.clear();self.C.clear();self.U.clear();self.byrow.clear();self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()
    def _ready(self):
        self.P._ready()
        if not self.valid:raise ValueError("actual live regrouped mapping panel")
    def counts(self,k):
        self._ready();S=self.P.S;R=self.rows[k]
        c=tuple(tuple(F(x,S)for x in self.C.get((k,j),(0,0)))for j in R)
        A=tuple((a,tuple(F(x,S)for x in z))for a,z in self.byrow.get(k,()))
        return c,A
    def _dot(self,a,t):
        z=F(0)
        for j,p in a:z=self.L.add(z,self.L.mul(p,t[j]))
        return z
    def jensen(self,k,t):
        self._ready();T=primitive(t);R=self.rows[k];L=self.L
        if len(T)!=len(R)or not all(T):raise ValueError("actual positive support-preserving mapping weights")
        if all(x==1 for x in T):return 0,0
        C,A=self.counts(k);lo=hi=F(0)
        for a,c in zip(T,C):
            z=signed_product(c,ticks(F(a),self.P.bits));lo=L.add(lo,z[0]);hi=L.add(hi,z[1])
        for a,c in A:
            z=signed_product(c,ticks(1/self._dot(a,T),self.P.bits));lo=L.add(lo,z[0]);hi=L.add(hi,z[1])
        return floor(lo),ceil(hi)
    def gradient(self,k,t,j):
        self._ready();T=tuple(t);C,A=self.counts(k);L=self.L;l,h=C[j]
        for a,(p,q)in A:
            x=next((x for i,x in a if i==j),F(0))
            if not x:continue
            v=L.div(L.mul(x,T[j]),self._dot(a,T));l=L.add(l,-L.mul(q,v));h=L.add(h,-L.mul(p,v))
        return l,h
    def coordinate(self,k,j,max_ticket,T=None):
        self._ready();R=self.rows[k];T=(1,)*len(R)if T is None else tuple(T)
        if not nat(j)or j>=len(T)or type(max_ticket)is not int or max_ticket<1 or len(T)!=len(R)or min(T)<1:raise ValueError("actual positive coordinate ticket cap")
        def u(m):V=list(T);V[j]=m;return V
        def root(side):
            a,b=1,max_ticket+1
            while a<b:
                self.O.charge();m=(a+b)//2
                if self.gradient(k,u(m),j)[side]>0:a=m+1
                else:b=m
            return a
        V={T[j],1,max_ticket}
        for i in(root(0),root(1)):V.update(j for j in(i-1,i,i+1)if 1<=j<=max_ticket)
        i=127
        while i<max_ticket:self.O.charge();V.update((i,i+1));i=128*(i+1)-1
        D={primitive(u(i))for i in V if i<=max_ticket}
        return tuple(sorted(((t,self.jensen(k,t))for t in D),key=lambda x:(-x[1][0],sum(x[0]),x[0])))
    def mm(self,k,max_ticket):
        """Simultaneous robust separable MM proposal at neutral.
        -ln(a·u) >= -(a·u-1), so C ln u - sum U a (u-1).
        Use directed C and expected neutral exposure slopes; actual
        Jensen point is authority. Positive physical cap keeps support.
        """
        self._ready();R=self.rows[k];C,A=self.counts(k);L=self.L;K=len(R)
        if type(max_ticket)is not int or max_ticket<1:raise ValueError("actual physical positive ticket cap")
        U=[[F(0),F(0)]for _ in R]
        for a,(lo,hi)in A:
            for j,p in a:
                U[j][0]=L.add(U[j][0],L.mul(lo,p));U[j][1]=L.add(U[j][1],L.mul(hi,p))
        V=[]
        for (c,d),(s,t)in zip(C,U):
            q=F(1)
            if t and c>t:q=L.div(c,t)
            elif s and d<s:q=L.div(d,s)
            V.append(max(F(1,max_ticket),min(F(max_ticket),q)))
        z=sum(V);p=tuple(L.div(x,z)for x in V);n=sum(h for l,h in C)
        # Relative multiplicative rounding of positive u: each
        # actual normalized choice loses at most ln(1+1/(D min p)).
        # D>3 N/(16 min p) gives <8 bits at untruncated resolution.
        D=min(max_ticket,1+floor(F(3,16)*n/min(p)));S={D};a=127
        while a<D:self.O.charge();S.add(a);a=128*(a+1)-1
        T={primitive(tuple(max(1,ceil(d*x))for x in p))for d in S}
        T.add((1,)*K)
        return tuple(sorted(((t,self.jensen(k,t))for t in T),key=lambda x:(-x[1][0],sum(x[0]),x[0])))
    def joint(self,edits):
        self._ready();D=dict(edits)
        if not set(D)<=set(self.rows):raise ValueError("actual physical mapping row edits")
        J=tuple(self.jensen(k,t)for k,t in D.items());return sum(x[0]for x in J),sum(x[1]for x in J)
    def proposals(self,max_ticket):
        """One strongest robust coordinate per actual row, then linked
        simultaneous point. Not all observed/global physical optimum."""
        self._ready();D={}
        for k,R in self.rows.items():
            if len(R)<2:continue
            V=list(self.mm(k,max_ticket))
            for j in range(len(R)):
                l,h=self.gradient(k,(1,)*len(R),j)
                if l>0 or h<0:V.extend(self.coordinate(k,j,max_ticket))
            if V:
                t,J=max(V,key=lambda q:(q[1][0],-sum(q[0])))
                if J[0]>0:D[k]=t
        return tuple(D.items()),self.joint(D)
    def offer(self,edits,materialize,anchor,baseline,*,owner_certified=False):
        """Actual code callback materializes decoded pure classifiers +
        positive row tickets; baseline actual complete raw tick interval
        against same physical anchor. Only lower bounds candidate gain."""
        self._ready();D=dict(edits);J=self.joint(D)
        if owner_certified is not True or not callable(materialize)or type(anchor)is not bytes or len(baseline)!=2 or baseline[0]>baseline[1]:raise ValueError("actual same source baseline/physical classifier materialization")
        T=tuple((k,self.rows[k],primitive(t))for k,t in D.items());cp=materialize(self.classifier,T)
        if type(cp)is not bytes:raise ValueError("actual full decoded candidate CP")
        z=baseline[0]+J[0]-8*self.P.S*(len(cp)-len(anchor));return Offer(T,J,cp,z)

