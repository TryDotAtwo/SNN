"""Exact APX1 lazy FULL-law reveal with all provider evidence/current state.
This adapter does not pretend state updates are free to skip. Observed
PPM factor computed directly via exclusion, full law only when greedy
margin certificate requires it.
"""
from fractions import Fraction as F
from collections import Counter
from math import gcd,lcm
import math
from program_mixture_deploy import PPM,Decoder as Original
from lazy_provider import cert
import shared_decode as C

class PPMScalar(PPM):
    def factor(self,y):
        """Exact realized symbol probability without materializing 256-vector.
        Same longest context, exclusion/escape and capped arena semantics.
        """
        assert 0<=y<256
        live=(1<<256)-1;R=F(1);target=1<<y;K=256
        for p in reversed(self.path()):
            i=self.r[p][1];seen=0;n=d=c=0
            while i:
                a,b,x=self.r[i];bit=1<<x
                if live&bit:
                    seen|=bit;n+=b;d+=1
                    if bit==target:c=b
                i=a
            if not d:continue
            den=n+(0 if d==K else d)
            if c:return R*F(c,den)
            # target remains live because it was not in this context.
            assert live&target and d<K
            R*=F(d,den);live^=seen;K-=d
        assert K>0 and live&target
        return R/K
    def sparse_law(self):
        """Exact exceptions + common uniform residual, no dense fill."""
        live=(1<<256)-1;R=F(1);K=256;P={}
        for p in reversed(self.path()):
            i=self.r[p][1];z={};mask=0
            while i:
                a,b,c=self.r[i]
                if live&(1<<c):z[c]=b;mask|=1<<c
                i=a
            if not z:continue
            d=len(z);n=sum(z.values());den=n+(0 if d==K else d)
            for y,c in z.items():P[y]=R*F(c,den)
            live^=mask;K-=d
            if not K:break
            R*=F(d,den)
        u=R/K if K else F(0)
        assert sum(P.values())+K*u==1
        return u,P
    def universal_floor(self,t):
        # Root has at most t counts; each context <=t, <=order+1 levels.
        # Every used escape/seen factor >=1/(t+256), fallback >=1/256.
        return F(1,256*(t+256)**(self.D+1))

class Decoder(Original):
    def __init__(self,cp):
        self.base_cache={};super().__init__(cp)
    def reset(self):
        super().reset()
        self.P={j:PPMScalar(a,b)for j,(a,g,b)in enumerate(self.E)if g==2}
        self.ppm_cache={};self.log=Counter()
    def raw_base(self):
        q=self.q()
        if q not in self.base_cache:
            B=tuple(C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.state]])))
            self.base_cache[q]=(B,tuple(sorted(range(256),key=lambda y:(-B[y],y))))
        return self.base_cache[q]
    def scales(self):
        q=self.q();W=self.W.get(q,self.prior);R={}
        for j,(a,g,b) in enumerate(self.E):
            if g==2:continue
            s=max(0,-a,0 if g==0 else -b);A=1<<(a+s);G=0 if g==0 else 1<<(b+s)
            d=A+(self.N[q]<<s)+G*self.t
            R[j]=(A,1<<(64+s),G<<64,d)
        M=lcm(*(r[3]for r in R.values()))
        return q,W,R,M
    def coeff(self):
        q,W,R,M=self.scales()
        Z=[0,0,0]
        for j,r in R.items():
            z=W[j]*(M//r[3])
            for i in range(3):Z[i]+=z*r[i]
        return q,W,tuple(Z),M<<64
    def count_score(self,q,Z,B,y):
        A,L,G=Z;return A*B[y]+L*self.C[q][y]+G*self.Y[y]
    def ppm_law(self,j):
        if j not in self.ppm_cache:
            self.ppm_cache[j]=self.P[j].law();self.log['ppm_full_laws']+=1
        return self.ppm_cache[j]
    def count_candidate_set(self,q,Z,order):
        # Margin needs top two, not merely top winner among unseen symbols.
        A,L,G=Z
        S=set(self.C[q])if L else set()
        if G:S.update(self.Y)
        n=0
        for y in order:
            if y not in S:S.add(y);n+=1
            if n==2:break
        return sorted(S)
    def greedy(self):
        q,W,Z,d=self.coeff();B,order=self.raw_base();remain=set(self.P)
        U=sum(W[j]for j in remain)
        S=self.count_candidate_set(q,Z,order)
        vals=[self.count_score(q,Z,B,y)for y in S]
        k=cert(vals,U*d);self.log['count_candidates']+=len(S)
        if k is not None:
            self.log['cert_without_ppm_law']+=1;self.log['omitted_ppm_laws']+=len(remain)
            return S[k]
        # No guessed lower/top scores. Add exact provider laws one-by-one.
        v=[self.count_score(q,Z,B,y)for y in range(256)];self.log['dense_readouts']+=1
        while remain:
            j=max(remain,key=lambda j:W[j]);remain.remove(j);U-=W[j]
            z,e=self.ppm_law(j);M=lcm(d,e)
            v=[a*(M//d)+W[j]*b*(M//e)for a,b in zip(v,z)];d=M
            k=cert(v,U*d)
            if k is not None:
                self.log['cert_after_reveal']+=1;self.log['omitted_ppm_laws']+=len(remain)
                return k
        assert False,"exact full mixture cannot remain undecided"
    def exact(self):
        q,W,Z,d=self.coeff();B,_=self.raw_base()
        v=[self.count_score(q,Z,B,y)for y in range(256)]
        for j in self.P:
            z,e=self.ppm_law(j);M=lcm(d,e)
            v=[a*(M//d)+W[j]*b*(M//e)for a,b in zip(v,z)];d=M
        d*=sum(W);assert sum(v)==d and min(v)>0;return v,d
    def observe(self,y):
        q,W,R,_=self.scales();B,_=self.raw_base();P=[]
        for j in range(len(W)):
            if j in self.P:
                if j in self.ppm_cache:
                    v,d=self.ppm_cache[j];p=F(v[y],d);self.log['cached_ppm_factors']+=1
                else:p=self.P[j].factor(y);self.log['ppm_scalar_factors']+=1
            else:
                A,L,G,d=R[j];p=F(A*B[y]+L*self.C[q][y]+G*self.Y[y],d<<64)
            P.append(p)
        M=lcm(*(p.denominator for p in P));z=[w*p.numerator*(M//p.denominator)for w,p in zip(W,P)]
        g=gcd(*z);self.W[q]=[x//g for x in z]
        self.maxbits=max(self.maxbits,max(x.bit_length()for x in self.W[q]))
        self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
        for p in self.P.values():p.observe(y);self.log['ppm_state_updates']+=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.ppm_cache.clear();self.cached=None
    def step(self):
        y=self.greedy();self.observe(y);return y

class SparseDecoder(Decoder):
    """Exact PPM uniform+exception compilation. Full vector not needed even
    when every PPM provider's law is revealed. lazy=False is strong matched
    always-sparse-law readout; lazy=True optional robust omission."""
    def __init__(self,cp,lazy=True):
        self.lazy=lazy;super().__init__(cp)
    def reset(self):
        super().reset();self.sparse_cache={}
    def ppm_sparse(self,j):
        if j not in self.sparse_cache:
            self.sparse_cache[j]=self.P[j].sparse_law();self.log['ppm_sparse_laws']+=1
            self.log['ppm_exception_cells']+=len(self.sparse_cache[j][1])
        return self.sparse_cache[j]
    def aggregate(self,greedy):
        q,W,Z,d=self.coeff();B,order=self.raw_base();remain=set(self.P)
        U=sum(W[j]for j in remain);delta={};u0=0
        while True:
            if greedy and (self.lazy or not remain):
                A,L,G=Z;S=set(self.C[q])if L else set()
                if G:S.update(self.Y)
                S.update(delta)
                o=order if A else range(256);n=0
                for y in o:
                    if y not in S:S.add(y);n+=1
                    if n==2:break
                S=sorted(S)
                v=[self.count_score(q,Z,B,y)+delta.get(y,0)for y in S]
                k=cert(v,U*d);self.log['sparse_candidate_cells']+=len(S)
                if k is not None:
                    self.log['sparse_omitted_laws']+=len(remain)
                    return S[k]
            if not remain:break
            j=max(remain,key=lambda j:W[j]);remain.remove(j);U-=W[j]
            u,P=self.ppm_sparse(j);x=W[j]*u
            V={y:W[j]*(z-u)for y,z in P.items()if z!=u}
            M=lcm(d,x.denominator,*(z.denominator for z in V.values()))
            g=M//d;Z=tuple(z*g for z in Z);u0=u0*g+int(x*M)
            delta={y:z*g for y,z in delta.items()}
            for y,z in V.items():delta[y]=delta.get(y,0)+int(z*M)
            delta={y:z for y,z in delta.items()if z};d=M
        assert not greedy
        return q,W,Z,d,B,delta,u0
    def greedy(self):return self.aggregate(True)
    def exact(self):
        q,W,Z,d,B,T,u=self.aggregate(False)
        v=[self.count_score(q,Z,B,y)+T.get(y,0)+u for y in range(256)]
        d*=sum(W);assert sum(v)==d and min(v)>0;return v,d
    def observe(self,y):
        q,W,R,_=self.scales();B,_=self.raw_base();P=[]
        for j in range(len(W)):
            if j in self.P:
                if j in self.sparse_cache:
                    u,V=self.sparse_cache[j];p=V.get(y,u);self.log['cached_sparse_factors']+=1
                else:p=self.P[j].factor(y);self.log['ppm_scalar_factors']+=1
            else:
                A,L,G,d=R[j];p=F(A*B[y]+L*self.C[q][y]+G*self.Y[y],d<<64)
            P.append(p)
        M=lcm(*(p.denominator for p in P));z=[w*p.numerator*(M//p.denominator)for w,p in zip(W,P)]
        g=gcd(*z);self.W[q]=[x//g for x in z]
        self.maxbits=max(self.maxbits,max(x.bit_length()for x in self.W[q]))
        self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
        for p in self.P.values():p.observe(y);self.log['ppm_state_updates']+=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.sparse_cache.clear();self.ppm_cache.clear();self.cached=None

