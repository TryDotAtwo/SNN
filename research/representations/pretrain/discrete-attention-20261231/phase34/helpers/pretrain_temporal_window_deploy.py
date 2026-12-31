"""Actual APX1 g3 temporal decoder: shared age ring/postings, exact sparse
multi-window histogram coefficient contraction, same primitive posterior W.
No raw corpus used.
"""
from fractions import Fraction as F
from collections import Counter
from math import gcd,lcm
from temporal_mixture_deploy import Decoder as Original
from temporal_positions import RingCounters,PostingIndex
from lazy_apx import PPMScalar
from lazy_provider import cert
import shared_decode as C

class Decoder(Original):
    def __init__(self,cp,backend='auto',plan_choice=None,lazy_ppm=False):
        assert backend in ('auto','counter','postings')
        # Fixed CP, every temporal factor queried each actual byte. Shared
        # counters are normal exact path; measured/cap planner can choose
        # postings or caller may need arbitrary interval queries.
        self.mode=(plan_choice or 'counter')if backend=='auto'else backend
        assert self.mode in ('counter','postings')
        self.lazy_ppm=lazy_ppm;self.base_cache={};super().__init__(cp)
    def reset(self):
        super().reset()
        self.P={j:PPMScalar(a,b)for j,(a,g,b)in enumerate(self.E)if g==2}
        self.bands=tuple(dict.fromkeys((1,b)for a,g,b in self.E if g==3))
        H=max((r for l,r in self.bands),default=0)
        self.age=RingCounters(self.bands)if self.mode=='counter'else PostingIndex(H)
        self.Win={} # no per-window duplicate raw deques
        self.ppm_cache={};self.hist_cache=None;self.log=Counter()
    def raw_base(self):
        q=self.q()
        if q not in self.base_cache:
            B=tuple(C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.state]])))
            self.base_cache[q]=(B,tuple(sorted(range(256),key=lambda y:(-B[y],y))))
        return self.base_cache[q]
    def hists(self,q):
        if self.hist_cache is None:
            V=self.age.multi_hist(q,self.bands)
            self.hist_cache={r:v for (l,r),v in zip(self.bands,V)}
            self.log['distinct_window_hist_reads']+=len(V)
        return self.hist_cache
    def scales(self,q,realized=None):
        W=self.W.get(q,self.prior);R={};V={}
        if realized is None:
            V=self.hists(q)
        else:
            for l,r in self.bands:
                if self.hist_cache is not None:
                    n,h=self.hist_cache[r];V[r]=(n,h.get(realized,0))
                else:V[r]=self.age.scalar(q,realized,l,r);self.log['distinct_window_scalar_reads']+=1
        for j,(a,g,b)in enumerate(self.E):
            if g==2:continue
            s=max(0,-a,-b if g==1 else 0);A=1<<(a+s);G=0 if g!=1 else 1<<(b+s)
            n=V[b][0]if g==3 else self.N[q]
            d=A+(n<<s)+G*self.t
            R[j]=(A,1<<(64+s),G<<64,d,b if g==3 else None)
        return W,R,V
    def base_scores(self):
        q=self.q();B,order=self.raw_base();W,R,V=self.scales(q);M=lcm(*(r[3]for r in R.values()))
        A=G=0;L=Counter()
        for j,(a,l,g,d,window)in R.items():
            z=W[j]*(M//d);A+=a*z;G+=g*z;L[window]+=l*z
        D=Counter()
        for window,x in L.items():
            src=self.C[q]if window is None else V[window][1]
            for y,n in src.items():
                if n:D[y]+=x*n;self.log['count_exception_updates']+=1
        if G:
            for y,n in self.Y.items():
                if n:D[y]+=G*n;self.log['count_exception_updates']+=1
        return q,W,A,dict(D),M<<64,B,order
    def ppm(self,j):
        if j not in self.ppm_cache:
            self.ppm_cache[j]=self.P[j].sparse_law();self.log['ppm_sparse_laws']+=1
        return self.ppm_cache[j]
    def aggregate(self,greedy):
        q,W,A,D,d,B,order=self.base_scores();unknown=set(self.P);U=sum(W[j]for j in unknown);c0=0
        while True:
            if greedy and (self.lazy_ppm or not unknown):
                S=set(D);o=order if A else range(256);n=0
                for y in o:
                    if y not in S:S.add(y);n+=1
                    if n==2:break
                S=sorted(S);v=[A*B[y]+D.get(y,0)for y in S]
                z=cert(v,U*d);self.log['sparse_candidate_cells']+=len(S)
                if z is not None:
                    self.log['omitted_ppm_laws']+=len(unknown)
                    return S[z]
            if not unknown:break
            j=max(unknown,key=lambda j:W[j]);unknown.remove(j);U-=W[j]
            u,P=self.ppm(j);c=W[j]*u;V={y:W[j]*(x-u)for y,x in P.items()if x!=u}
            M=lcm(d,c.denominator,*(v.denominator for v in V.values()));z=M//d
            A*=z;c0=c0*z+int(c*M);D={y:v*z for y,v in D.items()}
            for y,v in V.items():D[y]=D.get(y,0)+int(v*M)
            D={y:v for y,v in D.items()if v};d=M
        assert not greedy
        return W,A,D,d,B,c0
    def greedy(self):return self.aggregate(True)
    def exact(self):
        W,A,D,d,B,c=self.aggregate(False);v=[A*b+D.get(y,0)+c for y,b in enumerate(B)];d*=sum(W)
        assert sum(v)==d and min(v)>0;return v,d
    def observe(self,y):
        q=self.q();B,_=self.raw_base();W,R,V=self.scales(q,y);P=[]
        for j in range(len(W)):
            if j in self.P:
                if j in self.ppm_cache:u,Z=self.ppm_cache[j];p=Z.get(y,u)
                else:p=self.P[j].factor(y);self.log['ppm_scalar_factors']+=1
            else:
                A,L,G,d,window=R[j];c=self.C[q][y]if window is None else V[window][1]
                p=F(A*B[y]+L*c+G*self.Y[y],d<<64)
            P.append(p)
        M=lcm(*(p.denominator for p in P));v=[w*p.numerator*(M//p.denominator)for w,p in zip(W,P)]
        z=gcd(*v);self.W[q]=[x//z for x in v];self.maxbits=max(self.maxbits,max(x.bit_length()for x in self.W[q]))
        self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
        for p in self.P.values():p.observe(y)
        self.age.observe(q,y)
        self.state=int(self.ac['go'][self.state,y]);self.t+=1
        assert self.t==self.age.t
        self.ppm_cache.clear();self.cached=None;self.hist_cache=None
    def step(self):
        y=self.greedy();self.observe(y);return y
    def ledger(self):
        return dict(self.log,mode=self.mode,window_ledger=dict(self.age.log),window_footprint=self.age.footprint(),max_projective_bits=self.maxbits)
