"""Exact span-source joint generation from nonnegative endpoint factors. No need all next-byte scores during unchanged native span.
Generic rational bit-refinement fallback, dyadic integer tickets when admissible.
"""
from fractions import Fraction as F
from bisect import bisect_left,bisect_right
from collections import defaultdict,Counter
from time import perf_counter
import random,json
from pretrain_architecture_span_compiler_20261231 import Archive
from pretrain_architecture_transducer_span_20261231 import DetMachine,DetSplit,Stoch,starts_local
from pretrain_architecture_dyadic_span_20261231 import pow2
class Picker:
    def __init__(self,weights):
        self.p=[F(0)];self.dy=True;self.scale=1
        for w in weights:
            w=F(w);assert w>=0;self.p.append(self.p[-1]+w);d=w.denominator;self.dy&=(d&(d-1))==0;self.scale=max(self.scale,d)
        if self.dy:self.tickets=[int(a*self.scale)for a in self.p]
        else:self.tickets=None
        self.calls=0;self.refine=0;self.max_bits=0
    def mass(self,lo,hi):return self.p[hi]-self.p[lo]
    def draw(self,rng,lo=0,hi=None):
        if hi is None:hi=len(self.p)-1
        assert 0<=lo<hi<len(self.p) and self.mass(lo,hi)>0
        self.calls+=1
        if self.tickets is not None:
            a,b=self.tickets[lo],self.tickets[hi];q=a+rng.randrange(b-a);j=bisect_right(self.tickets,q,lo,hi+1)-1;self.max_bits=max(self.max_bits,(b-a).bit_length());assert lo<=j<hi;return j
        # Draw a uniform real binary expansion until the dyadic interval lies inside one segment.
        x=0;bits=0;den=1;s=self.p[lo];m=self.mass(lo,hi)
        while True:
            a=s+m*F(x,den);b=s+m*F(x+1,den);i=bisect_right(self.p,a,lo,hi+1)-1
            if i<hi and b<=self.p[i+1]:
                self.refine+=bits;self.max_bits=max(self.max_bits,bits);return i
            x=2*x+rng.getrandbits(1);den*=2;bits+=1
class FactorSampler:
    def __init__(self,I,A,B,C,bounds,components,X,t):
        st=perf_counter();self.h=I.h;self.cc=[c for c in starts_local(I.h,C)if c+len(C)<=t];self.cps=[];self.rr=[];weights=[];T=t-len(C);state=I.walk(A+X+B)
        ends=sorted(e for z,a,b in I.windows(state,1,T-1)for e in I.A[z][a:b]);self.antecedent_count=len(ends);self.visits=0;self.factor_count=0;self.vcells=0
        for ll,fs,_ in components:
            active=[]
            for p0 in ends:
                if p0 not in ll:continue
                l,r=bounds(p0);a,b=ll[p0];lo=max(p0+1,l,a);hi=min(T,r,b)
                if lo<=hi:
                    x=bisect_left(self.cc,lo);y=bisect_right(self.cc,hi)
                    if x<y:active.append((p0,x,y))
            for u,v in fs:
                Q=[(p,x,y,F(u(p)))for p,x,y in active if u(p)>0];self.visits+=len(active)
                if not Q:continue
                P=Picker([v(c)for c in self.cc]);self.vcells+=len(self.cc);f=len(self.cps);self.cps.append(P);self.factor_count+=1
                for p,x,y,z in Q:
                    m=z*P.mass(x,y)
                    if m:self.rr.append((f,p,x,y,z));weights.append(m)
        self.pick=Picker(weights);self.total=self.pick.p[-1];self.preps=perf_counter()-st
    def draw(self,rng):
        if not self.total:return None
        i=self.pick.draw(rng);f,p,l,h,_=self.rr[i];j=self.cps[f].draw(rng,l,h);c=self.cc[j]
        return p,c,self.h[p:c]
    def raw_joint(self):
        # Test/explicit fallback only; not the inference sampler.
        H=defaultdict(F)
        for f,p,l,h,u in self.rr:
            P=self.cps[f]
            for j in range(l,h):
                v=P.mass(j,j+1)
                if v:H[p,self.cc[j]]+=u*v
        return dict(H)
    def cost(self):
        return dict(antecedent_ends=self.antecedent_count,active_nonnegative_factors=self.factor_count,positive_factor_start_records=len(self.rr),factor_end_prefix_cells=self.vcells,actual_start_factor_visits=self.visits,setup_s=self.preps,dyadic_top_picker=bool(self.pick.dy),top_max_ticket_or_refinement_bits=self.pick.max_bits,second_pick_max_bits=max((p.max_bits for p in self.cps),default=0),mean_refine_bits=(self.pick.refine/self.pick.calls if self.pick.calls else None))
def brute(I,A,B,C,bounds,X,t,weight):
    H=I.h;K=A+X+B;Q={}
    for p in range(len(K),t):
        if H[p-len(K):p]!=K:continue
        l,h=bounds(p)
        for c in starts_local(H,C):
            if max(l,p+1)<=c<=min(h,t-len(C)):
                w=weight(p,c)
                if w:Q[p,c]=w
    return Q
def check_bit_picker():
    w=[F(1,3),F(1,7),F(11,21)];P=Picker(w);assert not P.dy and P.p[-1]==1
    n=12;count=[0]*3;rest=0
    for x in range(1<<n):
        a=F(x,1<<n);b=F(x+1,1<<n);i=bisect_right(P.p,a)-1
        if b<=P.p[i+1]:count[i]+=1
        else:rest+=1
    assert rest<=2
    for x,t in zip(count,w):assert F(x,1<<n)<=t<=F(x+rest,1<<n)
    return dict(bits=n,unresolved_cells=rest,exact_lower_counts=count)
def checks():
    raw=b'a|ab!a|ba!a|bc!a|aaa!';I=Archive(raw,0);n=len(raw);r=random.Random(1);A=b'';B=b'|';C=b'!';X=b'a';bounds=lambda p:(p+1,n-1);T={x:[(x+1)%3,x%3,0]for x in set(raw)};D={x:[(x%2,),(1,),(0,)]for x in T};M=DetMachine(T,D);S=DetSplit(raw,M);coef=(1,);term=(0,-1,2)
    P=FactorSampler(I,A,B,C,bounds,S.factorize(0,coef,term,0,()),X,n)
    def wt(p,c):
        z,a=M.run(raw,p,c,0);return pow2(a[0]+term[z])
    Q=brute(I,A,B,C,bounds,X,n,wt);assert P.raw_joint()==Q and P.total==sum(Q.values())
    for _ in range(100):
        p,c,v=P.draw(r);assert (p,c)in Q and v==raw[p:c]
    arcs={x:[(i,j,F(1+(i+j+x)%3,3),(int(i==j),))for i in range(2)for j in range(2)]for x in set(raw)};M=Stoch(arcs,2,(1,));l=[F(1,2)]*2;z=[F(1),F(2,3)]
    P1=FactorSampler(I,A,B,C,bounds,M.factorize(raw,l,z,()),X,n)
    Q1=brute(I,A,B,C,bounds,X,n,lambda p,c:M.brute_span(raw,p,c,l,z)[0]);assert Q1==P1.raw_joint()and P1.total==sum(Q1.values())
    for _ in range(100):
        p,c,v=P1.draw(r);assert (p,c)in Q1 and v==raw[p:c]
    assert FactorSampler(I,A,B,C,bounds,S.factorize(0,coef,term,0,()),b'unknown',n).draw(r)is None
    return dict(deterministic_joint_pairs=len(Q),stochastic_joint_pairs=len(Q1),det=P.cost(),stoch=P1.cost(),rational_bit_prefix_control=check_bit_picker())
def bench():
    raw=b'aaab'*256;I=Archive(raw,0);T={97:[1,2,0],98:[0,0,0]};C={97:[(1,),(0,),(2,)],98:[(0,),(1,),(1,)]};M=DetMachine(T,C);st=perf_counter();S=DetSplit(raw,M);s0=perf_counter()-st;P=FactorSampler(I,b'',b'a',b'b',lambda p:(p+1,len(raw)-1),S.factorize(0,(1,),(0,-1,1),0,()),b'a',len(raw));n=1000;R=random.Random(4);st=perf_counter();b=0
    for i in range(n):
        p,c,v=P.draw(R);b+=len(v)
    return dict(**P.cost(),split_summary_prep_s=s0, draws=n,actual_emitted_raw_bytes=b,draw_and_payload_copy_s=perf_counter()-st,scope='synthetic fixed-query sampler timing only, not general generation/token throughput')
if __name__=='__main__':print(json.dumps(dict(checks=checks(),bench=bench()),sort_keys=True))
