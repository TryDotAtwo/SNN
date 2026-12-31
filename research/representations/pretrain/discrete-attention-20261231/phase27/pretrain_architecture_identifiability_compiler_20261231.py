"""Exact observation-order compiler for a finite raw Markov source vs its prefix-filter projection.
Use immutable stochastic kernels and positive raw conditional denominators. No data needed for exact tests.
A declared finite public causal controller q advances deterministically on raw symbol a.
M[q,a][j][s][s'] = coefficient of theta^j in P_theta(a,s'|s,q), q' supplied by delta.
"""
from fractions import Fraction as F
from collections import deque
from time import perf_counter
import json
def tidy(v):return {i:x for i,x in v.items() if x}
def add(v,k,x):
    if x:v[k]=v.get(k,0)+x
class Machine:
    def __init__(self,delta,M,initial,q0=0):
        self.delta=delta;self.M=M;self.alpha=list(map(F,initial));self.q0=q0;self.n=n=len(initial);self.qs=sorted(set(q for q,a in M));self.abc=sorted(set(a for q,a in M));assert sum(initial)==1 and min(initial)>=0
        self.d=max(len(z)-1 for z in M.values());self.N=len(self.qs)*n*n;self.bound=self.N*self.d # initial independent theta, maximum emission/transition degree d
        self.moves={};self.read={}
        for q in self.qs:
            for a in self.abc:
                L=M[q,a];assert 0<=delta[q,a]<len(self.qs)
                for j,A in enumerate(L):
                    assert len(A)==n and all(len(row)==n for row in A)
                    for s,row in enumerate(A):
                        if j==0:assert min(row)>=0 and sum(row)>0
                        self.moves[q,a,j,s]=[(u,F(v)) for u,v in enumerate(row) if v];self.read[q,a,j,s]=sum(row)
            for s in range(n):
                for j in range(self.d+1):assert sum(self.read.get((q,a,j,s),0) for a in self.abc)==(j==0)
        # For affine kernels, a simple exact positivity certificate on [-1,1], allowing endpoint zero.
        if self.d<=1:
            for A in M.values():
                if len(A)==2:assert all(v>=abs(w) for x,y in zip(*A) for v,w in zip(x,y))
    def init(self):return {(0,self.q0,s,r):a*b for s,a in enumerate(self.alpha) for r,b in enumerate(self.alpha) if a*b}
    def advance(self,v,a,K):
        w={}
        for (l,q,s,r),val in v.items():
            t=self.delta[q,a]
            for j in range(min(self.d,K-l)+1):
                for u,b in self.moves.get((q,a,j,s),()):
                    for k,c in self.moves.get((q,a,0,r),()):add(w,(l+j,t,u,k),val*b*c)
        return tidy(w)
    def output(self,v,a,K):
        out=[F(0)]*(K+1)
        for (l,q,s,r),val in v.items():
            for j in range(min(self.d,K-l)+1):
                out[l+j]+=val*(self.read.get((q,a,j,s),0)-self.read.get((q,a,j,r),0))
        return out
    def panel(self,K):
        """If residual nonzero through K returns shortest raw string in LENGTH, not guaranteed lexicographic; else exact all-input zero through K."""
        queue=deque([((),self.init())]);basis={};expanded=0;big=0
        while queue:
            word,v=queue.popleft()
            for a in self.abc:
                z=self.output(v,a,K);k=next((k for k,h in enumerate(z) if h),None)
                if k is not None:return dict(equal=False,degree=k,raw_word=word+(a,),cross_coefficient=str(z[k]),basis=len(basis),expanded=expanded,peak_numden_bits=big)
            # Sparse row echelon over Q; reductions only decide independence. Always enqueue ORIGINAL row successors with their actual witness words.
            w=v.copy()
            while w:
                p=min(w);u=w[p]
                if p not in basis:
                    row={j:x/u for j,x in w.items()};basis[p]=row
                    big=max(big,max(max(x.numerator.bit_length(),x.denominator.bit_length())for x in row.values()));break
                for j,x in basis[p].items():add(w,j,-u*x)
                w=tidy(w)
            if not w:continue
            expanded+=1
            for a in self.abc:queue.append((word+(a,),self.advance(v,a,K)))
        return dict(equal=True,basis=len(basis),expanded=expanded,peak_numden_bits=big)
    def identify(self):
        # Adaptive degree escalation followed by monotone bisection, with an ALL-ORDER polynomial degree ceiling.
        cap=self.bound;k=0;prev=-1;log=[]
        while True:
            z=self.panel(k);log.append([k,z['equal'],z['expanded']])
            if not z['equal']:break
            if k==cap:return {'all_orders_equal':True,'finite_degree_certificate':cap,'probes':log,'proof_rank':z['basis']}
            prev=k;k=min(cap,1 if k==0 else 2*k)
        hi=k
        while hi-prev>1:
            mid=(hi+prev)//2;a=self.panel(mid);log.append([mid,a['equal'],a['expanded']])
            if a['equal']:prev=mid
            else:hi=mid;z=a
        if hi!=k and z['degree']!=hi:z=self.panel(hi)
        assert z['degree']==hi
        return {'all_orders_equal':False,'first_order':hi,'shortest_raw_witness':z['raw_word'],'cross_coefficient':z['cross_coefficient'],'finite_degree_certificate':cap,'terminal_basis':z['basis'],'peak_numden_bits_final':z['peak_numden_bits'],'probes':log}
def mat(t):return [[F(x) for x in row] for row in t]
def examples():
    q=F(1,4);h=F(1,2);lam=h
    # Stateful HMM: after W reset alive; C survives with lambda if alive. Frozen law has infinite Hankel rank for each theta!=0.
    A=Machine({(0,a):0 for a in 'CW'},{(0,'C'):[mat([[h*lam,h*(1-lam)],[0,h]]),mat([[q*lam,q*(1-lam)],[0,0]])],(0,'W'):[mat([[h,0],[h,0]]),mat([[-q,0],[0,0]])]},[1,0])
    # Fully redundant source: each observed y resets the state distribution, irrespective of the prior/tilt. Different next laws by state still allowed.
    M={}
    for a,reset,z in [('C',[h,h],q),('W',[q,1-q],-q)]:
        M[0,a]=[mat([[h*x for x in reset],[h*x for x in reset]]),mat([[z*x for x in reset],[0,0]])]
    B=Machine({(0,a):0 for a in 'CW'},M,[1,0])
    return A,B
def signed_cycle(K):
    # Known position in a K step cycle; one hidden mutable sign. In first K-1 steps a fair hidden sign b updates s'=s*b and gives emitter (1+theta*y*b)/2.
    # Last step reads s, then resets +. Raw null symbols are all unbiased. Ordering -1,+1 reused for symbols and state coordinates.
    h=F(1,2);q=F(1,4);S=(-1,1);M={};d={}
    for i in range(K):
        for y in S:
            d[i,y]=(i+1)%K
            if i<K-1:M[i,y]=[mat([[q,q],[q,q]]),mat([[q*y*s*u for u in S]for s in S])]
            else:M[i,y]=[mat([[0,h],[0,h]]),mat([[0,h*y*s]for s in S])]
    return Machine(d,M,[0,1])
if __name__=='__main__':
    st=perf_counter();A,B=examples();res={'survival':A.identify(),'redundant_writes':B.identify()}
    for K in (3,5,8):res['signed_cycle_'+str(K)]=signed_cycle(K).identify()
    assert res['survival']['first_order']==2 and len(res['survival']['shortest_raw_witness'])==3
    assert res['redundant_writes']['all_orders_equal']
    for k in (3,5,8):assert res['signed_cycle_'+str(k)]['first_order']==len(res['signed_cycle_'+str(k)]['shortest_raw_witness'])==k
    res['wall_seconds']=perf_counter()-st
    print(json.dumps(res,sort_keys=True))
