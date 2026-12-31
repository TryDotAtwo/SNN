"""AEX1 compatible decision-directed exact greedy adapter.
Same CGM Moore state, shared local/global count semantics, persistent expert
prior. Raw corpus not used. exact() explicitly materializes full exact law.
"""
from fractions import Fraction as F
from collections import Counter
from math import lcm
import struct,math
import shared_decode as C
from expert_dyadic import Arithmetic
from expert_odds import State,coefs,contrast,grouped_coeff,merge_log

def coeff_rows(s,pi,N):
    return tuple((p*a/(a+s.runs.n+b*N),p/(a+s.runs.n+b*N),p*b/(a+s.runs.n+b*N))
                 for p,(a,b)in zip(pi,s.E))
def basis(s,Y,y):
    return s.runs.B[y],F(s.runs.c[y]),F(Y[y])
def candidates(s,pi,Y,order):
    use_global=any(p and b for p,(a,b)in zip(pi,s.E))
    S={y for y,c in enumerate(s.runs.c)if c or(use_global and Y[y])}
    unseen=next((y for y in order if y not in S),None)
    if unseen is not None:S.add(unseen)
    return tuple(sorted(S))
def exact_coeff(s,pi,N,W,normalize=False):
    R=coeff_rows(s,pi,N);z=tuple(sum(w*r[k]for w,r in zip(W,R))for k in range(3))
    if normalize:
        t=sum(w*p for w,p in zip(W,pi));z=tuple(x/t for x in z)
    return z
def exact_winner(s,pi,N,Y,I,W):
    A,B,G=exact_coeff(s,pi,N,W)
    return max(I,key=lambda y:(A*s.runs.B[y]+B*s.runs.c[y]+G*Y[y],-y))
def native_try(s,pi,N,Y,I,A,group=False):
    R=coeff_rows(s,pi,N)
    if group:
        J,W=grouped_coeff(s.boxes,s.make_keys(),A)
        R=tuple(tuple(sum(R[j][k]for j in g)for k in range(3))for g in J)
    else:W=s.boxes
    B=tuple(coefs(W,[r[k]for r in R],A)for k in range(3))
    H={y:basis(s,Y,y)for y in I}
    Ybox={y:coefs(B,H[y],A)for y in I}
    w=max(I,key=lambda y:(Ybox[y].lo,-y))
    def judgement(p,n,w,y):
        if p.lo>n.hi or (w<y and p.lo>=n.hi):return 1
        if p.hi<n.lo or (y<w and p.hi<=n.lo):return -1
        return 0
    while True:
        better=None;unknown=False
        for y in I:
            if y==w:continue
            d=tuple(a-b for a,b in zip(H[w],H[y]))
            p,n=contrast(B,d,A);v=judgement(p,n,w,y)
            if not v:
                # Common odds shared across three coefficients, tighter than
                # treating their uncertain intervals as independent.
                d=[sum(a*b for a,b in zip(r,d))for r in R]
                p,n=contrast(W,d,A);v=judgement(p,n,w,y)
                A.log['shared_expert_rivals']+=1
            if v<0:better=y;break
            if not v:unknown=True
        if better is not None:w=better;continue
        return None if unknown else w

def native_greedy(s,pi,N,Y,order,auto=True):
    I=candidates(s,pi,Y,order);L=s.log
    L['native_greedy_calls']+=1;L['candidate_cells']+=len(I);L['dense_alphabet_cells']+=len(s.runs.B)
    # If exact projective points and expansion already fits declared
    # mantissa width, direct exact three-coefficient read is cheaper in
    # width than rebuilding intervals; no large exponent materialization.
    if auto and all(v.point()and v.lo.m.bit_length()+abs(v.lo.e)<=s.p for v in s.boxes):
        y=exact_winner(s,pi,N,Y,I,tuple(v.lo.value()for v in s.boxes))
        L['native_exact_small']+=1;return y,'exact_small'
    A=Arithmetic(s.p);y=native_try(s,pi,N,Y,I,A);merge_log(L,A.log)
    if y is not None:L['native_bounded_winner']+=1;return y,'bounded'
    s.make_keys()
    while True:
        A=Arithmetic(s.p);y=native_try(s,pi,N,Y,I,A,True);merge_log(L,A.log)
        if y is not None:L['native_grouped_winner']+=1;return y,'grouped'
        if not s.refine():break
    y=exact_winner(s,pi,N,Y,I,s.exact_odds());L['native_exact_fallback']+=1
    return y,'exact_fallback'

class Decoder:
    """Drop-in AEX1 reset/observe/step/exact. Exact byte distribution
    expressed with a common integer denominator, not necessarily same gauge
    as original unbounded decoder. Certified greedy needs only three
    coefficient contrasts, not calling exact().
    """
    def __init__(self,cp,p=64,auto=True):
        assert cp[:4]==b'IAC1';n,=struct.unpack_from('<I',cp,4);r,G=C.parse(cp[8:8+n]);self.ac,self.stats=C.compile_ac(r,G);self.K=len(self.ac['go'])+1
        m=cp[8+n:];assert m[:4]==b'AEX1';J,=struct.unpack_from('<H',m,4);k=6;E=[];pi=[]
        for _ in range(J):
            a,g=struct.unpack_from('<hB',m,k);k+=3;b=None
            if g:
                assert g==1;b,=struct.unpack_from('<h',m,k);k+=2
            z,=struct.unpack_from('<H',m,k);k+=2
            E.append((F(2)**a,F(0)if b is None else F(2)**b));pi.append(F(z,256))
        assert k==len(m)and sum(pi)==1 and min(pi)>0
        self.E=tuple(E);self.prior=tuple(pi);self.p=p;self.auto=auto;self.base_cache={};self.reset()
    def reset(self):
        self.state=self.ac['root'];self.t=0;self.Y=[0]*256;self.S={};self.methods=Counter()
    def q(self):return self.K-1 if not self.t else self.state
    def here(self):
        q=self.q()
        if q not in self.base_cache:
            B=tuple(C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.state]])))
            assert min(B)>0 and sum(B)==1<<64
            order=tuple(sorted(range(256),key=lambda y:(-B[y],y)))
            self.base_cache[q]=(B,order)
        B,order=self.base_cache[q]
        if q not in self.S:self.S[q]=State(tuple(F(x,1<<64)for x in B),self.E,self.p)
        return self.S[q],B,order
    def observe(self,y):
        s,B,o=self.here();s.observe(y,self.t,self.Y,verify_counts=False)
        self.Y[y]+=1;self.state=int(self.ac['go'][self.state,y]);self.t+=1
    def greedy(self):
        s,B,o=self.here();y,m=native_greedy(s,self.prior,self.t,self.Y,o,self.auto);self.methods[m]+=1;return y
    def step(self):
        y=self.greedy();self.observe(y);return y
    def exact(self):
        s,B,o=self.here();a,b,g=exact_coeff(s,self.prior,self.t,s.exact_odds(),True);a/=1<<64
        D=lcm(a.denominator,b.denominator,g.denominator)
        A,L,G=(int(x*D)for x in (a,b,g))
        v=[A*z+L*c+G*y for z,c,y in zip(B,s.runs.c,self.Y)]
        assert sum(v)==D and min(v)>0
        return v,D
    def ledger(self):
        L=Counter()
        for s in self.S.values():merge_log(L,s.log)
        F0=[s.footprint()for s in self.S.values()]
        return {'methods':dict(self.methods),'states_visited':len(self.S),'base_rows_cached':len(self.base_cache),
                'source_bytes':self.t,'run_rows':sum(v['denominator_runs']+v['numerator_runs']for v in F0),
                'mantissa_max':max((v['mantissa_max']for v in F0),default=0),
                'exponent_bits_max':max((v['exponent_bits_max']for v in F0),default=0),
                'max_declared_precision':max((v['declared_p']for v in F0),default=self.p),
                'operation_ledger':dict(L)}

# Strong same-readout comparator: exact growing integer projective state,
# but no artificial full J*256 vector requirement. Source parser unchanged.
from expert_mixture_deploy import Decoder as Original
class ExactNative(Original):
    def __init__(self,cp):
        self.base_cache={};super().__init__(cp)
    def reset(self):
        super().reset();self.candidate_cells=0
    def raw_base(self):
        q=self.q()
        if q not in self.base_cache:
            B=tuple(C.numerators(bytes(self.ac['bos']if not self.t else self.ac['oq'][self.ac['out'][self.state]])))
            self.base_cache[q]=(B,tuple(sorted(range(256),key=lambda y:(-B[y],y))))
        return self.base_cache[q]
    def scales(self):
        q=self.q();W=self.W.get(q,self.prior);R=[]
        for a,b in self.E:
            s=max(0,-a,0 if b is None else -b);A=1<<(a+s);G=0 if b is None else 1<<(b+s)
            den=A+(self.N[q]<<s)+G*self.t
            R.append((A,1<<(64+s),G<<64,den))
        M=lcm(*(r[3]for r in R));return q,W,R,M
    def coeff(self):
        q,W,R,M=self.scales()
        scale=[w*(M//r[3])for w,r in zip(W,R)]
        A,L,G=(sum(w*r[k]for w,r in zip(scale,R))for k in range(3))
        return q,A,L,G,sum(W)*(M<<64)
    def greedy(self):
        q,A,L,G,_=self.coeff();B,order=self.raw_base()
        S=set(self.C[q])
        if G:S.update(self.Y)
        y=next((y for y in order if y not in S),None)
        if y is not None:S.add(y)
        self.candidate_cells+=len(S)
        return max(S,key=lambda y:(A*B[y]+L*self.C[q][y]+G*self.Y[y],-y))
    def exact(self):
        q,A,L,G,d=self.coeff();B,_=self.raw_base()
        v=[A*b+L*self.C[q][y]+G*self.Y[y]for y,b in enumerate(B)]
        assert sum(v)==d and min(v)>0;return v,d
    def observe(self,y):
        q,W,R,M=self.scales();B,_=self.raw_base()
        v=[w*(A*B[y]+L*self.C[q][y]+G*self.Y[y])*(M//d)for w,(A,L,G,d)in zip(W,R)]
        g=math.gcd(*v);v=[x//g for x in v];self.W[q]=v
        self.maxbits=max(self.maxbits,max(x.bit_length()for x in v))
        self.N[q]+=1;self.C[q][y]+=1;self.Y[y]+=1
        self.state=int(self.ac['go'][self.state,y]);self.t+=1;self.cached=None
    def step(self):
        y=self.greedy();self.observe(y);return y

