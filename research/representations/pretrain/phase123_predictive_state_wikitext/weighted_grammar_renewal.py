"""Exact proper unsegmented raw prefix law from finite weighted phrase grammar.
No source/answer boundary, tokenization or corpus assumed, arbitrary alphabet,
rational emission rows, learned operation tensor and length distribution.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from weighted_composition_chart import Weighted

class Grammar:
    def __init__(self,W,emit,root,lengths):
        self.W=W;self.C=len(W.model.symbols);self.E=tuple(tuple(map(F,p))for p in emit)
        self.root=tuple(map(F,root));self.lengths={int(k):F(v)for k,v in lengths.items()}
        assert len(self.E)==len(self.root)==self.C and sum(self.root)==1 and min(self.root)>0
        self.A=len(self.E[0]);assert all(len(p)==self.A and sum(p)==1 and min(p)>=0 for p in self.E)
        assert self.lengths and min(self.lengths)>0 and sum(self.lengths.values())==1 and min(self.lengths.values())>0
        self.T=tuple(tuple(tuple(F(2)**W.exponents.get((a,b),0)*v for v in W.model.law(a,b))for b in range(self.C))for a in range(self.C))
        self.Z={k:self.mass((),k)for k in self.lengths}
    def inside(self,x,n):
        # Observed prefix then n-len(x) latent future leaves summed exactly.
        assert len(x)<=n and all(0<=v<self.A for v in x)
        C=self.C;D={}
        for i in range(n):
            D[i,i+1]=tuple(p[x[i]]for p in self.E)if i<len(x)else (F(1),)*C
        for d in range(2,n+1):
            for i in range(n-d+1):
                j=i+d;z=[F(0)]*C
                for k in range(i+1,j):
                    A,B=D[i,k],D[k,j]
                    for a in range(C):
                        for b in range(C):
                            q=A[a]*B[b]
                            for c,t in enumerate(self.T[a][b]):z[c]+=q*t
                D[i,j]=tuple(z)
        return D[0,n]
    def mass(self,x,n):
        return sum(a*b for a,b in zip(self.root,self.inside(x,n)))
    def prefix(self,x,n):
        return self.mass(tuple(x),n)/self.Z[n]
    def phrase(self,x):
        return self.lengths.get(len(x),0)*self.prefix(x,len(x))if len(x)in self.lengths else F(0)
    def prefix_phrase(self,x):
        return sum(p*self.prefix(x,n)for n,p in self.lengths.items()if n>=len(x))
    def stream(self,x,base,gate):
        # base could later be ANY positive proper causal law on emitted raw history.
        # Literal gate and phrase law selected only at renewal boundary.
        x=tuple(x);gate=F(gate);assert 0<=gate<=1
        R=[F(0)]*(len(x)+1);R[0]=1;pending=F(0)
        for i in range(len(x)):
            u=R[i]
            if not u:continue
            p=base(x[:i],x[i]);assert p>0
            R[i+1]+=u*(1-gate)*p
            for n,w in self.lengths.items():
                k=min(n,len(x)-i);q=u*gate*w*self.prefix(x[i:i+k],n)
                if k==n:R[i+n]+=q
                else:pending+=q
        return R[-1]+pending,R[-1],pending

def control():
    from binary_composition_learning import Model,normalize
    W=Weighted(Model((b'x',b'y'),normalize((2,3)),{(0,1):(0,3,(1,5)),(1,1):(1,3,(3,5))}),{(1,0):2,(1,1):-1})
    G=Grammar(W,((F(3,4),F(1,4)),(F(2,7),F(5,7))),(F(1,3),F(2,3)),{2:F(1,3),4:F(2,3)})
    base=lambda hist,a:F(1,2)if not hist else (F(2,3)if a==hist[-1]else F(1,3))
    checks=0
    for n in G.lengths:
        full={x:G.prefix(x,n)for x in product(range(2),repeat=n)}
        assert sum(full.values())==1
        for k in range(n+1):
            for x in product(range(2),repeat=k):
                assert G.prefix(x,n)==sum(v for y,v in full.items()if y[:k]==x);checks+=1
    # All observed stream prefixes form a proper projective family including
    # unfinished phrases; whole complete-at-boundary term alone does not.
    for n in range(6):
        for x in product(range(2),repeat=n):
            p,r,c=G.stream(x,base,F(3,7))
            assert p==sum(G.stream(x+(a,),base,F(3,7))[0]for a in range(2))
            assert p==r+c and p>0;checks+=1
    print(dict(status='PASS',exact_prefix_and_stream_checks=checks,scope='constructed rational controls only'))
if __name__=='__main__':control()
