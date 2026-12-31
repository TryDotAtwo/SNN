"""Cost-matched stronger statefree sparse literal context baseline.
Train ONLY on original fit, freeze before reading disjoint outcome. All rows
within one chosen context length are disjoint; exact max-times knapsack.
"""
from collections import defaultdict,Counter
from fractions import Fraction as F
from dataclasses import dataclass
import math,json,hashlib
import latent_associative as A

@dataclass(frozen=True)
class Sparse:
    k:int
    rows:tuple # (context tuple, sorted (byte,count) tuple)
    def wire(self):
        return b'CX1'+A.var(self.k)+A.var(len(self.rows))+b''.join(rowwire(z,c) for z,c in self.rows)
    @classmethod
    def unpack(cls,b):
        assert b[:3]==b'CX1';k,i=A.unvar(b,3);n,i=A.unvar(b,i);rows=[]
        for _ in range(n):
            z=[]
            for j in range(k):v,i=A.unvar(b,i);z.append(v)
            nc,i=A.unvar(b,i);c=[]
            for j in range(nc):x=b[i];i+=1;n,i=A.unvar(b,i);c.append((x,n))
            rows.append((tuple(z),tuple(c)))
        assert i==len(b);p=cls(k,tuple(rows));assert p.wire()==b;return p

def rowwire(z,c):
    return b''.join(A.var(x) for x in z)+A.var(len(c))+b''.join(bytes([x])+A.var(n) for x,n in c)

def count_rows(docs,k):
    C=defaultdict(Counter)
    for d in docs:
        z=(256,)*k
        for x in d:C[z][x]+=1;z=z[1:]+(x,)
    return C

def row_ratio(base,z,c):
    N=sum(n for _,n in c);K=len(c);v=F(1)
    for x,n in c:
        q=base.p(z[-base.order:] if base.order else (),x)
        ratio=(n+K*q)/((N+K)*q)
        v*=ratio**n
    return v

def train(docs,base,budget):
    # Actual codec overhead is 3-byte tag, var(order), var(row count).
    # With every row >= k+3 bytes, max row count at this budget <128.
    assert budget<128*6 and base.order>=1
    best=F(1);bestp=None;bestgain=F(1);diagnostic=[]
    k=base.order+1
    while True:
        head=3+len(A.var(k))+1;cap=budget-head
        if k+3>cap:break
        C=count_rows(docs,k);rows=[]
        for z,c in C.items():
            c=tuple(sorted(c.items()));w=rowwire(z,c);j=len(w)
            if j>cap:continue
            # Local upper: probability of any true byte <=1; if this
            # cannot pay the row price, skip exact gain. Not necessary.
            # Direct exact row ratio is already cheap on low-cost rows.
            v=row_ratio(base,z,c)
            if v>1<<(8*j):rows.append((z,c,j,v))
        dp={0:(F(1),())}
        for z,c,j,v in sorted(rows):
            for cost,(gain,chosen) in sorted(dp.items(),reverse=True):
                n=cost+j
                if n>cap:continue
                a=gain*v;old=dp.get(n)
                if old is None or a>old[0]:dp[n]=(a,chosen+((z,c),))
        local=F(1);lp=None;lg=F(1)
        for cost,(gain,chosen) in dp.items():
            if not chosen:continue
            p=Sparse(k,chosen);wire=p.wire();assert len(wire)==head+cost<=budget
            score=gain/(1<<(8*len(wire)))
            if score>local:local=score;lp=p;lg=gain
            if score>best:best=score;bestp=p;bestgain=gain
        diagnostic.append({'order':k,'contexts':len(C),'positive_rows':len(rows),'best_net_nat':A.logf(local),
                           'best_wire_bytes':len(lp.wire()) if lp else 0})
        k+=1
    return bestp,bestgain,best,diagnostic

def score(p,base,docs):
    if p is None:return F(1),{'better':0,'tied':len(docs),'worse':0,'modified_positions':0}
    rows={z:(sum(n for _,n in c),len(c),dict(c)) for z,c in p.rows}
    total=F(1);better=tied=worse=modified=0
    for d in docs:
        h=(256,)*p.k;z=F(1)
        for x in d:
            row=rows.get(h)
            if row:
                n,k,c=row;q=base.p(h[-base.order:] if base.order else (),x)
                z*=(c.get(x,0)+k*q)/((n+k)*q);modified+=1
            h=h[1:]+(x,)
        total*=z;better+=z>1;tied+=z==1;worse+=z<1
    return total,{'better':better,'tied':tied,'worse':worse,'modified_positions':modified}
