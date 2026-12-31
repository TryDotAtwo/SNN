"""QCT1 proper source-free suffix context tree over bytes plus STOP.
All observed suffix lengths offered. Shared actual tree code, exact directed
row intervals and full physical wire price; no source or end-answer labels.
"""
from collections import Counter
from math import gcd
from fractions import Fraction as F
from pathlib import Path
from time import perf_counter
from functools import lru_cache
import json,sys,base64,resource
from raw_lexical_odds import put,get
from big_factor_log_intervals import mantissa_bounds

class Node:
    __slots__=('pool','term','children')
    def __init__(self):self.pool=Counter();self.term=Counter();self.children={}
def tree(D):
    root=Node();n=0
    for w in D:
        for j,b in enumerate((*w,256)):
            u=root;u.pool[b]+=1
            for a in reversed(w[:j]):
                if a not in u.children:u.children[a]=Node()
                u=u.children[a];u.pool[b]+=1
            u.term[b]+=1;n+=1
    return root,n
def row(c):
    # uniform add-one base, positive STOP. Sparse counts explicit.
    return put(len(c))+b''.join(put(k)+put(v)for k,v in sorted(c.items()))
def rread(z,p):
    n,p=get(z,p);c={}
    for _ in range(n):k,p=get(z,p);v,p=get(z,p);assert k<=256 and v>0 and k not in c;c[k]=v
    return c,p
def encode(R,kind,children=()):
    return bytes([kind])+row(R)+(put(len(children))+b''.join(bytes([a])+z for a,z in children)if kind else b'')
def fit(root,n):
    p=0
    # directed ≤3 ticks per log term, 2 terms per observed next byte/STOP.
    while F(6*n,1<<p)>F(1,8):p+=1
    Q=1<<p
    @lru_cache(65536)
    def L(a):return mantissa_bounds(a,p)
    def loss(c):
        N=sum(c.values());l,u=L(N+257);l*=N;u*=N
        for a in c.values():
            x,y=L(a+1);l-=a*y;u-=a*x
        return l,u
    states=0;overlaps=0
    def dp(G):
        nonlocal states,overlaps
        states+=1;A=encode(G.pool,0);a,b=loss(G.pool);best=(a,b,A)
        if G.children:
            ch=[];l,u=loss(G.term)
            for k,U in sorted(G.children.items()):
                x,y,w=dp(U);l+=x;u+=y;ch.append((k,w))
            B=encode(G.term,1,ch)
            if u+8*len(B)*Q<a+8*len(A)*Q:best=(l,u,B)
            elif l+8*len(B)*Q<=b+8*len(A)*Q and A!=B:overlaps+=1
        return best
    a,b,w=dp(root);return b'QCT1'+w,(a/Q,b/Q),states,overlaps,p

def decode(z):
    assert z[:4]==b'QCT1'
    def r(p):
        k=z[p];p+=1;c,p=rread(z,p);ch={};assert k in (0,1)
        if k:
            n,p=get(z,p)
            for _ in range(n):a=z[p];p+=1;u,p=r(p);assert a not in ch;ch[a]=u
        return (c,ch),p
    T,p=r(4);assert p==len(z);return T
def evaluation(T,D,p):
    C=Counter();n=0
    for w in D:
        for j,b in enumerate((*w,256)):
            u=T
            for a in reversed(w[:j]):
                if a not in u[1]:break
                u=u[1][a]
            q=u[0];C[sum(q.values())+257]+=1;C[q.get(b,0)+1]-=1;n+=1
    from big_factor_log_intervals import bounded
    l,u,_=bounded(C.items(),F(1,8));return float(l),float(u)
if __name__=='__main__':
    i,o=sys.argv[1:];t=perf_counter();D=[]
    for a in open(i):r=json.loads(a);assert set(r)=={'id','source','query'};D.append(base64.b64decode(r['query'],validate=True))
    G,n=tree(D);prep=perf_counter()-t;w,I,k,b,p=fit(G,n);T=decode(w);J=evaluation(T,D,p);assert max(I[0],J[0])<=min(I[1],J[1])
    R=dict(scope='proper source-free raw query prediction including STOP; actual suffix tree code no source or answer labels',rows=len(D),input_bytes=n-len(D),model_bytes=len(w),states=k,near_tie_choices=b,raw_NLL=list(J),paid_NLL=[J[0]+8*len(w),J[1]+8*len(w)],fit_interval=list(I),prep_seconds=prep,total_seconds=perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(o+'.bin').write_bytes(w);Path(o+'.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
