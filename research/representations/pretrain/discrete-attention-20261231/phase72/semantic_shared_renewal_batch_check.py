"""Constructed exact batch/direct/transfer same-law controls; no corpus."""
from fractions import Fraction as F
from collections import defaultdict
from pathlib import Path
from time import perf_counter
import tempfile,subprocess,struct,json,sys,resource
from semantic_shared_renewal_batch import BatchPrepared,Unresolved

def ep(x,up):
    x=F(x)
    if not x:return (0,0)
    n,d=x.numerator,x.denominator;e=n.bit_length()-d.bit_length()
    if (n<d<<e if e>=0 else n<<(-e)<d):e-=1
    s=63-e;a,b=(n<<s,d)if s>=0 else(n,d<<(-s));m,r=divmod(a,b)
    if up and r:m+=1
    if m>>64:m>>=1;s-=1
    return m,-s
def val(z):m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1]),(x,z)
def overlap(a,b):assert val(a[0])<=val(b[1]) and val(b[0])<=val(a[1]),(a,b)
def launch(w,sites,law):
    A={}
    for i in sites:
        D=defaultdict(F)
        for s,p in law:
            k=min(len(s),len(w)-i)
            if s[:k]==w[i:i+k]:D[k,len(s)>k]+=p
        A[i]=dict(D)
    return A
def wire(A):
    z=bytearray(b'NSL1'+struct.pack('<Q',len(A)))
    for i,T in sorted(A.items()):
        z+=struct.pack('<QI',i,len(T))
        for (l,c),p in sorted(T.items()):z+=struct.pack('<IBQqQq',l,int(c),*ep(p,False),*ep(p,True))
    return bytes(z)
def score(w,P,K,a,b,A,g):
    n=len(w);B=[F(1)]+[F(0)]*n;tail=F(0)
    for i in range(n):
        q=g if i in A else F(0);v=B[i]
        B[i+1]+=v*(1-q)*(F(a,a+b)if i else F(1))
        D=defaultdict(F)
        S=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
        for s in S:
            l=min(len(s),n-i)
            if s[:l]==w[i:i+l]:D[l,len(s)>l]+=F(1,len(S))
        E=[(x,(1-q)*F(b,a+b)*p)for x,p in D.items()]
        E+=list((x,q*p)for x,p in A.get(i,{}).items())
        for (l,c),p in E:
            z=v*p
            for j in range(i,i+l):z/=P[j]
            if c:tail+=z
            else:B[i+l]+=z
    return B[n],tail

lib=sys.argv[1]if len(sys.argv)>1 else './libsemantic_shared_renewal_batch.so'
t0=perf_counter();w=b'abbaaababcabcabaaaa';K=4;d=2;cap=12*(2+len(w)*(3*d+1));a,b=7,1
H=[launch(w,[0,2,4,9,len(w)-1],[(b'a',F(1,4)),(b'ab',F(1,4)),(w[:10],F(1,2))]),
   launch(w,[1,5,6,10,len(w)-2],[(b'b',F(1,3)),(b'aaaa',F(2,3))]),
   {3:{},11:{}}]
C=[(0,127,1,0),(0,1,1,1),(0,0,1,2),(1,1,3,0),(1,1,0,0),(2,1,1,0)]
with tempfile.TemporaryDirectory()as t:
    p=Path(t)/'raw';p.write_bytes(w)
    P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
base=sum(score(w,P,K,a,b,{},F(0)));D=BatchPrepared(lib,w,d,cap,K,a,b,1<<22,30)
want=[score(w,P,K,a,b,H[h],F(gb,ga+gb))for h,ga,gb,fee in C]
native=[D.score(wire(H[h]),ga,gb,fee,30)for h,ga,gb,fee in C]
N=0;stats={}
for route in ('direct','transfer','auto'):
    Q,S=D.batch([wire(h)for h in H],C,1<<22,30,route);stats[route]=S
    for j,(z,(complete,tail),(_,ga,gb,fee))in enumerate(zip(Q,want,C)):
        enclosed(complete,z['complete']);enclosed(tail,z['censor']);enclosed(complete+tail,z['raw'])
        enclosed((complete+tail)/base/F(1<<(8*fee)),z['relative_paid'])
        overlap(z['raw'],native[j]['raw']);N+=1
assert stats['transfer']['transfer_blocks']>0
try:D.batch([wire(h)for h in H],C,1,30);raise AssertionError("scratch")
except Unresolved:pass
D.close()
print(json.dumps(dict(status='PASS',exact_candidate_routes=N,stats=stats,total_s=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
