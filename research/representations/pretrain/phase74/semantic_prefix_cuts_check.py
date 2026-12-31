"""Constructed exact continuous prefix cuts; no FIT/test."""
from semantic_prefix_cuts import *
from pathlib import Path
import tempfile,subprocess,json,sys,resource
from time import perf_counter

def val(z):m,e=z;return F(m)*F(2)**e
def enclosed(x,z):assert val(z[0])<=x<=val(z[1]),(x,z)
def overlap(a,b):assert val(a[0])<=val(b[1])and val(b[0])<=val(a[1])
def brute(w,P,K,a,b,launches,g,t):
    # Absolute raw prefix probability, enumerate full donor intervals and
    # full native words, not teacher-complete rows. Divergent future allowed.
    F0=[F(1)]+[F(0)]*t;tail=F(0)
    for i in range(t):
        q=g if i in launches else F(0);v=F0[i]
        F0[i+1]+=v*(1-q)*(F(a,a+b)if i else 1)*P[i]
        D=[w[p:p+l]for p in range(i)for l in range(1,min(K,i-p)+1)]
        E=[(d,(1-q)*F(b,a+b)/len(D))for d in D] if D else []
        E.extend((d,q*p)for d,p in launches.get(i,()))
        for word,r in E:
            l=min(len(word),t-i)
            if w[i:i+l]!=word[:l]:continue
            if len(word)<=t-i:F0[i+len(word)]+=v*r
            else:tail+=v*r
    base=F(1)
    for x in P[:t]:base*=x
    return F0[t]/base,tail/base,(F0[t]+tail),base
class Flat:
    def __init__(self,L):self.L=L
    def mass(self,w,k):
        return sum((p for s,p in self.L if (s==w if k=="stop"else s.startswith(w))),F(0))
lib=sys.argv[1]if len(sys.argv)>1 else './libsemantic_prefix_cuts.so'
w=b'ababaabxabaaba';N=len(w);K=5;d=2;cap=12*(2+N*(3*d+1));a,b=7,1;t0=perf_counter()
L0=((b'ab',F(1,4)),(b'abz',F(1,4)),(b'ababaabxabaabab',F(1,2)))
L1=((b'b',F(1,3)),(b'baaz',F(1,3)),(b'zz',F(1,3)))
H=[{0:L0,3:L0,8:L0,N-2:L0},{1:L1,4:L1,7:L1,N-1:L1},{}]
# Empty matching row: proper provider word unmatched here; gate still acts.
H[1][2]=((b'zz',F(1)),)
rows=[finite_rows(w,sorted(x.items()))for x in H]
for L,i in ((L0,0),(L1,1)):
    B=PrefixBank([s for s,p in L]);r=B.row([p for s,p in L]);assert B.terms(w,i,r)==finite_rows(w,[(i,L)])[0][1]
assert provider_rows(w,[(i,Flat(L))for i,L in sorted(H[0].items())])==rows[0]
assert any(s and i+r<N for i,T in rows[0]for r,c,s in T)
C0=[(0,127,1),(0,1,1),(0,0,1),(1,1,3),(2,1,0)]
with tempfile.TemporaryDirectory()as tmp:
    p=Path(tmp)/'raw';p.write_bytes(w)
    P=[F(*map(int,s.split()))for s in subprocess.check_output(['./ppm_target_rational',str(p),str(d),str(cap)],text=True).splitlines()]
D=PrefixPrepared(lib,w,d,cap,K,a,b,1<<24,30)
W=[table(w,x)for x in rows]
ref=[[brute(w,P,K,a,b,H[h],F(gb,ga+gb),t)for t in range(N+1)]for h,ga,gb in C0]
Ncheck=0;stats=[]
def verify(S,Q):
    global Ncheck
    for k in range(len(C0)):
        for t in Q:
            c,p,absz,base=ref[k][t];z=S.mass(t,k)
            enclosed(c,z["complete"]);enclosed(p,z["pending"]);enclosed(c+p,z["total"]);enclosed(1/base,S.base[S.idx(t)].pair())
            if c+p:
                enclosed(c/(c+p),S.boundary(t,k));enclosed(p/(c+p),S.strict(t,k))
                for s in Q[:1]: # denominator prefix and same tape actual
                    if s<=t and ref[k][s][2]:enclosed(absz/ref[k][s][2],S.cylinder(s,t,k))
            Ncheck+=1
    # Actual nontrivial continuous word ratio, not fresh reset.
    if len(Q)>2:
        s,t=Q[-2:]
        for k in range(len(C0)):
            if ref[k][s][2]:enclosed(ref[k][t][2]/ref[k][s][2],S.cylinder(s,t,k))
for route in ('direct','reverse','auto'):
    q=tuple(range(N+1));J=D.cuts(q,memory=1<<23,seconds=30,route=route);S=J.batch(W,C0,memory=1<<23,seconds=30)
    verify(S,q);stats.append(dict(route=route,prep=J.stats,score=S.stats))
    for k,(h,ga,gb)in enumerate(C0):
        z=D.score(nsl_from_rows(N,rows[h]),ga,gb,0,30)
        overlap(z['raw'],S.mass(N,k)['total'])
    J.close()
# Sparse requested cuts, truncated horizon, table strict filtered scope.
q=(0,2,5,N-2);W2=[table(w,finite_rows(w,sorted(x.items()),cuts=q),cuts=q)for x in H]
J=D.cuts(q,memory=1<<23,seconds=30);S=J.batch(W2,C0,memory=1<<23,seconds=30);verify(S,q)
stats.append(dict(route="sparse truncated",prep=J.stats,score=S.stats))
try:J.batch([table(w,rows[0],cuts=(N,))]+W2[1:],C0,memory=1<<23,seconds=30);raise AssertionError("missing cut scope")
except Unresolved:pass
try:J.batch(W2,C0,memory=1,seconds=30);raise AssertionError("output cap")
except Unresolved:pass
J.close();D.close()
print(json.dumps(dict(status="PASS",exact_cut_cases=Ncheck,stats=stats,total_s=perf_counter()-t0,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
