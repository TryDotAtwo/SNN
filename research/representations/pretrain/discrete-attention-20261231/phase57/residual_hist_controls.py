"""New histogram/compiler parity only; no historical data or quality test."""
import sys,json,ctypes as C
from random import Random
from residual_hist import *
from itertools import product
def main(lib):
 t=perf_counter();rnd=Random(51);N=27;raw=bytes(rnd.randrange(5)for _ in range(N));off=(0,9,N);Ccap=32
 # Exact frozen rows: each context belongs known phase; deliberate duplicates.
 nd={}
 for p in range(8):
  for j in range(4):
   d=8+2*p+2*(j%2);n=1+p+(j%2)
   nd[p*4+j]=(n,d)
 A=np.empty((N*8,3),dtype=np.uint32)
 for i in range(N*8):
  c=(i%8)*4+rnd.randrange(4);A[i]=(c,*nd[c])
 base=BaseLedger(A,1,2);base.context_cap=Ccap
 L=Ledger(HistNative(lib),raw,off,base,299,5,1<<20)
 B=ContextRows(L,False);D=ContextRows(L,True)
 assert B.J==D.J==16 and np.array_equal(B.rows,D.rows)
 m=make(2,0,[(1,(1,0)),(2,(0,0))],tuple(tuple((2+s+p,5+p)for p in range(8))for s in range(2)))
 z=trace(m,raw,off);H,hs=B.hist(m);I,_=D.hist(m)
 assert np.array_equal(H,I)
 exact=np.zeros_like(H)
 for i in range(N*8):
  j=int(B.ctx[A[i,0]]);s=int(z[i//8]);y=(raw[i//8]>>(7-i%8))&1;exact[s,j,y]+=1
 assert np.array_equal(H,exact)
 G,E=L.rewards(m);J,E1=B.reward(m);K,V=D.reward(m)
 assert np.array_equal(G,J) and np.array_equal(G,K) and E==E1==V
 assert L.score(m)==B.whole_score(m,H)==D.whole_score(m,I)
 S=1<<((LIM//N).bit_length()-1);old=np.empty((N+1,32),dtype=np.int64)
 L.native.call('rfa_moments',ptr(L.raw),C.byref(L.base.abi),N,S,C.byref(L.table.a),ptr(old),old.size)
 assert np.array_equal(old,B.moments(S))and np.array_equal(old,D.moments(S))
 T=StateRows(B,H[0]);checks=0;relative=0;fallback=0
 for p in range(8):
  for r in ((1,1),(1,2),(17,19),(127,126)):
   ix=np.array([8*i+p for i in range(N)if z[i]==0],dtype=np.uint64)
   assert T.gain(1<<p,r)==L.group(ix,r)
   checks+=1
 # Adjacent ratio sign exact against independent Fraction product.
 P=grid();positions=sorted(set([0,len(P)-2,*[rnd.randrange(len(P)-1)for _ in range(40)]]))
 def value(mask,r):
  u,v=r;w=F(1)
  for j,c0,c1 in T.active(mask):
   n,d=T.n[j],T.d[j]
   w*=F(u*d,u*n+v*(d-n))**c1*F(v*d,u*n+v*(d-n))**c0
  return w
 for i in positions:
  mask=rnd.randrange(1,256);a,b=P[i],P[i+1];u,v=value(mask,a),value(mask,b)
  s=T.compare_adj(mask,a,b,perf_counter()+20)
  assert s==(v>u)-(v<u),(mask,a,b,s);relative+=1
 # Exact finite grid maxima: independent direct neighbors + exhaustive one mask.
 optchecks=0
 for mask in (1,5,255):
  r=T.optimum(mask,perf_counter()+30);assert r is not None;j=P.index(r);w=value(mask,r)
  if j:assert w>=value(mask,P[j-1])
  if j+1<len(P):assert w>=value(mask,P[j+1])
  if mask==1:assert w==max(value(mask,x)for x in P)
  optchecks+=1
 # One fixed-map complete phase-sharing/head code optimizer, source-only.
 m1=make(1);x,st=exact_head_fit(L,B,m1,299,perf_counter()+60);assert x is not None and st['status'].startswith('complete')
 # Fail closed on unstable same context ID probability; no guessed grouping.
 Q=A.copy();c,n,d=map(int,Q[0]);Q[8]=(c,n%(d-1)+1,d)
 qbase=BaseLedger(Q,1,2);qbase.context_cap=Ccap;qL=Ledger(L.native,raw,off,qbase,299,2,1<<20)
 try:
  ContextRows(qL,False);bad=False
 except RuntimeError:bad=True
 assert bad
 print(json.dumps(dict(status='PASS',rows=B.J,context_capacity=Ccap,hist=hs,gain_controls=checks,relative_controls=relative,
  grid_opt_controls=optchecks,exact_head_status=st,exact_head_wire=len(x[2]),fallbacks=dict(T.fallbacks),seconds=perf_counter()-t),sort_keys=True))
if __name__=='__main__':main(sys.argv[1])
