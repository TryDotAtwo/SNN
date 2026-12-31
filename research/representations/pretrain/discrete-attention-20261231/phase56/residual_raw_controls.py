"""Source-only runtime ABI controls. No actual corpus or CTM fit.
Usage python -B residual_raw_controls.py /path/to/libresidual_raw.so
"""
import sys,json,time,ctypes as C
from fractions import Fraction as F
from random import Random
from itertools import combinations
import numpy as np
from residual_raw import *
from certified_log_accumulation import log2_bounds
def replay(m,raw,offset,R):
 z=trace(m,raw,offset)
 return sum(int(R[i,s])for i,s in enumerate(z))
def direct_upper(z,pre,scale,Q):
 tot=0
 for s in (0,1):
  x=np.diff(pre,axis=0)[z==s].sum(axis=0,dtype=np.int64)
  for p in range(8):
   a,b,v,l=map(int,x[4*p:4*p+4]);r=max(abs(a),abs(b));L=(l+Q-1)//Q
   if not r or not L:u=0
   elif r>=v:u=L
   else:
    den=4*scale*(v-r);u=min(L,(3*r*r+den-1)//den)
   tot+=u
 return tot
def seed_key(s):return (s.mode,s.a,s.b,s.oa,s.ob,s.nops)
def main(path):
 t=time.perf_counter();rnd=Random(9);native=Native(path)
 raw=bytes([rnd.randrange(4)for _ in range(31)])
 off=(0,8,8,17,len(raw));N=len(raw)
 d=[rnd.randrange(3,97)for _ in range(N*8)];n=[rnd.randrange(1,x)for x in d]
 L=Ledger(native,raw,off,BaseLedger.arrays(n,d),1024,5,1<<20)
 # Native seed all actual observed source symbols, exact direct state replay.
 S,stats=L.seed(20,1<<24);assert stats['status']=='complete'
 alpha=sorted(set(raw));scale=1<<((LIM//N).bit_length()-1);pre=np.empty((N+1,32),dtype=np.int64)
 native.call('rfa_moments',ptr(L.raw),C.byref(L.base.abi),N,scale,C.byref(L.table.a),ptr(pre),pre.size)
 actual={seed_key(s):(int(s.state1),int(s.upper_bits))for s in S};expected={}
 for a in alpha:
  for mode,oa in [(0,1),(0,2),(0,3),(1,3)]:
   s=Seed(0,0,0.,mode,a,0,oa,0,1,(C.c_uint8*2)(0,0));m=make(2,mode,[(a,{1:(1,0),2:(0,0),3:(1,1)}[oa])]);z=trace(m,raw,off);k=int(z.sum())
   if 0<k<N:expected[seed_key(s)]=(k,direct_upper(z,pre,scale,L.Q))
 for a,b in combinations(alpha,2):
  for mode,x,y in [(0,x,y)for x in (1,2,3)for y in(1,2,3)]+[(1,3,3)]:
   s=Seed(0,0,0.,mode,a,b,x,y,2,(C.c_uint8*2)(0,0));M={1:(1,0),2:(0,0),3:(1,1)}
   m=make(2,mode,[(a,M[x]),(b,M[y])]);z=trace(m,raw,off);k=int(z.sum())
   if 0<k<N:expected[seed_key(s)]=(k,direct_upper(z,pre,scale,L.Q))
 assert expected==actual,(len(expected),len(actual))
 checks=0;codec=0
 for K in (2,3):
  for mode in(0,1):
   ed=[(a,tuple([rnd.randrange(K)]*K)if mode else tuple(rnd.randrange(K)for _ in range(K)))for a in alpha]
   # Ensure non-neutral arbitrary heads; code verifies full law for all reachable.
   m=make(K,mode,ed,tuple(tuple((rnd.randrange(1,9),rnd.randrange(1,9))for p in range(8))for s in range(K)))
   cp=pack(m);m0=unpack(cp);assert pack(m0)==cp
   z=trace(m,raw,off);z0=trace(m0,raw,off)
   for i in range(N):assert m.readout[z[i]]==m0.readout[z0[i]]
   codec+=1
   R=np.array([[rnd.randrange(-200,201)for _ in range(K)]for t in range(N)],dtype=np.int64)
   G=np.stack((R,R),axis=2);Z,ss=L.edits(m,G,0,mode,1<<25);assert ss['status']=='complete'
   gains,mid,E=Z;ref=replay(m,raw,off,R);assert mid==ref and E==0
   for a in range(256):
    for s in range(1 if mode else K):
     for j in range(K):
      row=(j,)*K if mode else m.transition[a][:s]+(j,)+m.transition[a][s+1:]
      m1=Model(K,m.transition[:a]+(row,)+m.transition[a+1:],m.readout)
      assert int(gains[a,s,j])==replay(m1,raw,off,R)-ref,(K,mode,a,s,j)
      checks+=1
 # Directed gain oracle against independent exact rational product and far finer log.
 scorechecks=0
 for s in range(25):
  r=ratio((rnd.randrange(1,128),rnd.randrange(1,128)));u,v=r
  ix=np.array(sorted(rnd.sample(range(8*N),rnd.randrange(1,17))),dtype=np.uint64)
  q=F(1)
  for j in ix:
   j=int(j);y=(raw[j//8]>>(7-j%8))&1;q*=F((u if y else v)*d[j],v*(d[j]-n[j])+u*n[j])
  l,h=L.group(ix,r);p=L.table.T.r+20
  a,b=log2_bounds(q.numerator,p);c,e=log2_bounds(q.denominator,p)
  assert l*(1<<20)<=a-e<=b-c<=h*(1<<20),(r,l,h)
  scorechecks+=1
 # Full receiver/portable score parity is enforced by fit_head for every paid model.
 # Exercise direct model reward/paid score and fit routine, no quality claim.
 m=make(2,0,[(alpha[0],(1,0))],(((2,1),)*8,((1,2),)*8));g,e=L.rewards(m)
 assert L.score(m,g)==L.score(unpack(pack(m)))
 h=fit_head(L,m,1024,time.perf_counter()+20);assert h is not None
 print(json.dumps(dict(status='PASS',seed_records=len(actual),seed_stats=stats,all_edit_controls=checks,
  codec_controls=codec,score_controls=scorechecks,table=dict(h=L.table.T.h,r=L.table.T.r,u=L.table.T.u),
  fit_head_wire=len(h[2]),seconds=time.perf_counter()-t),sort_keys=True))
if __name__=='__main__':main(sys.argv[1])
