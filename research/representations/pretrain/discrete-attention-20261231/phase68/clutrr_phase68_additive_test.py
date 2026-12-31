from clutrr_phase68_additive import *
from random import Random
from itertools import product
from math import prod
import json

def control():
 t=perf_counter();rng=Random(901);g=0
 # Actual gauge min all integer shifts, shift-invariant canonical.
 for C in (2,3,5):
  for j in range(30):
   w=tuple(rng.randrange(-200,200)for i in range(C));q,z=canon(w);v=min(len(vector(tuple(x-k for x in w)))for k in range(min(w),max(w)+1));assert len(z)==v and canon(tuple(x+71 for x in w))==(q,z);g+=1
 S=Schema(40,41,(46,));A=(b'a\n\n',b'b\n\n',b'c\n\n');B=b'base';b=(2,3,5);M=Head(B,S,A,b,{b'\0Gx':canon((3,-1,0))[0]},(1,127));assert Head.read(M.wire()).wire()==M.wire();F0=[{b'\0Gx':i%3+1,b'\0Gy':i%2+1}for i in range(8)];Y=np.array([i%3 for i in range(8)],dtype=np.int32);E,m,raw,pay=score_model(M,Y,F0,None,float('inf'));n=0;fee=0
 def exact(M,F0):return prod(M.predict(f)[int(y)]for f,y in zip(F0,Y))*F(1,1<<(8*len(M.wire())))
 for f in (b'\0Gx',b'\0Gy'):
  I=np.array([i for i,a in enumerate(F0)if f in a],dtype=np.int32);x=np.array([F0[i][f]for i in I],dtype=np.int64);old=M.rows.get(f,(0,0,0))
  for y in range(3):
   Q=Coordinate(M,f,y,I,x,E,m,Y,7);w,R,J=Q.solve(None,float('inf'));P=M.replace(f,w);v=exact(P,F0);ref=[]
   for a in range(Q.lo,Q.hi+1):
    r=Q.row(a);X=M.replace(f,r);fee0=len(X.wire())-len(M.wire());assert rowfee(M,f,r)==fee0;fee+=1
    D=exact_row_bag(E,m,Y,I,x,old,r,b,fee0);C0=Q.bag(a).copy();C0[2]-=8*fee0;assert sign(subbag(D,C0))==0
    N,D0=products(D);assert F(N,D0)==exact(X,F0)/exact(M,F0);ref.append(exact(X,F0));n+=1
   assert v==max(ref)
 # Strict whole product log interval against exact simple value
 assert loginterval(Counter({2:9}))==(F(9),F(9));a,b=loginterval(Counter({3:1,2:-1}));assert a>0 and a<b
 # Feature lexical count/presence, no actual corpus
 f=lexical(S,b'(A) x x (B).',b'A B');assert f[b'\0Gx']==2 and f[b'\1Gx']==1
 return dict(gauge_checks=g,exact_coordinate_likelihoods=n,exact_fee_checks=fee,exact_coordinate_optima=6,seconds=perf_counter()-t)
if __name__=='__main__':print(json.dumps(control()))
