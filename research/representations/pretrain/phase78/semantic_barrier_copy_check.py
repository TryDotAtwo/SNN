from semantic_barrier_copy import *
from semantic_online_generation import ExactPPM
from mixed_frame_phase73_model import native_match
from raw_semantic_launch_world import wire
from fractions import Fraction as F
from collections import Counter
from time import perf_counter
import json

def val(z):m,e=z;return F(m)*(F(2)**e)
def brute(raw,marker,K,a,b,ga,gb,Q,depth,cap):
 N=len(raw);A=[F(1)]+[F(0)]*N;tail=F(0);P=ExactPPM(depth,cap);base=F(1)
 for i in range(N):
  p=P.vec(raw[:i])[raw[i]];P.update(raw[:i],raw[i]);base*=p;g=F(gb,ga+gb)if i in Q else F(0);v=A[i];z=1-g;A[i+1]+=v*z*(F(a,a+b)if i else 1)*p
  D=[]
  for s in range(i):
   for l in range(1,min(K,i-s)+1):
    w=raw[s:s+l];h=raw[:i]
    for k,c in enumerate(w,1):
     if (h+w[:k]).endswith(marker):w=w[:k];break
    D.append(w)
  E=[(w,z*F(b,(a+b)*len(D)))for w in D]if D else []
  E.extend((w,g*p)for w,p in Q.get(i,()))
  for w,s in E:
   k=min(len(w),N-i)
   if raw[i:i+k]!=w[:k]:continue
   if k<len(w):tail+=v*s
   else:A[i+k]+=v*s
 return (A[-1]+tail)/base

def main():
 t=perf_counter();raw=b'ababaaxababaababa';D=3;K=6;cap=12000;a,b=3,4;Q={0:((b'ab',F(1,3)),(b'ababa',F(2,3))),5:((b'ax',F(1)),),12:((b'ba',F(1,2)),(b'babababa',F(1,2)))};ns=wire([(i,native_match(raw,i,L))for i,L in Q.items()]);P=BarrierPrepared('./libsemantic_barrier_copy.so',raw,D,cap,K,a,b,1<<25,30);C=0;S=[]
 for marker in (b'a',b'ab',b'ba',b'aba',b'x'):
  hits=[j for j in range(1,len(raw)+1)if raw[:j].endswith(marker)];assert hits
  for g in ((1,1),(1,9),(9,1)):
   z,s=P.barrier(hits,ns,*g,0,1<<25,30);q=brute(raw,marker,K,a,b,*g,Q,D,cap);assert val(z['raw'][0])<=q<=val(z['raw'][1]),(marker,g,q,z);C+=1;S.append(s)
 P.close();print(json.dumps(dict(status='PASS',exact_barrier_laws=C,seconds=perf_counter()-t,merged=sum(s['merged_strict']for s in S),removed_longer=sum(s['removed_longer']for s in S))))
if __name__=='__main__':main()
