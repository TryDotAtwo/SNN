import sys
from fractions import Fraction as F
from time import perf_counter
import numpy as np
from mkn_native import *
def brute(keys,docs):
 R=len(keys);raw=np.zeros((R,256),np.uint32);leaf=np.zeros((R+1,256),np.uint32);seen={}
 ids={c:i for i,c in enumerate(keys)}
 for x in docs:
  for i,y in enumerate(x):
   h=x[:i];matches=[c for c in keys if h.endswith(c)]
   j=ids[max(matches,key=len)]+1 if matches else 0;leaf[j,y]+=1
   for c in matches:
    k=ids[c];raw[k,y]+=1;prev=x[i-len(c)-1]if i>len(c)else 256
    seen.setdefault((k,y),set()).add(prev)
 C=np.zeros((R,256),np.uint16)
 for (k,y),s in seen.items():C[k,y]=len(s)
 return raw,C,leaf
def check_score(M,N,docs,h):
 X=Exact(M);P=F(1)
 for x in docs:
  for i,c in enumerate(x):
   q=X.law(x[:i]);assert sum(q)==1 and min(q)>0;P*=q[c]
 cp=M.wire();assert Model.read(cp)==M
 s=N.score(M,h,len(cp),ticks=8);lo,hi=s["raw_ticks"];n=P.numerator**256;d=P.denominator**256
 assert n<<hi>=d and n<<lo<=d,(lo,hi,P,s)
 assert s["paid_ticks"]==(lo+8*len(cp)*256,hi+8*len(cp)*256)
 return s
if __name__=="__main__":
 t=perf_counter();N=Native(sys.argv[1],1<<28,60);docs=(b"aba",b"baa",b"",b"xaaba",b"abaa",b"bba")
 keys=tuple(sorted({b"",b"a",b"b",b"ab",b"aba",b"aa",b"xa",b"missing"},key=lambda c:(len(c),c)))
 raw=b"".join(docs);off=[0]
 for x in docs:off.append(off[-1]+len(x))
 r,c,l=brute(keys,docs);rf,cf,lf=brute(keys,docs[:3]);rv,cv,lv=brute(keys,docs[3:]);checks=0
 for route in ("auto","sparse","dense"):
  a,b,d,e,f,g,st=N.collect(keys,raw,off,3,route=route)
  for x,y in zip((a,b,d,e,f,g),(rf,r,cf,c,lf,lv)):assert np.array_equal(x,y);checks+=1
  *_,u,v,z=N.collect(keys,raw,off,3,onlyleaf=True,route=route);assert np.array_equal(u,f)and np.array_equal(v,g);checks+=2
 for mode in (DUAL,COMPACT,RAW):
  for method in (MKN,ABS,WB):
   for width in (1,2,4):
    M=from_counts(keys,mode,method,r,c,width);check_score(M,N,docs,l);checks+=1
    M=from_counts(keys,mode,method,rf,cf,width);check_score(M,N,docs[3:],lv);checks+=1
 assert estimates([10,5,2,1])==(F(1,2),F(7,5),F(2));checks+=1
 print({"checks":checks,"contexts":len(keys),"bytes":len(raw),"seconds":perf_counter()-t,"count_proof":st,"scope":"constructed exact raw and continuation, all modes, exact grouped product/fee"})

