from causal_macro_factored import *
from math import prod
from itertools import product
import json
def direct(raw,P,o,M,suf,g):
 n=len(raw);a=[F(0)]*(n+1);a[0]=1;k=variable_count(o);den=M**k
 for i in range(n):
  gate=F(g,256)if not suf or raw[:i].endswith(suf)else F(0)
  a[i+1]+=a[i]*(1-gate)
  if not gate:continue
  for q in product(range(1,M+1),repeat=k):
   total,D0=layout(o,q)
   if i+total<=n:
    if not all(raw[i+d:i+d+l]==(raw[i+s:i+s+l][::-1]if r else raw[i+s:i+s+l])for s,d,l,r in D0):continue
    S=[(i+d,i+d+l)for s,d,l,r in D0];j=i+total
   else:
    S=partial(raw,i,total,D0);j=n
    if S is None:continue
   v=prod(F(P[t][1],P[t][0])for s,e in S for t in range(s,e))/F(den)
   a[j]+=a[i]*gate*v
 return a[n]
def test():
 C=Counter()
 for raw in (b"a",b"aba",b"abbaaba",b"xabccabax"):
  P,_,_=ppm_scalar(raw,4,2+13*len(raw));idx=Index(raw)
  for o in [(("ref",0),("ref",0)),(("ref",0),("ref",1),("ref",1)),(("ref",0),("ref",1),("ref",2),("ref",2)),(("ref",0),("ref",1),("ref",2),("ref",1)),(("ref",0),("ref",1),("op",0,(1,)))]:
   q,tail=strip_free(o)
   for M in (1,2,3):
    L,H,_=kernel(raw,P,tail,M,idx)
    for suf in(b"",b"a",b"ab"):
     E=np.zeros(len(raw),bool);E[eligible(raw,suf)]=1
     for g in(1,53,240):
      a,_=score(L,E,M,q,g,False);b,_=score(H,E,M,q,g,True);v=direct(raw,P,o,M,suf,g);assert dyad(a).value()<=v<=dyad(b).value();C["factored_vs_exact"]+=1
 return dict(C)
if __name__=="__main__":print(json.dumps(test()))
