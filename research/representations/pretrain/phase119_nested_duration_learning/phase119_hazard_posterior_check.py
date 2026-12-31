from phase119_hazard_posterior import *
from collections import defaultdict
from functools import lru_cache
from phase88_frozen_context import wire as fw
from phase89_smoothing import cpwire
def explicit(cp,x):
 inc,pn,pd=prefix_read(cp);writer,dn,dd=direct_read(inc);base,wd,pr=provider_read(writer);k,wn=next(iter(pr.items()));B=ExactFrozen(base);D=set(B.contexts);keys=D if k else {w[:i]for w in D for i in range(len(w)+1)};beta=F(wn,wd);lam=F(dn,dd);theta=F(pn,pd);L=len(x);last={};span=[];words=[]
 def prob(h,w):
  z=F(1)
  for c in w:z*=B.probability(B.leaf(h),c);h+=bytes([c])
  return z
 def ratio(h,w,t):
  if t.startswith(w):return 1/prob(h,w)
  if w.startswith(t):return 1/prob(h,t)
  return F(0)
 for i in range(L):
  h=x[:i];q=next(h[-d:]if d else b''for d in range(min(i,B.D),-1,-1)if(h[-d:]if d else b'')in keys);j=last.get(q);last[q]=i;w=x[j:i]if j is not None else b'';span.append(w);words.append(max((y for y in D if y and w.startswith(y)),key=len,default=b''))
 @lru_cache(None)
 def solve(i):
  if i>=L:return F(1),{},{}
  h=x[:i];tail=x[i:];w=words[i];s=span[i];z=F(1)+(beta*prob(h,w)+lam if w else 0)+(theta if s else 0)
  events=[(i+1,1/z,None,None)]
  if w:events.append((min(L,i+len(w)),(beta*prob(h,w)+lam)*ratio(h,w,tail)/z,None,None))
  if s:
   for d in range(1,len(s)+1):events.append((min(L,i+d),theta*ratio(h,s[:d],tail)/(z*len(s)),d,len(s)))
  p=F(0);J=defaultdict(F);M=defaultdict(F)
  for e,v,d,l in events:
   if not v:continue
   q,j,m=solve(e);p+=v*q
   for k,val in j.items():J[k]+=v*val
   for k,val in m.items():M[k]+=v*val
   if d:J[d]+=v*q;M[l]+=v*q
  return p,J,M
 p,J,M=solve(0);J={d:v/p for d,v in J.items()};M={d:v/p for d,v in M.items()};return p,J,M
base=cpwire(fw({b'':((97,2),(98,1)),b'a':((97,1),(98,4)),b'ab':((98,5),),b'aba':((97,6),),b'baa':((98,2),)},True),F(1))
n=0
for k in (0,1):
 cp=prefix_wire(direct_wire(provider_wire(base,3,{k:2}),1,5),2,7)
 for raw in (b'ababababa',b'baabaaabab',b'aaaaaaaaaa',b'abaabbabaa',b'abbabababbbbaba'):
  z,J,M=explicit(cp,raw);s,rows,meta=run_posterior('./libhazard_posterior.so',cp,raw,(0,len(raw)),2**28,60)
  lo,hi=map(ep,s['relative']);assert lo<=z<=hi
  for d in range(2,len(raw)+1):
   j=J.get(d,F(0));c=sum(v for k,v in M.items()if k>=d)-sum(v for k,v in J.items()if k>=d)
   v=rows.get(d,(0,0,0,0));assert v[0]<=j<=v[1]and v[2]<=c<=v[3],(raw,d,v,j,c);n+=1
print('Exact enumerated stop/pass interval controls',n)
