"""Exact additive physical code pruning for compressed raw suffix context tree."""
import math
from collections import Counter,defaultdict
from gsm_raw_arithmetic import uv,field
def row(C,K):return sum(n*math.log((n+.5)/(sum(C.values())+K*.5)) for n in C.values())
def rwire(C):return uv(len(C))+b''.join(uv(k)+uv(v) for k,v in sorted(C.items()))
def optimize(rows,K):
 # rows are reversed raw prefix and shape ID.
 def build(R,depth):
  C=Counter(j for x,j in R);base=row(C,K);groups=defaultdict(list)
  for x,j in R:
   if depth<len(x):groups[x[depth]].append((x,j))
  opts=[]
  for c,A in groups.items():
   # compress entire common edge, including singleton; code price decides pruning.
   w=A[0][0];d=depth+1
   if len(A)>1:
    for x,j in A[1:]:
     e=depth+1
     while e<min(len(x),d): # d initially too short; handled common below
      if w[e]!=x[e]:break
      e+=1
    # linear common-prefix check using actual shared range.
    d=min(len(x) for x,j in A)
    for x,j in A[1:]:
     k=depth+1
     while k<d and w[k]==x[k]:k+=1
     d=k
   else:d=len(w)
   # No recursion if no longer suffix beyond edge.
   node,s,wb=build(A,d)
   den=sum(C.values())+K*.5
   old=sum(math.log((C[j]+.5)/den) for x,j in A)
   edge=w[depth:d];gain=s-old-(len(field(edge))+len(wb))*8*math.log(2)
   opts.append((gain,edge,node,s,old,wb))
  opts.sort(key=lambda x:(-x[0],x[1]));rw=rwire(C);ss=base;wire=rw+uv(0);val=ss-len(wire)*8*math.log(2);best=(C,{},ss,wire,val);children={};body=b''
  for i,(g,e,n,s,o,w) in enumerate(opts,1):
   ss+=s-o;children[e[0]]=(e,n);body+=field(e)+w;wire=rw+uv(i)+body;v=ss-len(wire)*8*math.log(2)
   if v>val:val=v;best=(C,children.copy(),ss,wire,v)
  return (best[0],best[1]),best[2],best[3]
 return build(rows,0)
def lookup(tree,r):
 x=r[::-1];i=0;t=tree
 while i<len(x) and x[i] in t[1]:
  e,n=t[1][x[i]]
  if not x.startswith(e,i):break
  i+=len(e);t=n
 return t[0]
