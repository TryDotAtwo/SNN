"""Learn shared physical raw-content type tree from INPUT context only.
Exact enumerative conditional neighbor code, no semantic annotations or
arbitrary vocabulary/cluster count. Complete distinct witnessed prefix/
suffix/equality split sets at each leaf, positive directed paid gain.
Greedy structural proposals, not globally optimal tree. Portable rule
applies unseen raw tokens with ordinary deterministic default.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from directed_source_score import ticks
from recovered_source_base import u
from causal_native_package import blob
import pickle,json,time,sys,resource,heapq
B=24;S=1<<B
def add(x,y):return x[0]+y[0],x[1]+y[1]
def sub(x,y):return x[0]-y[1],x[1]-y[0]
def ceil(x):return -((-x)//S)
class Code:
 def __init__(self,V,n):
  self.V=V;self.L=[0];self.H=[0]
  for k in range(1,max(V,n)+1):
   a,b=ticks(F(k),B);self.L.append(self.L[-1]+a);self.H.append(self.H[-1]+b)
 def fact(self,k):return self.L[k],self.H[k]
 def choose(self,n,k):
  assert 0<=k<=n
  if k==0 or k==n:return (0,0)
  return sub(sub(self.fact(n),self.fact(k)),self.fact(n-k))
 def row(self,n,k,Fsum):
  if not n:return(0,0)
  # Valid fixed-length enumerative encodings: encode support count k,
  # support subset, positive count composition and ordered observation
  # sequence conditional on actual focal-token stream.
  p=self.choose(self.V,k);q=self.choose(n-1,k-1);z=sub(self.fact(n),Fsum)
  z=(max(0,z[0]),max(0,z[1]))
  f=8*len(u(k));return (f+ceil(p[0])+ceil(q[0])+ceil(z[0]),f+ceil(p[1])+ceil(q[1])+ceil(z[1]))
 def fsum(self,C):
  return (sum(self.L[v]for v in C.values()),sum(self.H[v]for v in C.values()))
 def split(self,P,n,k,FP,L,A):
  m=sum(A.values());j=len(A);F0=self.fsum(A);x,y=FP;removed=0
  for t,v in A.items():
   z=P[t];q=z-v;removed+=q==0
   # exact interval of change relative to same factual parent sum.
   x+=self.L[q]-self.H[z];y+=self.H[q]-self.L[z]
  U=self.row(m,j,F0);V=self.row(n-m,k-removed,(max(0,x),max(0,y)));return (L[0]-U[1]-V[1],L[1]-U[0]-V[0])
def pred(kind,p,w):return w.startswith(p)if kind==0 else w.endswith(p)if kind==1 else w==p
def fee(kind,p):return 8*(3+len(blob(p))) # split tag+kind+blob+extra leaf vs old leaf
class Tree:
 def __init__(self,ids):self.ids=ids;self.kind=None;self.pattern=None;self.y=None;self.n=None
 def wire(self):
  if self.kind is None:return b'\0'
  return b'\1'+bytes((self.kind,))+blob(self.pattern)+self.y.wire()+self.n.wire()
 def labels(self,voc):
  D={};L=[]
  def rec(node,path):
   if node.kind is None:
    j=len(L);L.append(path)
    for i in node.ids:D[i]=j
   else:rec(node.y,path+(True,));rec(node.n,path+(False,))
  rec(self,());assert len(D)==len(voc);return tuple(D[i]for i in range(len(voc))),L
def main(sec):
 t=time.monotonic();D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());V=D['vocabulary'];rows=[Counter(dict(z))for z in D['context_rows']]
 keys=set(k for C in rows for k in C);n0=sum(sum(C.values())for C in rows);C=Code(len(keys),n0)
 print('exact logarithm table',len(C.L),'seconds',time.monotonic()-t,flush=True)
 totalc=Counter();totalc.update({}) 
 for r in rows:totalc.update(r)
 base=C.row(n0,len(totalc),C.fsum(totalc));checks=0;refused=False
 def candidate(ids):
  nonlocal checks,refused
  P=Counter()
  for i in ids:P.update(rows[i])
  if len(ids)<=1:return None
  n=sum(P.values());k=len(P);fp=C.fsum(P);L=C.row(n,k,fp);best=None
  def offer(A,kind,p):
   nonlocal best,checks
   if not A or sum(A.values())==n:return
   checks+=1;f=fee(kind,p);g=C.split(P,n,k,fp,L,A);g=(g[0]-f,g[1]-f)
   if g[0]>0 and (best is None or (g[0],g[1],-f)>(best[0],best[1],-best[2])):best=(g[0],g[1],f,kind,p)
  for kind in (0,1):
   O=sorted(ids,key=lambda i:V[i]if not kind else V[i][::-1]);W=[V[i]if not kind else V[i][::-1]for i in O]
   def visit(a,b,depth,sub):
    nonlocal refused
    if time.monotonic()-t>sec:refused=True;raise TimeoutError
    if b-a==1:
     A=rows[O[a]].copy()
     if sub:
      if depth<=len(W[a]):
       p=W[a][:depth];offer(A,kind,p if not kind else p[::-1])
      else:offer(A,2,V[O[a]])
     return A
    x,y=W[a],W[b-1];d=0;l=min(len(x),len(y))
    while d<l and x[d]==y[d]:d+=1
    assert d>=max(0,depth-1)
    child=[];i=a
    while i<b:
     s=W[i][d]if d<len(W[i])else -1;j=i+1
     while j<b and (W[j][d]if d<len(W[j])else -1)==s:j+=1
     child.append(visit(i,j,d+1,True));i=j
    A=max(child,key=len)
    for z in child:
     if z is not A:A.update(z)
    if sub:
     p=W[a][:depth];offer(A,kind,p if not kind else p[::-1])
    return A
   visit(0,len(O),0,False)
  return best
 tree=Tree(tuple(range(len(V))));heap=[];serial=0;accepted=[]
 def enqueue(x):
  nonlocal serial
  z=candidate(x.ids)
  if z is not None:serial+=1;heapq.heappush(heap,(-z[0],serial,x,z))
 try:
  enqueue(tree)
  while heap:
   _,_,x,z=heapq.heappop(heap);l,h,f,k,p=z;yes=tuple(i for i in x.ids if pred(k,p,V[i]));no=tuple(i for i in x.ids if not pred(k,p,V[i]));assert yes and no
   x.kind=k;x.pattern=p;x.y=Tree(yes);x.n=Tree(no);x.ids=();accepted.append((l,h,f))
   if len(accepted)%10==0:print('types',len(accepted)+1,'paid lower',sum(a for a,b,f in accepted),'seconds',round(time.monotonic()-t,2),flush=True)
   enqueue(x.y);enqueue(x.n)
 except TimeoutError:pass
 labels,L=tree.labels(V);cp=b'RCT1'+tree.wire();Path('phase485_contextual_type.cp.private.bin').write_bytes(cp);Path('phase485_contextual_types.private.bin').write_bytes(pickle.dumps(labels))
 final=Counter()
 for j,z in enumerate(labels):final[z]+=sum(rows[j].values())
 O=dict(scope='actual input-only contextual raw type code, exact sparse enumerative conditional neighbor code and physical portable prefix/suffix/equality tree cost; greedy positive structural splits, no semantic/answer quality or global optimal claim',vocab=len(V),neighbor_alphabet=len(keys),neighbor_events=n0,types=len(L),accepted_splits=len(accepted),checks=checks,base_context_bits=base,paid_context_savings=[sum(a for a,b,f in accepted),sum(b for a,b,f in accepted)],physical_type_cp_bytes=len(cp),root_tag_fee_bits=8*len(b'RCT1\0'),complete_declared_greedy=not refused,max_type_token_count=max(final.values()),min_type_token_count=min(final.values()),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase485_contextual_type_tree.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
