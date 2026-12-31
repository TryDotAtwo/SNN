"""General source-derived ordered binary-row sharing.
Hierarchy proposal by adjacent pooled Bernoulli Bregman loss using directed
count midpoint only for ordering. Exact robust lower Q for actual shared
centers & exact physical finite hierarchy/code DP; not global segmentation.
Duration pilot uses natural ordered keys and analytic defaults 1/d.
"""
from fractions import Fraction as F
from pathlib import Path
from dataclasses import dataclass
import heapq,math,json,time,hashlib
from phase119_hazard_select import lg
from phase118_prefix_provider import prefix_read,field,readfield,put,get
from neutral_lift_em import root_neighbor,width_caps

def wire(inc,rows):
 prefix_read(inc);r=tuple(sorted(rows));assert r and all(2<=a<=b and 0<=h<=1 for a,b,h in r)and all(x[1]<y[0]for x,y in zip(r,r[1:]))
 return b'HBR1'+field(inc)+put(len(r))+b''.join(put(a)+put(b-a+1)+put(h.numerator)+put(h.denominator)for a,b,h in r)
def read(cp):
 assert cp[:4]==b'HBR1';inc,p=readfield(cp,4);n,p=get(cp,p);r=[]
 for _ in range(n):
  a,p=get(cp,p);z,p=get(cp,p);u,p=get(cp,p);v,p=get(cp,p);r.append((a,a+z-1,F(u,v)))
 assert p==len(cp) and wire(inc,r)==cp
 return inc,tuple(r)

@dataclass
class Node:
 a:int;b:int;left:int;right:int;s:float;c:float
def entropy(s,c):
 t=s+c
 return (s*math.log(s/t)if s else 0.)+(c*math.log(c/t)if c else 0.) if t else 0.
def hierarchy(rows):
 # Missing observed rows have zero counts, but still cover future structural keys.
 a,b=min(rows),max(rows);Z=(F(0),)*4;nodes=[];prev={};nxt={};active=set();Q=[]
 for d in range(a,b+1):
  r=rows.get(d,Z);x=len(nodes);nodes.append(Node(d,d,-1,-1,float((r[0]+r[1])/2),float((r[2]+r[3])/2)));active.add(x)
  if x:prev[x]=x-1;nxt[x-1]=x
 def add(x,y):
  A,B=nodes[x],nodes[y];q=entropy(A.s,A.c)+entropy(B.s,B.c)-entropy(A.s+B.s,A.c+B.c)
  heapq.heappush(Q,(max(0.,q),A.a,x,y))
 for x,y in nxt.items():add(x,y)
 while len(active)>1:
  while True:
   _,_,x,y=heapq.heappop(Q)
   if x in active and y in active and nxt.get(x)==y:break
  A,B=nodes[x],nodes[y];z=len(nodes);nodes.append(Node(A.a,B.b,x,y,A.s+B.s,A.c+B.c))
  l=prev.get(x);r=nxt.get(y);active.remove(x);active.remove(y);active.add(z)
  if l is not None:prev[z]=l;nxt[l]=z;add(l,z)
  if r is not None:nxt[z]=r;prev[r]=z;add(z,r)
 return nodes

class Ledger:
 def __init__(self,rows):
  self.max=max(rows);Z=(F(0),)*4;scale=sum(v[1]+v[3]for v in rows.values()).__ceil__()
  self.p=max(1,(scale+1).bit_length());N=self.max+1
  # left (center below default): Shi,Clo. right: Slo,Chi.
  self.A=[[F(0)]*N for _ in range(8)]
  for d in range(2,N):
   j0,j1,c0,c1=rows.get(d,Z);u0=lg(F(d),self.p,False);u1=lg(F(d),self.p,True);v0=lg(F(d,d-1),self.p,False);v1=lg(F(d,d-1),self.p,True)
   values=(j1,c0,j0,c1,j1*u0+c0*v0,j0*u0+c1*v0,j1*u1+c0*v1,j0*u1+c1*v1)
   for k,v in enumerate(values):self.A[k][d]=self.A[k][d-1]+v
 def sum(self,k,a,b):return self.A[k][b]-self.A[k][a-1]if a<=b else F(0)
 def mix(self,a,b,d,upper=False):
  q=max(a,min(b+1,d));S=self.sum(0,a,q-1)+self.sum(2,q,b);C=self.sum(1,a,q-1)+self.sum(3,q,b)
  K=self.sum(6 if upper else 4,a,q-1)+self.sum(7 if upper else 5,q,b)
  return S,C,K
 def peak(self,a,b):
  def der(d,left):
   S,C,_=self.mix(a,b,d+int(left));return (d-1)*S-C
  def center(split,default):
   S,C,_=self.mix(a,b,split);return S/(S+C)if S+C else default
  if der(a,False)>=0:return center(a,F(1,a))
  if der(b,True)<=0:return center(b+1,F(1,b))
  if der(b,False)<0:return F(1,b)
  lo=a;hi=b
  while lo<hi:
   d=(lo+hi)//2
   if der(d,False)>=0:hi=d
   else:lo=d+1
  d=lo;k=d-1
  if der(k,True)>=0:return F(1,k)
  return center(d,F(1,d))
 def q(self,a,b,h,upper=False):
  split=(1/h).__ceil__()if h else b+1;S,C,K=self.mix(a,b,split,upper)
  if h==0:return None if S else K
  if h==1:return None if C else K
  return K+S*lg(h,self.p,upper)+C*lg(1-h,self.p,upper)

def select(rows,inc,cap):
 t=time.monotonic();T=hierarchy(rows);L=Ledger(rows);header=4+len(field(inc))-len(inc);max_extra=cap-len(inc);max_rows=max_extra//4
 assert max_rows<128, 'supply count-tier DP for larger cap'
 budget=max_extra-header-1;offers=[];pruned=0;admitted=0;unique=0
 for n in T:
  a,b=n.a,n.b;minfee=len(put(a))+len(put(b-a+1))+2;h=L.peak(a,b);u=L.q(a,b,h,True)
  if u is None or u<=8*minfee or minfee>budget:offers.append([]);pruned+=1;continue
  cand=set()
  if h in (0,1):cand.add(h)
  else:
   for c in width_caps():
    for x in root_neighbor(h,c,c):
     if 0<=x<=1:cand.add(x)
  unique+=len(cand);best={}
  for x in cand:
   fee=len(put(a))+len(put(b-a+1))+len(put(x.numerator))+len(put(x.denominator))
   if fee>budget:continue
   q=L.q(a,b,x)
   if q is None or q<=8*fee:continue
   if fee not in best or q-8*fee>best[fee][0]:best[fee]=(q-8*fee,(a,b,x,q))
  p=[];gain=F(0)
  for fee,(g,r)in sorted(best.items()):
   if g>gain:p.append((fee,g,r));gain=g
  if p:admitted+=1
  offers.append(p)
 # Exact finite hierarchy DP: OFF, one group or nonoverlapping children.
 # First solve unconstrained paid lower; if it fits, no redundant knapsack.
 plans=[]
 for i,n in enumerate(T):
  best=(F(0),0,())
  if n.left>=0:
   x,y=plans[n.left],plans[n.right];best=(x[0]+y[0],x[1]+y[1],x[2]+y[2])
  for fee,g,r in offers[i]:
   if g>best[0]:best=(g,fee,(r,))
  plans.append(best)
 selected=plans[-1];states=0;route='unconstrained finite tree optimum fits cap'
 if selected[1]>budget:
  route='exact byte Pareto tree DP';D={}
  for i,n in enumerate(T):
   d={0:(F(0),())}
   if n.left>=0:
    X=D.pop(n.left);Y=D.pop(n.right)
    for c,(g,r)in X.items():
     for f,(h,s)in Y.items():
      z=c+f
      if z<=budget and (z not in d or g+h>d[z][0]):d[z]=(g+h,r+s)
   for fee,g,r in offers[i]:
    if fee not in d or g>d[fee][0]:d[fee]=(g,(r,))
   p={};v=None
   for c,(g,r)in sorted(d.items()):
    if v is None or g>v:p[c]=(g,r);v=g
   D[i]=p;states+=len(p)
  fee,(gain,r)=max(D[len(T)-1].items(),key=lambda x:x[1][0]);selected=(gain,fee,r)
 net,_,rr=selected;cp=wire(inc,[(a,b,h)for a,b,h,q in rr])if net>8*(header+1)else inc
 q=sum((r[3]for r in rr),F(0))if cp!=inc else F(0);assert len(cp)<=cap
 return cp,{'scope':'ordered source hierarchy proposal, exact directed shared center finite offers, physical tree DP; not all intervals/global raw optimum','hierarchy_nodes':len(T),'source_rows':len(rows),'pruned_nodes':pruned,'beneficial_nodes':admitted,'unique_offers':unique,'route':route,'states':states,'selected_groups':[[a,b,h.numerator,h.denominator]for a,b,h,q in rr]if cp!=inc else [],'source_q_lower':float(q),'paid_q_lower':float(q-8*(len(cp)-len(inc))),'model_bytes':len(cp),'all_in_seconds':time.monotonic()-t}
def main():
 x=json.load(open('phase119_hazard_posterior_result.json'));inc=Path('phase118_prefix_candidate.bin').read_bytes();assert x['cp_sha']==hashlib.sha256(inc).hexdigest()
 rows={int(d):tuple(F(int(v[0],16),int(v[1],16))for v in q)for d,q in x['rows'].items()if int(d)<x['meta']['max_length']}
 cp,r=select(rows,inc,108377);r.update(source_sha=x['source_sha'],candidate_sha=hashlib.sha256(cp).hexdigest());Path('phase120_tied_proposal.bin').write_bytes(cp);Path('phase120_tied_proposal_result.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
if __name__=='__main__':main()
