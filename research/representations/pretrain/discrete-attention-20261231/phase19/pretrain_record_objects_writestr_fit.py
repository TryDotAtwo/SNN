"""Learn source-time bit update operations using true future raw log probability. Off is FB1.
PW1 holds XOR literal-present predicates on the entire raw write-event buffer. Each UTF8/domain
agnostic primitive is chosen from all byte strings; time is governed by realized suffix automaton.
"""
import numpy as np,math
from pretrain_value_selector import vi,getv
from pretrain_record_objects_writestr_index import Index
def pack(r):
 r=sorted(r)
 if not r:return b''
 return b'PW1'+vi(len(r))+b''.join(vi(len(s))+s for s in r)
def unpack(w):
 if not w:return set()
 if w[:3]!=b'PW1':raise ValueError('PW1')
 n,i=getv(w,3);out=[]
 for _ in range(n):
  l,i=getv(w,i);s=w[i:i+l];i+=l
  if len(s)!=l or not l:raise ValueError('operand')
  out.append(s)
 if i!=len(w) or out!=sorted(set(out)):raise ValueError('framing')
 return set(out)
def gains(P,x,y,f,A,parity):
 den=P[:,A].sum(axis=1);ty=A[y];agree=(A[x]^parity)==ty;den=np.where(ty,den,1.-den)
 if np.any(den<=0):raise ArithmeticError('empty base class')
 return np.log1p(f*(agree/den-1.))
class WriteSolver:
 def __init__(self,rows,ids=None):
  self.I=Index(rows) if ids is None else ids;self.ix=np.asarray([self.I.ids[w] for w in rows]);self.memo={};L=self.I.lens
  self.cost=np.asarray([k+len(vi(int(k))) for k in L]);self.l2=8*math.log(2)
 def mask(self,s):
  if s not in self.memo:self.memo[s]=np.asarray([s in w for w in self.I.words])
  return self.memo[s]
 def solve(self,base,flip,train):
  ids=self.ix;N=len(self.I.words);train=np.asarray(train,dtype=bool);D=np.bincount(ids[train],weights=(flip-base)[train],minlength=N)
  R=set();visited={pack(R)};parity=np.zeros(N,dtype=bool);curr=0.;nround=ncert=0
  while True:
   W=np.where(parity,-D,D);G=self.I.all(W);a=self.I.legal
   if not len(a):break
   delta_header=(len(vi(len(R)+1)) if not R else len(vi(len(R)+1))-len(vi(len(R))))+(3 if not R else 0)
   approx=G[a]-(delta_header+self.cost[a])*self.l2
   # Already installed rules are separately evaluated for removal with correct refunded cost.
   def best_insert():
    nonlocal ncert
    width=np.finfo(float).eps*(2*self.I.nodes+len(self.I.U)+len(self.I.V)+10)
    # Conservative shortlist for sequential cumsums of point additions; exact sign not formally certified.
    tol=max(1.,float(np.sum(np.abs(W[self.I.W]))+np.sum(np.abs(W[self.I.M]))))*width*8
    lim=float(np.max(approx));ret=[]
    for x in a[approx>=lim-tol]:
     s=self.I.string(x)
     if s in R:continue
     m=self.mask(s);v=math.fsum(W[m])-self.l2*(len(pack(R|{s}))-len(pack(R)))
     ret.append((v,len(pack(R|{s})),s));ncert+=1
    return ret
   cand=best_insert()
   for s in R:
    c=R-{s};cand.append((math.fsum(W[self.mask(s)])-self.l2*(len(pack(c))-len(pack(R))),len(pack(c)),s))
   if not cand:break
   gain,_,s=min(cand,key=lambda z:(-z[0],z[1],z[2]))
   if gain<=0:break
   candidate=R^{s};fut=parity^self.mask(s);w=pack(candidate);net=math.fsum(D[fut])-len(w)*self.l2
   if net<=curr or w in visited:break
   R=candidate;parity=fut;visited.add(w);curr=net;nround+=1
  return dict(wire=pack(R),raw=math.fsum(D[parity]),net=curr,guard_count=len(R),accepted=nround,checked=ncert),parity[ids]
