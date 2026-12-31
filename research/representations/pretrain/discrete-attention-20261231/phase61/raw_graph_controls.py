"""Strong raw-label controls for learned graph role. Output alphabet is only
actual training answer strings; relation feature alphabet separate literal
bytes, full physical vocabulary charged. No composition hidden in bag."""
from raw_record_schema import field,readfield
from raw_lexical_odds import put,get
from binary_composition_learning import normalize
from fractions import Fraction as F
from collections import Counter

def desc_key(d,S):
 z=put(len(d))
 for w,n in d:z+=put(len(w))+b''.join(field(S[j])if j>=0 else field(b'')for j in w)+put(n)
 return z
def feat_key(f,S):
 C=Counter()
 for k,n in f.items():
  if k[0]==0:z=b'\0'+field(S[k[1]-1]if k[1] else b'')
  elif k[0]==1:z=b'\1'+put(k[1])
  else:z=b'\2'+b''.join(field(S[x-1]if x else b'')for x in k[1:])
  C[z]+=n
 return C
def labels_pack(Y,P):return put(len(Y))+b''.join(field(y)+put(n)for y,n in zip(Y,P))
def labels_read(w,p):
 n,p=get(w,p);Y=[];P=[]
 for _ in range(n):y,p=readfield(w,p);n,p=get(w,p);Y.append(y);P.append(n)
 assert Y==sorted(set(Y));return tuple(Y),tuple(P),p
class RawLookup:
 def __init__(self,Y,P,rows):self.Y=tuple(Y);self.P=tuple(P);self.rows=dict(rows);self.base=normalize([2*n+1 for n in P])
 def predict(self,d):return normalize([2*n+1 for n in self.rows[d]])if d in self.rows else self.base
 def wire(self):return b'RFL1'+labels_pack(self.Y,self.P)+put(len(self.rows))+b''.join(field(k)+b''.join(put(n)for n in c)for k,c in sorted(self.rows.items()))
 @classmethod
 def read(cls,w):
  Y,P,p=labels_read(w,4);n,p=get(w,p);R={}
  for _ in range(n):
   k,p=readfield(w,p);c=[]
   for _ in Y:v,p=get(w,p);c.append(v)
   R[k]=tuple(c)
  M=cls(Y,P,R);assert M.wire()==w and p==len(w);return M
class RawBag:
 def __init__(self,Y,P,counts):
  self.Y=tuple(Y);self.P=tuple(P);self.counts=tuple(dict(c)for c in counts);self.V=sorted(set().union(*(set(c)for c in counts)));self.base=normalize([2*n+1 for n in P]);self.total=[sum(c.values())for c in counts]
 def predict(self,f):
  K=len(self.V)+1;Q=[]
  for b,c,n in zip(self.base,self.counts,self.total):
   q=b
   for k,v in f.items():q*=F(2*c.get(k,0)+1,2*n+K)**v
   Q.append(q)
  return normalize(Q)
 def wire(self):
  I={k:i for i,k in enumerate(self.V)}
  return b'RBG1'+labels_pack(self.Y,self.P)+put(len(I))+b''.join(field(k)for k in self.V)+b''.join(put(len(c))+b''.join(put(I[k])+put(v)for k,v in sorted(c.items()))for c in self.counts)
 @classmethod
 def read(cls,w):
  Y,P,p=labels_read(w,4);n,p=get(w,p);V=[]
  for _ in range(n):x,p=readfield(w,p);V.append(x)
  C=[]
  for _ in Y:
   n,p=get(w,p);c={}
   for _ in range(n):k,p=get(w,p);v,p=get(w,p);c[V[k]]=v
   C.append(c)
  M=cls(Y,P,C);assert M.wire()==w and p==len(w);return M
