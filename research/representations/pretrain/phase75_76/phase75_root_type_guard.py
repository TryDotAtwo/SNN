"""Learn global parent-slot/child-root interface guards from exact compatible
raw derivation support. Unseen structural pairs default allowed. All banned
observed edges are absent from every source-compatible derivation, hence
joint removal preserves all matching numerators, reduces partitions, and
keeps proper causal native law. Actual type column quotient is exact.
"""
from phase75_sync_inside import *
from itertools import chain
from time import perf_counter

class Support:
 def __init__(self,P):
  self.P=P;self.n=len(P.rules);self.off={};k=0
  for j,r in enumerate(P.rules):
   for i in range(r.arity):self.off[j,i]=k;k+=self.n
  self.edge_count=k;self.Z={};self.C={};self.F={};self.calls=Counter()
 def query(self,x,y=None,prefix=False):
  D=self.Z if y is None else self.F if prefix else self.C;k=x if y is None else (x,y)
  if k in D:return D[k]
  P=self.P;n=P.node(x);root=edges=0
  if not n.total or (y is not None and not(P.prefix(x,y)if prefix else P.count(x,y))):return 0,0
  self.calls['input' if y is None else 'prefix' if prefix else 'exact']+=1
  for j,C in n.derivations:
   R=P.rules[j];A=(((),None),)if y is None else P.target_assignments(R,C,y,prefix)
   for V,Q in A:
    U=dict(V);e=0;valid=True
    for i,c in enumerate(C):
     a,b=self.query(c,U[i])if i in U else self.query(c,Q[1],True)if Q is not None and i==Q[0]else self.query(c)
     if not a:valid=False;break
     e|=b|(a<<self.off[j,i])
    if valid:root|=1<<j;edges|=e
  assert root;D[k]=(root,edges);return D[k]
 def decode(self,b):return {(j,i):tuple(k for k in range(self.n)if b>>(o+k)&1)for (j,i),o in self.off.items()if (b>>o)&((1<<self.n)-1)}

def rowwire(V,n):
 V=tuple(V);assert V==tuple(sorted(set(V)))and all(0<=x<n for x in V)and V
 a=b'\x00'+put(len(V))+b''.join(put(x)for x in V);m=sum(1<<x for x in V);z=m.to_bytes((n+7)//8,'little');b=b'\x01'+field(z);return min((a,b),key=lambda x:(len(x),x))
def rowread(z,n):
 if z[0]==0:
  m,p=get(z,1);V=[]
  for _ in range(m):x,p=get(z,p);V.append(x)
 elif z[0]==1:
  a,p=readfield(z,1);m=int.from_bytes(a,'little');assert len(a)==(n+7)//8 and m>>n==0;V=[i for i in range(n)if m>>i&1]
 else:raise ValueError('guard row')
 V=tuple(V);assert p==len(z)and rowwire(V,n)==z;return V
def rows_wire(D,n):return put(len(D))+b''.join(put(j)+put(i)+field(rowwire(V,n))for (j,i),V in sorted(D.items()))
def rows_read(z,p,n):
 m,p=get(z,p);D={}
 for _ in range(m):j,p=get(z,p);i,p=get(z,p);v,p=readfield(z,p);assert (j,i)not in D;D[j,i]=rowread(v,n)
 return D,p

def quotient(D,n):
 R=tuple(sorted(D));S={k:tuple((r,k in D[r])for r in R)for k in range(n)};Q=tuple(sorted(set(S.values())));idx={v:i for i,v in enumerate(Q)};T=tuple(idx[S[k]]for k in range(n));F={r:tuple(sorted({T[j]for j in D[r]}))for r in R};assert {r:tuple(j for j in range(n)if T[j]in V)for r,V in F.items()}==D;return T,F,len(Q)

@dataclass(frozen=True)
class GuardedModel:
 M:WeightedModel
 forbidden:dict
 @property
 def base(self):return self.M.base
 @property
 def gate(self):return self.M.gate
 def wire(self):
  n=len(self.M.weights);D=self.forbidden;assert all(0<=j<n and 0<=i<self.M.grammar.decoded[j].arity and V==tuple(sorted(set(V)))and V for (j,i),V in D.items());a=b'\x00'+rows_wire(D,n);T,F,k=quotient(D,n);b=b'\x01'+put(k)+b''.join(put(v)for v in T)+rows_wire(F,k);z=min((a,b),key=lambda s:(len(s),s));return b'SYG1'+field(self.M.wire())+z
 @classmethod
 def read(cls,z):
  assert z[:4]==b'SYG1';w,p=readfield(z,4);M=WeightedModel.read(w);n=len(M.weights);k=z[p];p+=1
  if k==0:D,p=rows_read(z,p,n)
  elif k==1:
   m,p=get(z,p);T=[]
   for _ in range(n):v,p=get(z,p);T.append(v)
   assert set(T)==set(range(m));F,p=rows_read(z,p,m);D={r:tuple(j for j,v in enumerate(T)if v in V)for r,V in F.items()}
  else:raise ValueError('guard format')
  Q=cls(M,D);assert p==len(z)and Q.wire()==z;return Q
 def table(self,raw,memory,seconds,*,return_inside=False):
  P=Inside(self.M.grammar.decoded,self.M.weights,memory,seconds);G=Typed(P,self.forbidden);A=[];match=0;mass=F(0);unres=0
  for i,c in captures(raw,ends(raw,b'\n'),1,0,1):
   if i>=len(raw)or not c[0]:continue
   x=c[0]
   try:
    Z=sum(G.query(x).values());T=Counter()
    if not Z:continue
    j=raw.find(b'\n',i);C=0;k=None
    if j<0:C=sum(G.query(x,raw[i:],True).values());k=(len(raw)-i,1)
    elif j+1==len(raw):C=sum(G.query(x,raw[i:j]).values());k=(len(raw)-i,1)
    elif raw[j+1]==10:C=sum(G.query(x,raw[i:j]).values());k=(j+2-i,0)
    assert 0<=C<=Z
    if C:T[k]=F(C,Z);mass+=F(C,Z);match+=1
    A.append((i,T))
   except (ResourceLimit,RecursionError):unres+=1
  V=dict(active=len(A),matched=match,matched_mass=float(mass),unresolved=unres,typed_calls=dict(G.calls),typed_named_bytes=G.named,**P.stats());return (ns_wire(A),V,G)if return_inside else (ns_wire(A),V)

class Typed:
 def __init__(self,P,D):self.P=P;self.D={r:set(z)for r,z in D.items()};self.Z={};self.C={};self.F={};self.calls=Counter();self.named=0
 def query(self,x,y=None,prefix=False):
  D=self.Z if y is None else self.F if prefix else self.C;k=x if y is None else(x,y)
  if k in D:return D[k]
  P=self.P;n=P.node(x);out=Counter()
  if not n.total or (y is not None and not(P.prefix(x,y)if prefix else P.count(x,y))):return out
  self.calls['input'if y is None else'prefix'if prefix else'exact']+=1
  for j,C in n.derivations:
   R=P.rules[j];A=(((),None),)if y is None else P.target_assignments(R,C,y,prefix)
   for V,Q in A:
    U=dict(V);z=P.weights[j]
    for i,c in enumerate(C):
     a=self.query(c,U[i])if i in U else self.query(c,Q[1],True)if Q is not None and i==Q[0]else self.query(c);F0=self.D.get((j,i),())
     z*=sum(v for k,v in a.items()if k not in F0)
     if not z:break
    if z:out[j]+=z
  D[k]=out;self.named+=sys.getsizeof(k)+sys.getsizeof(out)+sum(sys.getsizeof(j)+sys.getsizeof(v)for j,v in out.items());P.check()
  if self.named+P.bytes>P.memory:raise ResourceLimit('typed cache')
  return out
