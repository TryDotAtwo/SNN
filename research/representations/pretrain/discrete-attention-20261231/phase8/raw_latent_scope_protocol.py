"""Raw matched worlds for address-scoped conventions. Fitter receives only .raw.
Rows of hints/queries/facts all use same observed byte vocabulary and field arity.
Train two independently hidden relation conventions. Test three, with unseen entity names.
"""
import itertools,random
from dataclasses import dataclass
@dataclass(frozen=True)
class Item:
 raw:bytes
 prefix:bytes
 answer:bytes
 demos:tuple
 bits:tuple
 wanted:tuple
 all_answers:tuple
 known_required:bool
def group(split,idx,n,m):
 r=random.Random('native-scope-v1/%s/%d/%d/%d'%(split,idx,n,m))
 words=[('%02x'%i).encode() for i in range(256) if i%2==(split!='train')]
 keys=r.sample(words,n+m);E=keys[:n];R=keys[n:];Ps=[]
 for _ in R:
  x=list(range(n));r.shuffle(x);Ps.append(x)
 inv=[[p.index(z) for z in range(n)] for p in Ps]
 def rec(x):return b' '.join(x)+b'\n'
 facts=[rec((E[s],R[k],E[p[s]])) for k,p in enumerate(Ps) for s in range(n)];r.shuffle(facts)
 def act(x,k,b):return (inv if b else Ps)[k][x]
 hints=[(k,r.randrange(n)) for k in range(m)];r.shuffle(hints)
 s=r.randrange(n);i,j=r.sample(range(m),2);Q=rec((E[s],R[i],R[j]))
 # All possible correct answers are only metadata for evaluation; no rejection sampling.
 modes=list(itertools.product((0,1),repeat=m))
 ans=tuple(E[act(act(s,i,bs[i]),j,bs[j])]+b'\n' for bs in modes)
 has={k:act(act(t,k,0),k,0)!=act(act(t,k,1),k,1) for k,t in hints}
 old=b''.join(facts);out=[]
 for b,y in zip(modes,ans):
  D=tuple((rec((E[t],R[k],R[k])),E[act(act(t,k,b[k]),k,b[k])]+b'\n') for k,t in hints)
  P=old+b''.join(x+a for x,a in D)+Q
  out.append(Item(P+y,P,y,D,b,(i,j),ans,bool(has[i] and has[j])))
 return out
def groups(split,n,m,B):
 gs=[];total=0
 while True:
  g=group(split,len(gs),n,m);l=sum(len(x.raw) for x in g)
  if total+l>B:return gs
  total+=l;gs.append(g)
