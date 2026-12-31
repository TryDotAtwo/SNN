"""Onward prefix transducer with exact paid affine-position state merging.
Restricted state-merge menu (no arbitrary output pushing); not OSTIA completeness.
"""
from latent_address_lexicon import impose
from affine_address_template import numeric,shift,encstr,zig,uv
from collections import defaultdict,deque
from itertools import product
import time,json

def lcp(A,B):
 i=0
 while i<min(len(A),len(B))and A[i]==B[i]:i+=1
 return A[:i]
def prefix_tree(pairs):
 T={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in T and T[x]!=y:raise ValueError('nonfunction')
  T[x]=y
 edges=[{}];final=[None];depth=[0]
 for x,y in T.items():
  q=0
  for w in x:
   if w not in edges[q]:
    edges[q][w]=len(edges);edges.append({});final.append(None);depth.append(depth[q]+1)
   q=edges[q][w]
  final[q]=y
 P=[None]*len(edges)
 for q in reversed(range(len(edges))):
  A=[P[r]for r in edges[q].values()]
  if final[q] is not None:A.append(final[q])
  z=A[0]
  for a in A[1:]:z=lcp(z,a)
  P[q]=z
 E=[{w:(r,depth[q],P[r][len(P[q]):])for w,r in e.items()}for q,e in enumerate(edges)]
 F=[None if y is None else (depth[q],y[len(P[q]):])for q,y in enumerate(final)]
 return P[0],E,F,T
def pattern(F):
 return tuple((1,numeric(t)[0])if numeric(t)is not None else (0,t)for t in F)
def fragcode(a,F):return uv(a)+uv(len(F))+b''.join(map(encstr,F))
def choose(a,b):
 if len(a[1])!=len(b[1])or pattern(a[1])!=pattern(b[1]):raise ValueError('output shape conflict')
 return min((a,b),key=lambda q:(len(fragcode(*q)),fragcode(*q)))
def canonical(E,F,root):
 # BFS lexical state order, unreachable nodes omitted.
 order=[root];idx={root:0}
 for q in order:
  for w,(r,a,Z)in sorted(E[q].items()):
   if r not in idx:idx[r]=len(order);order.append(r)
 return [{w:(idx[r],a,Z)for w,(r,a,Z)in E[q].items()}for q in order],[F[q]for q in order]
def merge(E,F,u,v):
 E=[dict(q)for q in E];F=list(F);par=list(range(len(E)))
 def root(a):
  while par[a]!=a:a=par[a]
  return a
 S=[(u,v)]
 try:
  while S:
   a,b=map(root,S.pop())
   if a==b:continue
   if a>b:a,b=b,a
   par[b]=a
   if F[a] is None:F[a]=F[b]
   elif F[b] is not None:F[a]=choose(F[a],F[b])
   for w,(r,y,Z)in E[b].items():
    if w not in E[a]:E[a][w]=(r,y,Z);continue
    s,x,W=E[a][w];k,V=choose((x,W),(y,Z));E[a][w]=(s,k,V);S.append((s,r))
  for q in range(len(E)):
   if root(q)==q:E[q]={w:(root(r),a,z)for w,(r,a,z)in E[q].items()}
  return canonical(E,F,root(0))
 except ValueError:return None

def fit_coeff(init,E,F,T,allow_shift=True):
 K={}
 for x,y in T.items():
  if y[:len(init)]!=init:return None
  j=len(init);q=0
  for i,w in enumerate(x):
   if w not in E[q]:return None
   r,a,Z=E[q][w];K1=impose(Z,y[j:j+len(Z)],i-a,K,allow_shift)
   if K1 is None:return None
   K=K1;j+=len(Z);q=r
  if F[q] is None:return None
  a,Z=F[q];K1=impose(Z,y[j:j+len(Z)],len(x)-a,K,allow_shift)
  if K1 is None or j+len(Z)!=len(y):return None
  K=K1
 return K
def decode(init,E,F,K,x):
 q=0;out=list(init)
 for i,w in enumerate(x):
  if w not in E[q]:return None
  r,a,Z=E[q][w];out.extend(shift(Z,i-a,tuple(K.items())));q=r
 if F[q] is None:return None
 a,Z=F[q];out.extend(shift(Z,len(x)-a,tuple(K.items())));return tuple(out)
def wire(init,E,F,K):
 M=tuple(sorted((f,k)for f,k in K.items()if k));b=bytearray(b'ATS1')+uv(len(M))
 for f,k in M:b+=encstr(f[0])+encstr(f[1])+uv(zig(k))
 b+=uv(len(init))+b''.join(map(encstr,init))+uv(len(E))
 for q,e in enumerate(E):
  f=F[q];b+=bytes([f is not None])
  if f is not None:b+=fragcode(*f)
  b+=uv(len(e))
  for w,(r,a,Z)in sorted(e.items()):b+=encstr(w)+uv(r)+fragcode(a,Z)
 return bytes(b)
def fit(pairs,seconds,allow_shift=True):
 start=time.perf_counter();deadline=start+seconds
 I,E,F,T=prefix_tree(pairs);K=fit_coeff(I,E,F,T,allow_shift);assert K is not None
 base=len(wire(I,E,F,K));now=base;initial_states=len(E);attempts=0;rounds=[];done=False
 while time.perf_counter()<deadline:
  ok=False
  # Candidate ranking favors common observed outgoing labels, but never
  # claims excluded pairs impossible; exact all observed replay.
  pairs=sorted(((a,b)for a in range(len(E))for b in range(a+1,len(E))),key=lambda z:(-len(set(E[z[0]])&set(E[z[1]])),z))
  for a,b in pairs:
   if time.perf_counter()>=deadline:break
   attempts+=1;Z=merge(E,F,a,b)
   if Z is None:continue
   E1,F1=Z;K1=fit_coeff(I,E1,F1,T,allow_shift)
   if K1 is None:continue
   n=len(wire(I,E1,F1,K1))
   if n>=now:continue
   assert all(decode(I,E1,F1,K1,x)==y for x,y in T.items())
   E,F,K,now=E1,F1,K1,n;rounds.append((len(E),now));ok=True;break
  if not ok:done=time.perf_counter()<deadline;break
 assert all(decode(I,E,F,K,x)==y for x,y in T.items())
 return (I,E,F,K),dict(initial_states=initial_states,initial_wire=base,states=len(E),wire=now,coefficients=tuple(sorted(K.items())),rounds=rounds,attempts=attempts,complete_local_merge_pass=done,seconds=time.perf_counter()-start)
def selftest():
 # Hidden state/role and absolute position. All pairs are whole unsegmented
 # outputs; finite sample covers complete source strings through horizon4.
 def target(x):
  state=0;out=[]
  for i,w in enumerate(x):
   out.extend((('u' if state else 'v')+w,'p'+str(i)))
   if state:out.append('opaque')
   if w=='a':state^=1
  return tuple(out)
 X=[x for n in range(5)for x in product(('a','b'),repeat=n)];T=[(x,target(x))for x in X]
 G,r=fit(T,120,True);H,s=fit(T,120,False);w=tuple('abaababbab')
 return dict(affine=r,ordinary=s,constructed_unseen=(decode(*G,w)==target(w)),ordinary_unseen=(decode(*H,w)==target(w)))
if __name__=='__main__':print(json.dumps(selftest()))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 assert data[:4]==b'ATS1';i=4
 def u():
  nonlocal i
  q,i=readuv(data,i);return q
 def s():
  nonlocal i
  q,i=readstr(data,i);return q
 def frag():
  a=u();F=tuple(s()for _ in range(u()));return a,F
 K={}
 for _ in range(u()):
  f=(s(),s());k=unzig(u());assert k and f not in K;K[f]=k
 I=tuple(s()for _ in range(u()));E=[];F=[]
 for _ in range(u()):
  flag=data[i];i+=1;assert flag in (0,1);F.append(frag()if flag else None);d={}
  for _ in range(u()):
   w=s();r=u();a,Z=frag();assert w not in d;d[w]=(r,a,Z)
  E.append(d)
 assert i==len(data) and E and all(r<len(E)for e in E for r,a,z in e.values())
 assert wire(I,E,F,K)==data
 return I,E,F,K
