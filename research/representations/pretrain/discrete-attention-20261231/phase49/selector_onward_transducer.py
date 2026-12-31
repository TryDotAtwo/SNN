"""State-conditioned learned hard content/position routing, raw paired outputs."""
from latent_hard_selector import atom_menu,choose,emits,atom_code,encstr,uv,zig
from affine_address_grid import candidates as grid_candidates
from affine_onward_transducer import prefix_tree
from itertools import product
import time,json
def intersect(A,B):
 if A is None:return B
 if B is None:return A
 if len(A)!=len(B):raise ValueError('length')
 C=tuple(a&b for a,b in zip(A,B))
 if not all(C):raise ValueError('selector contradiction')
 return C
def initial_versions(pairs,grid):
 I,E0,F0,T=prefix_tree(pairs);E=[{}for _ in E0];F=[None]*len(F0)
 # Actual source/context and onward raw output fragments at every occurrence.
 for x,y in T.items():
  q=0
  for i,w in enumerate(x):
   r,a,Z=E0[q][w];assert a==i
   v=tuple(atom_menu(t,x,i,grid)for t in Z)
   if w in E[q]:s,A=E[q][w];assert s==r;v=intersect(A,v)
   E[q][w]=(r,v);q=r
  a,Z=F0[q];assert a==len(x);v=tuple(atom_menu(t,x,len(x),grid)for t in Z)
  F[q]=intersect(F[q],v)
 return I,E,F,T

def canonical(E,F,root):
 order=[root];idx={root:0}
 for q in order:
  for w,(r,A)in sorted(E[q].items()):
   if r not in idx:idx[r]=len(order);order.append(r)
 return [{w:(idx[r],A)for w,(r,A)in E[q].items()}for q in order],[F[q]for q in order]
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
   par[b]=a;F[a]=intersect(F[a],F[b])
   for w,(r,A)in E[b].items():
    if w not in E[a]:E[a][w]=(r,A);continue
    q,B=E[a][w];E[a][w]=(q,intersect(A,B));S.append((q,r))
  for q in range(len(E)):
   if root(q)==q:E[q]={w:(root(r),A)for w,(r,A)in E[q].items()}
  return canonical(E,F,root(0))
 except ValueError:return None
def chosen(E,F):
 return [{w:(r,tuple(choose(A)for A in T))for w,(r,T)in e.items()}for e in E],[None if T is None else tuple(choose(A)for A in T)for T in F]
def wire(I,E,F,grid):
 b=bytearray(b'AST1')+uv(len(grid))
 for f,(a,z)in sorted(grid.items()):b+=encstr(f[0])+encstr(f[1])+uv(zig(a))+uv(zig(z))
 b+=uv(len(I))+b''.join(map(encstr,I))+uv(len(E))
 for q,e in enumerate(E):
  T=F[q];b+=bytes([T is not None])
  if T is not None:b+=uv(len(T))+b''.join(map(atom_code,T))
  b+=uv(len(e))
  for w,(r,T)in sorted(e.items()):b+=encstr(w)+uv(r)+uv(len(T))+b''.join(map(atom_code,T))
 return bytes(b)
def decode(I,E,F,grid,x):
 q=0;y=list(I)
 def emit(T,i):
  z=[emits(a,x,i,grid)for a in T]
  return None if any(v is None for v in z)else z
 for i,w in enumerate(x):
  if w not in E[q]:return None
  q,T=E[q][w];z=emit(T,i)
  if z is None:return None
  y.extend(z)
 if F[q] is None:return None
 z=emit(F[q],len(x))
 return None if z is None else tuple(y+z)
def fit(pairs,seconds,allow_pointer=True,retain_versions=False):
 pairs=tuple(pairs);start=time.perf_counter();deadline=start+seconds
 G=grid_candidates(pairs);families=tuple(sorted(f for f,z in G.items()if z['status']=='compatible'))
 menus=[(None,)+tuple(G[f]['grids'])if allow_pointer else(None,)for f in families]
 best=None;runs=[];complete=True
 for V in product(*menus):
  if time.perf_counter()>=deadline:complete=False;break
  grid={f:z for f,z in zip(families,V)if z is not None};I,E,F,T=initial_versions(pairs,grid);A,B=chosen(E,F)
  assert all(decode(I,A,B,grid,x)==y for x,y in T.items())
  base=len(wire(I,A,B,grid));now=base;init=len(E);attempts=0;rounds=[]
  while time.perf_counter()<deadline:
   P=sorted(((a,b)for a in range(len(E))for b in range(a+1,len(E))),key=lambda q:(-len(set(E[q[0]])&set(E[q[1]])),q));progress=False
   for a,b in P:
    if time.perf_counter()>=deadline:complete=False;break
    attempts+=1;z=merge(E,F,a,b)
    if z is None:continue
    E1,F1=z;C,D=chosen(E1,F1);n=len(wire(I,C,D,grid))
    if n>=now:continue
    assert all(decode(I,C,D,grid,x)==y for x,y in T.items())
    E,F,now=E1,F1,n;rounds.append((len(E),now));progress=True;break
   if not progress:break
  if time.perf_counter()>=deadline:complete=False
  A,B=chosen(E,F);w=wire(I,A,B,grid);assert len(w)==now
  q=(now,w,I,A,B,grid)
  if best is None or q[:2]<best[:2]:best=q;versions=(I,E,F,grid)
  runs.append(dict(grid=tuple(sorted(grid.items())),initial_states=init,states=len(E),initial_wire=base,wire=now,attempts=attempts,rounds=rounds))
 return None if best is None else (versions if retain_versions else best[2:]),dict(status='complete_local_menu'if complete else'unresolved',runs=runs,wire=None if best is None else best[0],seconds=time.perf_counter()-start)
def selftest():
 # Source-only hidden state and nonlocal input-content pointer.
 def target(x):
  y=[];s=0
  for i,w in enumerate(x):
   if w=='b':s^=1
   elif w=='q':
    if s:y.extend(('role1','p'+str(i),'extra'))
    else:y.extend(('role0','p'+str(max(j for j in range(i)if x[j]=='a'))))
  return tuple(y)
 X=[('a',)+x for n in range(4)for x in product(('a','b','q'),repeat=n)];P=[(x,target(x))for x in X]
 G,r=fit(P,30,True);H,s=fit(P,30,False);z=tuple('abbqbbabqbq')
 return dict(selector=r,literal=s,constructed_unseen=decode(*G,z)==target(z),literal_unseen=decode(*H,z)==target(z))
if __name__=='__main__':print(json.dumps(selftest()))

def read(data):
 from affine_address_template import readuv,readstr
 from latent_hard_selector import read_grid,read_atoms
 if data[:4]!=b'AST1':raise ValueError('magic')
 grid,i=read_grid(data,4);n,i=readuv(data,i);I=[]
 for _ in range(n):
  w,i=readstr(data,i);I.append(w)
 n,i=readuv(data,i);E=[];F=[]
 for _ in range(n):
  tag=data[i];i+=1
  if tag==0:F.append(None)
  elif tag==1:
   T,i=read_atoms(data,i);F.append(T)
  else:raise ValueError('terminal tag')
  m,i=readuv(data,i);e={}
  for _ in range(m):
   w,i=readstr(data,i);r,i=readuv(data,i);T,i=read_atoms(data,i)
   if r>=n:raise ValueError('state')
   e[w]=r,T
  E.append(e)
 if i!=len(data):raise ValueError('trailing bytes')
 return tuple(I),E,F,grid
