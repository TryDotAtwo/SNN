"""Learn deterministic content/position address selectors from raw paired strings.
No supplied fragment boundaries, roles, rank cap or semantic source labels.
"""
from affine_address_template import numeric,spelling,encstr,uv,zig
from affine_address_grid import candidates as grid_candidates
from collections import Counter
from itertools import product
import time,json

def ordered(x,i,w,mode):
 J=[j for j,t in enumerate(x)if t==w]
 if mode==0:return tuple(reversed([j for j in J if j<i]))
 if mode==1:return tuple(j for j in J if j>i)
 if mode==2:return tuple(J)
 if mode==3:return tuple(sorted(J,key=lambda j:(abs(j-i),j)))
 raise ValueError(mode)
def selector_menu(x,i,j):
 S={(0,j-i),(1,j)}
 w=x[j]
 for mode in range(4):
  J=ordered(x,i,w,mode)
  if j in J:
   r=J.index(j);S.add((2,w,mode,r))
   if 0<=i<len(x) and x[i]==w:S.add((3,mode,r))
 return S
def position(s,x,i):
 k=s[0]
 if k==0:j=i+s[1]
 elif k==1:j=s[1]
 else:
  if k==2:_,w,mode,r=s
  else:
   _,mode,r=s
   if not 0<=i<len(x):return None
   w=x[i]
  J=ordered(x,i,w,mode)
  return J[r]if r<len(J)else None
 return j if 0<=j<len(x)else None
def selector_code(s):
 k=s[0]
 if k==0:return bytes([k])+uv(zig(s[1]))
 if k==1:return bytes([k])+uv(s[1])
 if k==2:return bytes([k])+encstr(s[1])+bytes([s[2]])+uv(s[3])
 return bytes([k,s[1]])+uv(s[2])
def atom_code(a):
 if a[0]==0:return b'\0'+encstr(a[1])
 _,f,s=a;return b'\1'+encstr(f[0])+encstr(f[1])+selector_code(s)
def emits(a,x,i,grid):
 if a[0]==0:return a[1]
 _,f,s=a;j=position(s,x,i)
 if j is None:return None
 k,b=grid[f];return spelling(f,k*j+b)
def atom_menu(t,x,i,grid):
 A={(0,t)};z=numeric(t)
 if z is not None and z[0]in grid:
  f,v=z;k,b=grid[f]
  if (v-b)%k==0:
   j=(v-b)//k
   if 0<=j<len(x):A.update((1,f,s)for s in selector_menu(x,i,j))
 return frozenset(A)
def choose(A):return min(A,key=lambda a:(len(atom_code(a)),atom_code(a)))
def encode(D,grid):
 b=bytearray(b'ASL1')+uv(len(grid))
 for f,(a,z)in sorted(grid.items()):b+=encstr(f[0])+encstr(f[1])+uv(zig(a))+uv(zig(z))
 b+=uv(len(D))
 for w,T in sorted(D.items()):
  b+=encstr(w)+uv(len(T))+b''.join(map(atom_code,T))
 return bytes(b)
def decode(x,D,grid):
 R=[]
 for i,w in enumerate(x):
  if w not in D:return None
  for a in D[w]:
   z=emits(a,x,i,grid)
   if z is None:return None
   R.append(z)
 return tuple(R)
class Stop(Exception):pass
def fit(pairs,seconds,allow_pointer=True):
 start=time.perf_counter();end=start+seconds
 T={}
 for x,y in pairs:
  x,y=tuple(x),tuple(y)
  if x in T and T[x]!=y:raise ValueError('nonfunction')
  T[x]=y
 rows=sorted(T.items(),key=lambda q:(len(q[0]),q[0]))
 G=grid_candidates(rows);families=tuple(sorted(f for f,z in G.items()if z['status']=='compatible'))
 menus=[(None,)+tuple(G[f]['grids'])if allow_pointer else(None,)for f in families]
 best=None;nodes=pruned=grids=0;complete=True
 def go(j,i,k,D,grid):
  nonlocal best,nodes,pruned
  if time.perf_counter()>=end:raise Stop()
  nodes+=1;small={w:tuple(choose(A)for A in T)for w,T in D.items()};b=encode(small,grid)
  if best is not None and len(b)>best[0]:pruned+=1;return
  if j==len(rows):
   assert all(decode(x,small,grid)==y for x,y in rows)
   q=(len(b),b,small,dict(grid))
   if best is None or q[:2]<best[:2]:best=q
   return
  x,y=rows[j]
  if i==len(x):
   if k==len(y):go(j+1,0,0,D,grid)
   return
  w=x[i]
  if w in D:
   F=D[w];z=y[k:k+len(F)]
   if len(z)!=len(F):return
   A=tuple(frozenset(a for a in s if emits(a,x,i,grid)==t)for s,t in zip(F,z))
   if all(A):go(j,i+1,k+len(F),D|{w:A},grid)
   return
  remaining=Counter(x[i:]);known=sum(n*len(D[u])for u,n in remaining.items()if u in D)
  cap=(len(y)-k-known)//remaining[w]
  for n in range(max(-1,cap)+1):
   A=tuple(atom_menu(t,x,i,grid)for t in y[k:k+n]);go(j,i+1,k+n,D|{w:A},grid)
 try:
  for V in product(*menus):
   if time.perf_counter()>=end:raise Stop()
   grid={f:z for f,z in zip(families,V)if z is not None};grids+=1;go(0,0,0,{},grid)
 except Stop:complete=False
 return dict(status='optimal'if complete and best else'infeasible'if complete else'unresolved',wire=None if best is None else best[0],dictionary=None if best is None else best[2],grid=None if best is None else tuple(sorted(best[3].items())),grids_examined=grids,nodes=nodes,pruned=pruned,seconds=time.perf_counter()-start)

def selftest():
 # Hidden target pointer semantics; fitter sees only whole raw pairs.
 def target(x):
  y=[]
  for i,w in enumerate(x):
   if w=='q':
    j=max(j for j in range(i)if x[j]=='a');y.extend(('opaque','p'+str(j)))
  return tuple(y)
 words=['a','ab','aba','aq','abq','abbq','baq','abaq','aqq','ababaqq','bbabq','aqbaq']
 P=[(tuple(x),target(tuple(x)))for x in words]
 r=fit(P,30,True);s=fit(P,30,False);x=tuple('bbaabbbbbqbaq')
 G=dict(r['grid']);D=r['dictionary']
 return dict(selector=r,literal_only=s,constructed_unseen=decode(x,D,G)==target(x))
if __name__=='__main__':print(json.dumps(selftest(),default=str))

def read_atom(data,i):
 from affine_address_template import readuv,readstr,unzig
 a=data[i];i+=1
 if a==0:
  t,i=readstr(data,i);return (0,t),i
 if a!=1:raise ValueError('atom tag')
 p,i=readstr(data,i);q,i=readstr(data,i);k=data[i];i+=1
 if k in (0,1):
  j,i=readuv(data,i);s=(k,unzig(j)if k==0 else j)
 elif k==2:
  w,i=readstr(data,i);m=data[i];r,i=readuv(data,i+1);s=(k,w,m,r)
 elif k==3:
  m=data[i];r,i=readuv(data,i+1);s=(k,m,r)
 else:raise ValueError('selector tag')
 return (1,(p,q),s),i
def read_grid(data,i):
 from affine_address_template import readuv,readstr,unzig
 n,i=readuv(data,i);grid={}
 for _ in range(n):
  p,i=readstr(data,i);q,i=readstr(data,i);a,i=readuv(data,i);b,i=readuv(data,i)
  grid[p,q]=unzig(a),unzig(b)
 return grid,i
def read_atoms(data,i):
 from affine_address_template import readuv
 n,i=readuv(data,i);T=[]
 for _ in range(n):
  a,i=read_atom(data,i);T.append(a)
 return tuple(T),i
def read(data):
 from affine_address_template import readuv,readstr
 if data[:4]!=b'ASL1':raise ValueError('magic')
 grid,i=read_grid(data,4);n,i=readuv(data,i);D={}
 for _ in range(n):
  w,i=readstr(data,i);T,i=read_atoms(data,i);D[w]=T
 if i!=len(data):raise ValueError('trailing bytes')
 return D,grid
