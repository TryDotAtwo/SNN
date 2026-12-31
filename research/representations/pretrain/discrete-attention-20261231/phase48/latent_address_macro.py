"""Exact joint latent child-fragment + shared full-reference address macro.
Input grouping/decomposition and origins are offered raw, child outputs never supplied.
"""
from affine_address_template import encstr,uv,zig,shift
from latent_address_lexicon import impose
import time,json
def wire(T,D,K,arity):
 M=tuple(sorted((f,k)for f,k in K.items()if k));b=bytearray(b'LAM1')+uv(arity)+uv(len(M))
 for f,k in M:b+=encstr(f[0])+encstr(f[1])+uv(zig(k))
 b+=uv(len(D))
 for x,(a,F)in sorted(D.items()):
  b+=uv(len(x))+b''.join(map(encstr,x))+uv(zig(a))+uv(len(F))+b''.join(map(encstr,F))
 b+=uv(len(T))
 for k,v in T:b+=bytes([k])+(uv(v)if k else encstr(v))
 return bytes(b)
def decode(T,D,K,children,origin):
 out=[]
 for k,v in T:
  if not k:out.append(v);continue
  x=children[v]
  if x not in D:return None
  a,F=D[x];out.extend(shift(F,origin[v]-a,tuple(K.items())))
 return tuple(out)
class Stop(Exception):pass
def fit(rows,seconds):
 X=tuple((tuple(y),tuple(tuple(c)for c in C),tuple(o))for y,C,o in rows)
 assert X;arity=len(X[0][1]);assert all(len(C)==len(o)==arity for y,C,o in X)
 goal=tuple(len(y)for y,C,o in X);deadline=time.perf_counter()+seconds
 best=None;nodes=branches=pruned=0;memo={};complete=True
 def check():
  if time.perf_counter()>=deadline:raise Stop()
 def ref(j,p,D,K):
  # Sequentially enforce one shared reference in all observed targets,
  # assigning missing child output at its first referenced actual origin.
  def go(i,Q,A,B):
   nonlocal branches
   check()
   if i==len(X):
    yield tuple(Q),A,B;return
   y,C,o=X[i];x=C[j];a=o[j];pos=p[i]
   if x in A:
    base,F=A[x];z=y[pos:pos+len(F)];Z=impose(F,z,a-base,B,True)
    if Z is not None:
     branches+=1;yield from go(i+1,Q+[pos+len(F)],A,Z)
   else:
    for n in range(len(y)-pos+1):
     F=y[pos:pos+n];branches+=1
     yield from go(i+1,Q+[pos+n],A|{x:(0 if not F else a,F)},B)
  yield from go(0,[],D,K)
 def go(p,T,D,K):
  nonlocal best,nodes,pruned
  check();nodes+=1;b=wire(T,D,K,arity)
  if best is not None and len(b)>best[0]:pruned+=1;return
  key=(p,tuple(sorted(D.items())),tuple(sorted(K.items())))
  # Only exact physical template payload cost; equal-cost alternatives retained.
  z=sum(1+(len(uv(v))if k else len(encstr(v)))for k,v in T)
  front=memo.get(key,[])
  if any(a<z and c<=len(T) for a,c in front):pruned+=1;return
  memo[key]=[(a,c)for a,c in front if not (z<a and len(T)<=c)]+[(z,len(T))]
  if p==goal:
   assert all(decode(T,D,K,C,o)==y for y,C,o in X)
   q=(len(b),b,T,dict(D),dict(K))
   if best is None or q[:2]<best[:2]:best=q
   return
  # Candidate can introduce literal or references in any learned order.
  if all(i<len(y)for i,(y,C,o)in zip(p,X)):
   z=X[0][0][p[0]]
   if all(y[i]==z for i,(y,C,o)in zip(p,X)):go(tuple(i+1 for i in p),T+((0,z),),D,K)
  for j in range(arity):
   for q,A,B in ref(j,p,D,K):
    # Strict progress: a wholly empty shared reference never improves code.
    if q==p:continue
    go(q,T+((1,j),),A,B)
 try:go((0,)*len(X),(),{},{} )
 except Stop:complete=False
 return dict(status='optimal'if complete and best else'infeasible'if complete else'unresolved',wire=None if best is None else best[0],template=None if best is None else best[2],dictionary=None if best is None else [(x,a,F)for x,(a,F)in sorted(best[3].items())],coefficients=None if best is None else tuple(sorted(best[4].items())),nodes=nodes,branches=branches,pruned=pruned,memo_states=len(memo))

def selftest():
 # Hidden output meanings, reorder/reuse, relative origins all learned
 # from whole raw pairs, no observed child translation supplied.
 from itertools import product
 keys=[('a',),('b','b'),('c','c','c')]
 F={keys[0]:('u','p0'),keys[1]:('v','p1'),keys[2]:('w','p2')}
 K={( 'p',''):1}
 def y(a,b,o):
  return shift(F[b],o[1],tuple(K.items()))+shift(F[a],o[0],tuple(K.items()))+shift(F[b],o[1],tuple(K.items()))
 test=(keys[2],keys[0]);rows=[]
 for a,b in product(keys,repeat=2):
  if (a,b)==test:continue
  o=(0,len(a)+1);rows.append((y(a,b,o),(a,b),o))
 t=time.perf_counter();q=fit(rows,120);sec=time.perf_counter()-t
 if q['template'] is None:return dict(result=q,seconds=sec)
 D={x:(a,F)for x,a,F in q['dictionary']};K1=dict(q['coefficients']);T=q['template']
 o=(5,5+len(test[0])+1);correct=decode(T,D,K1,test,o)==y(*test,o)
 return dict(result=q,constructed_unseen_pair_and_origin=correct,seconds=sec)
if __name__=='__main__':print(json.dumps(selftest(),default=str))

def read(data):
 from affine_address_template import readuv,readstr,unzig
 assert data[:4]==b'LAM1';i=4
 def u():
  nonlocal i
  v,i=readuv(data,i);return v
 def s():
  nonlocal i
  v,i=readstr(data,i);return v
 arity=u();K={}
 for _ in range(u()):
  f=(s(),s());k=unzig(u());assert k and f not in K;K[f]=k
 D={}
 for _ in range(u()):
  x=tuple(s()for _ in range(u()));a=unzig(u());F=tuple(s()for _ in range(u()));assert x not in D and (F or not a);D[x]=(a,F)
 T=[]
 for _ in range(u()):
  k=data[i];i+=1;assert k in (0,1);v=u()if k else s();assert not k or v<arity;T.append((k,v))
 T=tuple(T);assert i==len(data)and wire(T,D,K,arity)==data
 return T,D,K,arity
