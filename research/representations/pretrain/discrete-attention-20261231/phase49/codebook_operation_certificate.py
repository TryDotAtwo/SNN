"""Exact universal certification of raw greedy all-use operations on finite codebooks.

A pattern u=c(a) is safely replaceable for every encoded symbol word iff no
occurrence of u begins inside a non-a codeword followed by any codewords.
Occurrences starting inside an a word are skipped by the preceding aligned
greedy match. Necessity uses a fresh replacement marker; other replacements
may coincide accidentally. No claim about unencoded raw strings.
"""
from collections import deque
from all_use_rewrite_learner import apply

def concat(C,x):return tuple(t for a in x for t in C[a])
def alignment(C,a):
 if not C or any(not z for z in C.values()):raise ValueError('nonempty codewords required')
 u=tuple(C[a]);C={b:tuple(z)for b,z in C.items()};n=len(u)
 # suffix_completion[j] witness continuation in C* whose raw prefix is u[j:].
 D=[None]*(n+1);D[n]=()
 for j in range(n-1,-1,-1):
  for b,c in sorted(C.items()):
   q=min(len(c),n-j)
   if c[:q]!=u[j:j+q]:continue
   if len(c)>=n-j:D[j]=(b,);break
   if D[j+len(c)] is not None:D[j]=(b,)+D[j+len(c)];break
 for b,c in sorted(C.items()):
  if b==a:continue
  for k in range(len(c)):
   q=min(n,len(c)-k)
   if c[k:k+q]!=u[:q]:continue
   if q==n:return False,(b,)
   if D[q] is not None:return False,(b,)+D[q]
 return True,None
def unique_decode(C):
 """Exact finite residual (Sardinas-Patterson) constructive certificate."""
 C={a:tuple(x)for a,x in C.items()}
 if not C or any(not x for x in C.values()):raise ValueError('nonempty codewords required')
 Q=deque();seen=set()
 def add(r,s,L,R):
  # s=0 means concat(L) + r = concat(R); s=1 reverse.
  if not r:return (L,R)
  key=(r,s)
  if key not in seen:seen.add(key);Q.append((r,s,L,R))
  return None
 for a,u in C.items():
  for b,v in C.items():
   if a==b:continue
   if u==v:return False,((a,),(b,))
   if len(u)<len(v)and v[:len(u)]==u:add(v[len(u):],0,(a,),(b,))
 while Q:
  r,s,L,R=Q.popleft()
  for a,c in C.items():
   if r[:len(c)]==c:
    t=r[len(c):];z=add(t,s,L+(a,)if s==0 else L,R+(a,)if s==1 else R)
   elif c[:len(r)]==r:
    t=c[len(r):];z=add(t,1-s,L+(a,)if s==0 else L,R+(a,)if s==1 else R)
   else:continue
   if z is not None:
    A,B=z;assert A!=B and concat(C,A)==concat(C,B);return False,z
 return True,None
def certificate(C):
 # Unique raw deciphering and safe greedy content operations are different.
 ud,w=unique_decode(C);R={}
 fresh=object()
 for a in C:
  yes,q=alignment(C,a)
  if not yes:
   raw=concat(C,q);wanted=tuple(t for b in q for t in ((fresh,)if b==a else C[b]))
   got=apply(raw,tuple(C[a]),(fresh,));assert got!=wanted
  R[a]=(yes,q)
 return ud,w,R
def control():
 cases=[
 {'a':('x','x'),'b':('y',)}, # misaligned xx inside aa is harmless; aligned safe
 {'a':('0',),'b':('0','1')}, # uniquely decipherable but a rewrite unsafe inside b
 {'a':('0',),'b':('0','0')}, # ambiguous code
 {'a':('1','0'),'b':('0','1')}, # crossing occurrences
 ]
 from itertools import product
 N=0;out=[]
 for C in cases:
  ud,w,R=certificate(C)
  for a,(yes,q)in R.items():
   if yes:
    for n in range(5):
     for A in product(C,repeat=n):
      x=concat(C,A);z=tuple(t for b in A for t in (('@',)if b==a else C[b]))
      assert apply(x,tuple(C[a]),('@',))==z;N+=1
  out.append(dict(ud=ud,ambiguity=w,alignment=R))
 return dict(cases=out,controls=N)
if __name__=='__main__':
 import json;print(json.dumps(control()))
