"""Actual portable adaptive CTA1 checkpoint + exact interval ledger
consumers. Full observed context trie labels and terminal counts; no
source pointers. Count structure vs frozen model CTM1 distinct."""
from ctw_adaptive import *
from ctw_mdl import uv,ul,vi,edgecost,compressed_children,log2int

def adaptive_wire(A,D=None,byte_cap=None):
 if D is not None and D<max(A.depth):raise ValueError("depth")
 # Actual wire bytes preflight before materializing long edge labels.
 H=4+ul(0 if D is None else D+1);Q=list(A.roots)
 while Q:
  j=Q.pop();c=A.term(j);H+=1+ul(c[0])+ul(c[1]);C=compressed_children(A,j)
  for b,k,L,x in C:H+=edgecost(L);Q.append(k)
 if byte_cap is not None and H>byte_cap:raise Refuse("adaptive checkpoint byte cap")
 w=bytearray(b"CTA1"+uv(0 if D is None else D+1));Q=[("node",j)for j in reversed(A.roots)]
 while Q:
  typ,x=Q.pop()
  if typ=="edge":
   j,b,k,L,key=x
   if key is None:key,L0=A.label(j,k,b,L);assert L==L0
   w+=uv(L)+(key>>1).to_bytes((L-1+7)//8,"little");Q.append(("node",k));continue
  j=x;C=compressed_children(A,j);w.append(sum(1<<b for b,k,L,x in C));c=A.term(j);w+=uv(c[0])+uv(c[1])
  for b,k,L,x in reversed(C):Q.append(("edge",(j,b,k,L,x)))
 assert len(w)==H
 return bytes(w)
def load_adaptive(w,precision=None):
 if w[:4]!=b"CTA1":raise ValueError("magic")
 d,i=vi(w,4);D=None if not d else d-1;M=Adaptive(D,precision=precision);A=M.A;cache={(0,0):A.one};roots=[]
 def get(c,base=(0,0),K=None):
  if c in cache:return cache[c]
  v=A.one if K is None else K;a,b=base
  # Exact controls may use direct KT; interval heavy-child reuse.
  if isinstance(A,Exact):v=kt(c)
  else:
   for x in range(a,c[0]):v=A.mul(v,A.exact(F(2*x+1,2*(x+b+1))))
   a=c[0]
   for y in range(b,c[1]):v=A.mul(v,A.exact(F(2*y+1,2*(a+y+1))))
  cache[c]=v;return v
 def node(key,d):
  nonlocal i
  if i>=len(w):raise ValueError("node")
  f=w[i];i+=1
  if f>3 or D is not None and d>D:raise ValueError("flags/depth")
  a,i=vi(w,i);b,i=vi(w,i)
  return [key,d,(a,b),[k for k in (0,1)if f>>k&1],[None,None],None]
 for _ in range(8):
  Q=[node(0,0)]
  while Q:
   x=Q[-1];key,d,t=x[:3]
   if x[3]:
    b=x[3].pop(0);n,i=vi(w,i);L=(n-1+7)//8
    if not n or i+L>len(w):raise ValueError("edge length")
    z=int.from_bytes(w[i:i+L],"little");i+=L
    if z>>max(0,n-1):raise ValueError("padding")
    y=node(key|(((z<<1)|b)<<d),d+n);y[-1]=b;Q.append(y)
   else:
    Q.pop();ch=tuple(x[4]);a,b=t;T=get(t);C=[(t,T)]
    for v in ch:
     if v is not None:a+=v.c[0];b+=v.c[1];C.append((v.c,v.K))
    c=(a,b)
    if d and not sum(c):raise ValueError("empty actual node")
    if d and not sum(t)and sum(v is not None for v in ch)==1:raise ValueError("uncompressed unary")
    if D is not None and d==D and any(ch):raise ValueError("past depth")
    q,K0=max(C,key=lambda v:sum(v[0]));K=get(c,q,K0);W=M.W(d,c,t,ch,K,T);v=Node(key,d,c,t,ch,K,T,W)
    if Q:Q[-1][4][x[-1]]=v
    else:roots.append(v)
 if i!=len(w):raise ValueError("trailing")
 M.roots=roots;M.reset();return M
def prob_bounds(q):
 if isinstance(q,F):return q,q
 return max(Z,q.lo.value()),min(O,q.hi.value())
def loss_ticks(v,b):
 """Rigorous -log2 evidence interval via bounded mantissa only,
 no giant exponent conversion. b caller score grid."""
 l,h=log2int(v.lo.m,b);a,c=log2int(v.hi.m,b);Q=1<<b
 return -c-v.hi.e*Q,-l-v.lo.e*Q
def batch_conditional(train,combined,D,p):
 # Both supplied arenas compiled same D (or same unbounded law).
 x,L=batch_interval(train,D,p);y,M=batch_interval(combined,D,p);A=Bounded(p);return A.div(y,x),dict(train=L,combined=M,division=dict(A.log))
