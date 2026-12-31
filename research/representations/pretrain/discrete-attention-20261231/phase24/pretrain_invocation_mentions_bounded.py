"""Certified recent-mention projection for IVK1's proper directional+reset latent law.
No training/estimation. Retained probabilities are LOWER, never renormalized. A missing old state is NOT the
original endpoint. Can return unresolved; exact full ABI (separate) remains unchanged."""
from fractions import Fraction as F
from mention_pointer import params,prior
from mention_vector import inspect,next_masses

def cell_bounds(lo,delta):
 S=sum(lo);slack=min(delta,1-S)
 if S==0:return None if slack==0 else [(F(0),F(1)) for _ in lo]
 return [(v/(S+slack),(v+slack)/(S+slack)) for v in lo]
def best(lo,delta):
 if not lo:return None
 a=max(range(len(lo)),key=lo.__getitem__)
 if delta==0:return a if sum(lo) else None
 return a if all(i==a or lo[a]>v+delta for i,v in enumerate(lo)) else None

def bounded(I,cut,x,shapes,bound,q,g,h,K):
 n=cut.n
 if not n or not 0<=K<=n or sum(w for sh,w in shapes)!=1 or any(w<0 for sh,w in shapes):raise ValueError('n, K or shapes')
 if K==n:
  t,e,v,L=next_masses(I,cut,x,shapes,bound,q,g,h)
  return v+[e],F(0),dict(retained=K,full=n,method='exact',ledger=L)
 if K==0:return [F(0)]*257,F(1),dict(retained=0,full=n,method='no-states')
 if not 1<=q<=256:raise ValueError('q')
 # Full projection n>K, so last in this array is NOT true n-1: old shift past K is genuinely lost.
 u,v,z=params(g,h);rho=F(q,256);r=[(1-rho)*rho**j for j in range(K)] if q<256 else [F(1,n)]*K
 sp=[I.select(cut,j,True) for j in range(K)]
 raw=I.raw;first=[raw[a] for a,b in sp];Smax=max(len(sh)+1 for sh,w in shapes)
 def reset(row):return z*sum(row.values())+u*row.get(0,0)
 def val(c,row,j):return c*r[j]+(0 if row is None else u*row.get(j+1,0)+v*row.get(j-1,0))
 fore=r.copy();surv={1:sum(fore)}
 for ell in range(2,Smax+1):
  c=z*sum(fore)+u*fore[0];fore=[c*r[j]+(u*fore[j+1] if j+1<K else 0)+(v*fore[j-1] if j else 0) for j in range(K)]
  surv[ell]=sum(fore)
 delta=sum(w*(1-surv[len(sh)+1]) for sh,w in shapes)
 out=[F(0)]*257
 for sh,sw in shapes:
  state={0:None};D=tuple(sh)+(bound,)
  for i,d in enumerate(D):
   nxt={}
   for p,a in state.items():
    c=1 if a is None else reset(a)
    if p==len(x):
     # A first byte after an intermediate boundary may be ANY retained source first byte.
     for j in range(K):out[first[j]]+=sw*val(c,a,j)
     continue
    for j,(l,b) in enumerate(sp):
     kind,k=inspect(raw,l,b,d,x,p)
     if kind is None:continue
     m=val(c,a,j)
     if kind=='stop':out[k]+=sw*m
     elif kind=='end' and i+1==len(D):out[256]+=sw*m
     elif i+1<len(D):
      t=len(x) if kind=='end' else k;row=nxt.setdefault(t,{});row[j]=row.get(j,0)+m
   state=nxt
   if not state:break
 return out,min(delta,1-sum(out)),dict(retained=K,full=n,method='infinite-geometric-lower' if q<256 else 'exact-finite-uniform',max_slots=Smax)

def resolve_best(I,cut,x,shapes,bound,q,g,h,max_retained=None):
 # Doubling is a work schedule, not a theorem of numerical/physical optimum. Common tie = first index.
 # Cells 0..255 are bytes; EOS = 256. A decoder which forbids EOS or adds background must combine its own
 # correct utility/denominator and tie order. Don't claim unconditional lower bounds decide another action.
 n=cut.n;cap=n if max_retained is None else min(n,max_retained)
 if cap<0 or not n:raise ValueError('cap')
 K=min(1,cap);path=[]
 while True:
  lo,d,L=bounded(I,cut,x,shapes,bound,q,g,h,K);j=best(lo,d);path.append((K,d,j))
  if j is not None or K==cap:return j,lo,d,path
  K=min(cap,max(1,2*K))
