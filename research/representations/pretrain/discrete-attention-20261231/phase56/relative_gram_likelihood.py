"""Global concave raw likelihood over finite stationary PSD relative kernels.
Exact admission and rational SDP dual/tangent certificate; no solver claim.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from rational_positional_shift import block_realize
from signed_hankel_native import psd
from certified_log_accumulation import canonical
from dyadic_gate_optimizer import ceilq

def rows(docs):
 """Events q_label,k_label,y,positive frozen base target mass."""
 for doc in docs:
  for t,(q,k,y,b)in enumerate(doc):
   b=F(b)
   if y not in (0,1)or not 0<b<1:raise ValueError('Bernoulli base')
   r=F(y)-(b if y else 1-b)
   # r=y−B1: if y=1,1-b; if y=0, b-1.
   yield q,r,tuple((t-1-s,a,2*z-1)for s,(_,a,z,_)in enumerate(doc[:t])),t

def admit(K,rho):
 rho=F(rho)
 if not 0<rho<1:raise ValueError('strict reserve')
 if any(F(K[0][i][i])>rho for i in range(len(K[0]))):raise ValueError('norm cap')
 return block_realize(K)
def ratio(q,r,P,t,K):
 if not t:return F(1)
 return 1+r*sum(F(K[l][q][a])*v for l,a,v in P)/t
def likelihood(K,rho,docs):
 M=admit(K,rho);C=Counter()
 for q,r,P,t in rows(docs):
  z=ratio(q,r,P,t,K);assert z>0
  C[z.numerator]+=1;C[z.denominator]-=1
 return canonical(C.items()),M.rank

def gradient(K,rho,docs,max_dim=None):
 M=admit(K,rho);L=len(K[0]);H=len(K);n=L*H
 if max_dim is not None and n>max_dim:raise ValueError('dual capacity')
 C=[[F(0)]*n for _ in range(n)]
 for q,r,P,t in rows(docs):
  if not t:continue
  z=ratio(q,r,P,t,K);assert z>0
  for l,a,v in P:
   i=q;j=l*L+a;w=r*v/(t*z)
   C[i][j]+=w/2;C[j][i]+=w/2
 return tuple(tuple(a)for a in C)
def gram(K):
 L=len(K[0]);H=len(K);n=H*L
 return tuple(tuple(F(K[s-t][a][b]if s>=t else K[t-s][b][a])for s in range(H)for b in range(L))for t in range(H)for a in range(L))
def annihilator(Z,L):
 n=len(Z);D=defaultdict(F)
 for i in range(n):
  t,a=divmod(i,L)
  for j in range(n):
   s,b=divmod(j,L);l=s-t
   if l<0:l,a0,b0=-l,b,a
   else:a0,b0=a,b
   if l==0:a0,b0=min(a0,b0),max(a0,b0)
   D[l,a0,b0]+=F(Z[i][j])
 return not any(D.values())
def dual(K,rho,C,D,Z):
 G=gram(K);n=len(G);L=len(K[0]);D=tuple(map(F,D))
 if len(D)!=n or any(d<0 for d in D)or not annihilator(Z,L):raise ValueError('dual')
 Y=tuple(tuple(F(D[i]if i==j else 0)-F(C[i][j])-F(Z[i][j])for j in range(n))for i in range(n))
 if not psd(Y):raise ValueError('PSD dual')
 linear_upper=F(rho)*sum(D);current=sum(F(c)*v for row,crow in zip(G,C)for v,c in zip(row,crow))
 return linear_upper-current
def easy_dual(K,rho,docs,max_dim=None):
 C=gradient(K,rho,docs,max_dim);n=len(C);D=tuple(sum(abs(a)for a in r)for r in C);Z=tuple((F(0),)*n for _ in range(n))
 u=dual(K,rho,C,D,Z);q,r=likelihood(K,rho,docs)
 # L(T)≤L(K)+u nats, exp(u)≤2^ceil(1.5*u).
 return canonical(tuple(q)+((2,ceilq(F(3,2)*max(F(0),u))),)),dict(rank=r,dual_dimension=n,tangent_gap_nats=str(u))
