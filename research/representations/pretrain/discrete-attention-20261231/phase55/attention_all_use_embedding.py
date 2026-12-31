"""Exact all-use tied query/key embedding edits of causal relative
attention. Values are observed succeeding tokens, never future labels at
prediction time. Shared base probability is supplied at each target event.
"""
from fractions import Fraction as F
from collections import Counter,defaultdict
from rational_positional_shift import dot,mv,metric
from signed_hankel_native import mm,tr,num,uv,spd
from single_operator_metric import I
from certified_log_accumulation import canonical,select
from math import prod

def addv(a,b):return tuple(x+y for x,y in zip(a,b))
def subv(a,b):return tuple(x-y for x,y in zip(a,b))
def scale(a,b):return tuple(b*x for x in a)
def addm(A,B):return tuple(addv(a,b)for a,b in zip(A,B))
def wire_embeddings(Q,K):
 A=tuple(Q)+tuple(K);L=tuple(dict.fromkeys(A));D={x:i for i,x in enumerate(L)};d=len(Q[0]);n=len(Q)
 b=b'\1'+uv(n)+uv(d)+b''.join(num(x)for r in A for x in r)
 c=b'\2'+uv(n)+uv(d)+uv(len(L))+b''.join(num(x)for r in L for x in r)+b''.join(uv(D[r])for r in A)
 return min((b,c),key=lambda z:(len(z),z))

def precompute(U,G,Q,K,z,docs,base,beta):
 """For each document raw token IDs, score x_{t+1}|prefix x[:t+1].
 The one edited slot z can appear as query and/or key, every occurrence.
 Absolute-frame aggregation updates one value bucket per event.
 """
 d=len(G);zero=(F(0),)*d;Z=tuple(zero for _ in range(d));Inv=inverse_metric(U,G)
 R=[]
 for di,doc in enumerate(docs):
  Upos=I(d);Uneg=I(d);S=defaultdict(lambda:zero);M=defaultdict(lambda:Z);C=Counter();St=zero;Mt=Z
  for t in range(len(doc)-1):
   a=doc[t];y=doc[t+1];B=F(base(di,t,y))
   if not 0<B<=1:raise ValueError('base')
   if not t:R.append(('base',B))
   else:
    # Upos = U^(t-1) here, memory S stored in absolute frame.
    Sy=mv(Upos,S[y]);Sall=mv(Upos,St);My=mm(Upos,M[y]);Mall=mm(Upos,Mt)
    if a==z:R.append(('bilinear',B,C[y],t,Sy,Sall,My,Mall))
    else:
     w=mv(G,Q[a]);N=beta*C[y]+dot(w,Sy);D=beta*t+dot(w,Sall)
     R.append(('linear',B,N,D,tuple(dot(w,col)for col in zip(*My)),tuple(dot(w,col)for col in zip(*Mall))))
   # Add pair only after its value has been observed.
   v=mv(Uneg,K[a]);S[y]=addv(S[y],v);St=addv(St,v);C[y]+=1
   if a==z:M[y]=addm(M[y],Uneg);Mt=addm(Mt,Uneg)
   Uneg=mm(Inv,Uneg)
   if t:Upos=mm(U,Upos)
 return R

def inverse_metric(U,G):
 from rational_positional_shift import inverse
 return mm(mm(inverse(G),tr(U)),G)
def probability(row,G,beta,lam,K0,q,k):
 typ=row[0];B=row[1]
 if typ=='base':return B
 dk=subv(k,K0)
 if typ=='linear':
  _,_,N,D,a,b=row;N+=dot(a,dk);D+=dot(b,dk)
 else:
  _,_,C,n,Sy,St,My,Mt=row
  N=beta*C+metric(G,q,addv(Sy,mv(My,dk)))
  D=beta*n+metric(G,q,addv(St,mv(Mt,dk)))
 if not 0<=N<=D or D<=0:raise ValueError('kernel positivity')
 return (1-lam)*B+lam*N/D

def score_menu(U,G,beta,lam,Q,K,z,docs,base,candidates,Q2,K2):
 U=tuple(tuple(map(F,r))for r in U);G=tuple(tuple(map(F,r))for r in G);Q=tuple(tuple(map(F,r))for r in Q);K=tuple(tuple(map(F,r))for r in K)
 beta=F(beta);lam=F(lam);Q2=F(Q2);K2=F(K2)
 if not 0<=lam<1 or beta<=0 or Q2<0 or K2<0 or beta*beta<=Q2*K2 or not spd(G) or mm(mm(tr(U),G),U)!=G:raise ValueError('contract')
 if len(Q)!=len(K) or not 0<=z<len(Q) or any(len(x)!=len(G)for x in Q+K) or any(not 0<=a<len(Q)for doc in docs for a in doc):raise ValueError('shape')
 if any(metric(G,q,q)>Q2 for q in Q)or any(metric(G,k,k)>K2 for k in K):raise ValueError('norm')
 R=precompute(U,G,Q,K,z,docs,base,beta);menu=[(Q[z],K[z])]+list(candidates);scores=[];sizes=[];raw=[]
 for q,k in menu:
  q=tuple(map(F,q));k=tuple(map(F,k))
  if len(q)!=len(G) or len(k)!=len(G) or metric(G,q,q)>Q2 or metric(G,k,k)>K2:raise ValueError('candidate norm')
  C=Counter()
  for row in R:
   p=probability(row,G,beta,lam,K[z],q,k);C[p.numerator]+=1;C[p.denominator]-=1
  raw.append(canonical(C.items()))
  QQ=Q[:z]+(q,)+Q[z+1:];KK=K[:z]+(k,)+K[z+1:];b=len(wire_embeddings(QQ,KK));sizes.append(b);C[2]-=8*b;scores.append(canonical(C.items()))
 j,st=select(scores)
 return j,raw,dict(events=len(R),candidates=len(menu),code_bytes=sizes,selector=st,representations=dict(Counter(r[0]for r in R)))
