"""Causal raw-symbol model with learned integer subsequence features and ternary amplitudes.

Only raw documents (including declared end boundaries) are consumed. A proper
suffix-count base is paid as part of the checkpoint. All-use ternary edits of
a feature coefficient are scored by exact rational likelihood ratios, with
code price and safe gain bounds. No gradient, target role, or gold segmentation.
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from affine_address_template import uv
from itertools import product
import time,math

# STOP=0 is outside the raw symbol IDs 1..q-1.
def events(docs):
 C=defaultdict(Counter)
 for doc in docs:
  x=()
  for t in tuple(doc)+(0,):
   C[x][t]+=1
   if t:x=x+(t,)
 return tuple(sorted(C.items(),key=lambda z:(len(z[0]),z[0])))
def base_fit(E,q,L):
 B=defaultdict(Counter);T=Counter()
 for x,C in E:
  h=x[-L:]if L else ();B[h].update(C);T.update(C)
 return L,dict(B),T
def base_counts(M,x,q):
 L,B,T=M;h=x[-L:]if L else ();C=B.get(h,T)
 return tuple(C.get(i,0)+1 for i in range(q))
def seq(x):return uv(len(x))+b''.join(map(uv,x))
def table(C):
 return uv(len(C))+b''.join(uv(i)+uv(n)for i,n in sorted(C.items())if n)
def base_wire(M,q):
 L,B,T=M
 return b'CSF1'+uv(q)+uv(L)+table(T)+uv(len(B))+b''.join(seq(h)+table(C)for h,C in sorted(B.items()))
def feature_code(f,y,w):
 u,h,m=f
 return seq(u)+seq(h)+uv((4*y+m)*2+int(w<0))
def wire(M,q,W):
 return base_wire(M,q)+uv(len(W))+b''.join(feature_code(f,y,w)for (f,y),w in sorted(W.items()))
def likelihood(M,q,W,E):
 A=[]
 for x,C in E:
  D=base_counts(M,x,q);den=sum(D);z=[0]*q
  for (f,y),w in W.items():z[y]+=w*value(f,x)
  Z=den*(1+sum(a*a for a in z))
  A.append(F(1))
  for y,k in C.items():A[-1]*=F(D[y]+den*z[y]*z[y],Z)**k
 return math.prod(A)
def base_select(E,q):
 best=None;R=[]
 for L in range(max(map(lambda z:len(z[0]),E))+1):
  M=base_fit(E,q,L);p=likelihood(M,q,{},E);w=wire(M,q,{})
  s=p/F(1<<(8*len(w)))
  R.append(dict(order=L,wire=len(w),nll=-math.log2(p.numerator)+math.log2(p.denominator)))
  if best is None or s>best[0]:best=s,M,p
 return best[1],best[2],R
def count_word(x,u):
 if not u:return 1
 C=[1]+[0]*len(u)
 for a in x:
  for j in range(len(u)-1,-1,-1):
   if u[j]==a:C[j+1]+=C[j]
 return C[-1]
def transform(n,m):
 if m==0:return n
 if m==1:return n&1
 if m==2:return int(n>0)
 if m==3:return 1-(n&1)
 raise ValueError(m)
def value(f,x):
 u,h,m=f
 if len(h)>len(x)or(h and x[-len(h):]!=h):return 0
 return transform(count_word(x,u),m)
def subcounts(x):
 D={():1}
 for a in x:
  for u,n in tuple(D.items()):D[u+(a,)]=D.get(u+(a,),0)+n
 return D
def candidates(E,q,M,deadline):
 # Complete finite menu of observed raw subsequences and observed suffixes.
 # Gate likelihood bounds can reject all feature codes if even perfect fit
 # on that entire gate could not cover the minimal offered record overhead.
 P=defaultdict(dict);G=defaultdict(list);D=[];total=[]
 for i,(x,C)in enumerate(E):
  b=base_counts(M,x,q);z=sum(b);D.append(b);total.append(sum(C.values()))
  for n in range(len(x)+1):G[x[-n:]if n else()].append(i)
  for u,n in subcounts(x).items():P[u][i]=n
 gates=[];gprune=0
 for h,I in G.items():
  # For initial feature insertion code always includes at least u length,
  # actual h, and packed output/type/sign byte; count framing never decreases.
  minbytes=len(seq(()))+len(seq(h))+1
  T=F(1)
  for i in I:
   for y,n in E[i][1].items():T*=F(sum(D[i]),D[i][y])**n
  if T<=1<<(8*minbytes):gprune+=1;continue
  gates.append((h,I))
 V={};checked=0;complete=True
 # Shorter code first for deterministic anytime menu, no excluded semantics
 # claimed for deadline.
 for h,I in sorted(gates,key=lambda z:(len(z[0]),z[0])):
  for u,B in sorted(P.items(),key=lambda z:(len(z[0]),z[0])):
   if time.perf_counter()>=deadline:complete=False;break
   for m in range(4):
    z=tuple((i,v)for i in I if (v:=transform(B.get(i,0),m)))
    if not z:continue
    f=u,h,m;checked+=1
    # Identical TRAIN feature vectors: choose shortest, deterministic code.
    # This does not assert equality outside TRAIN.
    if z not in V or (len(feature_code(f,0,1)),feature_code(f,0,1))<(len(feature_code(V[z],0,1)),feature_code(V[z],0,1)):V[z]=f
  if not complete:break
 return {f:z for z,f in V.items()},dict(gates=len(gates),gate_pruned=gprune,raw_menu=checked,unique=len(V),complete=complete)
def delta(E,B,Z,A,fvec,y,oldw,neww):
 # Exact all-use ratio with integer factor multiplicities. Only one output
 # amplitude changes; every actual context's normalizer is updated.
 X=defaultdict(int);d=neww-oldw
 for i,v in fvec:
  q=B[i];den=sum(q);a=A[i][y];b=a+d*v;z=Z[i];z1=z+b*b-a*a
  n=sum(E[i][1].values());k=E[i][1].get(y,0)
  X[z]+=n;X[z1]-=n
  if k:X[q[y]+den*b*b]+=k;X[q[y]+den*a*a]-=k
 N=D=1
 for a,k in X.items():
  if k>0:N*=a**k
  elif k<0:D*=a**(-k)
 return F(N,D)
def fit(docs,q,seconds):
 start=time.perf_counter();end=start+seconds;E=events(docs)
 M,p,Bas=base_select(E,q);B=[base_counts(M,x,q)for x,C in E]
 V,meta=candidates(E,q,M,end)
 W={};A=[[0]*q for _ in E];Z=[1]*len(E);cost=len(wire(M,q,W));initial=cost
 rounds=[];evals=0;complete=meta['complete']
 # Safe gate pruning is valid for initial insertion, but later interactions
 # could make formerly pruned gates useful. This is a local initially offered
 # menu; explicitly not a global feature/architecture optimum.
 while time.perf_counter()<end:
  best=None
  for f,z in V.items():
   if time.perf_counter()>=end:complete=False;break
   for y in range(q):
    old=W.get((f,y),0)
    for w in (-1,0,1):
     if w==old:continue
     H=dict(W)
     if w:H[f,y]=w
     else:H.pop((f,y),None)
     n=len(wire(M,q,H));bits=8*(n-cost)
     # Perfect local likelihood upper. Increases in amplitude square only
     # help target y, while decreases only help other observed targets.
     # For simplicity use universally valid whole affected likelihood bound
     # for insertion; exact ratio handles all interactions.
     if bits>0:
      U=F(1)
      for i,v in z:
       q0=B[i];den=sum(q0)
       for k,c in E[i][1].items():
        U*=F(den*Z[i],q0[k]+den*A[i][k]**2)**c
       if U>1<<bits:break
      if U<=1<<bits:continue
     r=delta(E,B,Z,A,z,y,old,w);evals+=1
     s=r/F(1<<bits)if bits>=0 else r*(1<<(-bits))
     if s<=1:continue
     item=(s,feature_code(f,y,w if w else 1),f,y,w,r,n,H)
     if best is None or s>best[0]or(s==best[0]and item[1]<best[1]):best=item
  if best is None:break
  s,_,f,y,w,r,n,H=best;d=w-W.get((f,y),0)
  for i,v in V[f]:
   a=A[i][y];A[i][y]+=d*v;Z[i]+=A[i][y]**2-a*a
  W=H;cost=n;p*=r
  rounds.append(dict(f=f,y=y,w=w,bytes=cost,paid_gain_bits=math.log2(s.numerator)-math.log2(s.denominator)))
  if not complete:break
 assert p==likelihood(M,q,W,E)
 return (M,q,W),dict(base=Bas,base_order=M[0],initial_wire=initial,wire=cost,events=sum(sum(C.values())for x,C in E),contexts=len(E),menu=meta,complete_local=complete,evaluated=evals,rounds=rounds,seconds=time.perf_counter()-start,train_nll=-math.log2(p.numerator)+math.log2(p.denominator))

def predict(model,x):
 M,q,W=model;D=base_counts(M,x,q);den=sum(D);A=[0]*q
 for(f,y),w in W.items():A[y]+=w*value(f,x)
 Z=den*(1+sum(a*a for a in A))
 return tuple(F(n+den*a*a,Z)for n,a in zip(D,A))
def evaluate(model,docs):
 p=F(1);n=0;last=0;k=0
 for doc in docs:
  x=()
  for t in tuple(doc)+(0,):
   Q=predict(model,x);assert sum(Q)==1;p*=Q[t];n+=1
   if t:x=x+(t,)
  if doc:
   Q=predict(model,tuple(doc[:-1]));last+=max(range(len(Q)),key=lambda i:(Q[i],-i))==doc[-1];k+=1
 return dict(events=n,nll=-math.log2(p.numerator)+math.log2(p.denominator),last_exact=last,docs=k)
def control():
 # One constructed raw-sequence study: hidden long-range parity generator;
 # training uses no input/target separation, no marker role label.
 def raw(x):return x+(3,4+(x.count(1)&1))
 D=[raw(x)for n in range(8)for x in product((1,2),repeat=n)]
 T=[raw(x)for x in product((1,2),repeat=8)]
 M,r=fit(D,6,120)
 r['fresh_constructed']=evaluate(M,T);r['base_fresh']=evaluate((M[0],M[1],{}),T)
 return r
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from affine_address_template import readuv
 if data[:4]!=b'CSF1':raise ValueError('magic')
 q,i=readuv(data,4);L,i=readuv(data,i)
 def rt(i):
  n,i=readuv(data,i);C={}
  for _ in range(n):a,i=readuv(data,i);c,i=readuv(data,i);C[a]=c
  return Counter(C),i
 def rs(i):
  n,i=readuv(data,i);x=[]
  for _ in range(n):a,i=readuv(data,i);x.append(a)
  return tuple(x),i
 T,i=rt(i);n,i=readuv(data,i);B={}
 for _ in range(n):h,i=rs(i);C,i=rt(i);B[h]=C
 n,i=readuv(data,i);W={}
 for _ in range(n):
  u,i=rs(i);h,i=rs(i);v,i=readuv(data,i);w=-1 if v&1 else 1;t=v//2;y,m=divmod(t,4)
  if y>=q:raise ValueError('output')
  W[(u,h,m),y]=w
 if i!=len(data):raise ValueError('trailing bytes')
 return (L,B,T),q,W
