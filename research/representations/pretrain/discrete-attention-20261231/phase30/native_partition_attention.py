"""Exact factorized content-addressed attention and tied finite edits.
Generic complete product of two finite index sets; separable positive weights.
Empty pointer support uses explicit declared full-domain fallback.
"""
from fractions import Fraction as Q
from collections import defaultdict,Counter
from random import Random
import json,time

def law(s,u):
 # return proper conditional vector over group indices; no target involved.
 s=tuple(sorted(set(s)))or tuple(range(len(u)));z=sum(u[i]for i in s);a=[Q(0)]*len(u)
 for i in s:a[i]=u[i]/z
 return a

def pointer(a,sets,u):
 assert len(a)==len(sets)and all(x>=0 for x in a)and sum(a)>0
 z=sum(a);parts=[law(s,u)for s in sets];p=[sum(w*x[i]for w,x in zip(a,parts))/z for i in range(len(u))];assert sum(p)==1
 return p,parts,[x/z for x in a]

def partial(parts,prior,F):
 return [sum(prior[j]*parts[j][i]for j in F)for i in range(len(parts[0]))],sum(prior[j]for j in F)

def target(R,C,aliases):return sum(R[r]*C[c]for r,c in aliases)

def delta_tied(R,C,RF,CF,fr,fc,alpha,beta,aliases):
 """Same finite replacement can scale both pointer families at once.
 RF,CF are *unnormalized partial mixture masses*; fr/fc corresponding prior mass.
 """
 a,b=alpha-1,beta-1;z=(1+a*fr)*(1+b*fc);assert z>0
 p=target(R,C,aliases);p1=target(RF,C,aliases);p2=target(R,CF,aliases);p12=target(RF,CF,aliases)
 return (p+a*p1+b*p2+a*b*p12)/z

def explicit(a,b,RS,CS,u,v,aliases):
 # Literal pair-of-pointer law for independent reference; each rectangle
 # weighted by u_r v_c normalized on that rectangle.
 P=Q(0);A,B=sum(a),sum(b)
 for k,s in enumerate(RS):
  s=set(s)or set(range(len(u)))
  for j,t in enumerate(CS):
   t=set(t)or set(range(len(v)));Z=sum(u[r]*v[c]for r in s for c in t)
   x=sum(u[r]*v[c]for r,c in aliases if r in s and c in t);P+=a[k]*b[j]*x/(A*B*Z)
 return P

def count_law(a,b,RS,CS,n,m):
 X=defaultdict(Q);Y=defaultdict(Q);out=defaultdict(Q)
 for w,s in zip(a,RS):X[len(set(s))or n]+=w/sum(a)
 for w,s in zip(b,CS):Y[len(set(s))or m]+=w/sum(b)
 for x,p in X.items():
  for y,q in Y.items():out[x*y]+=p*q
 assert sum(out.values())==1;return dict(out)

def test():
 t=time.perf_counter();r=Random(539);n=0;m=0;cases=[]
 for _ in range(240):
  R=r.randrange(1,9);C=r.randrange(1,9);K=r.randrange(1,7);L=r.randrange(1,7)
  A=[Q(r.randrange(1,8))for _ in range(K)];B=[Q(r.randrange(1,8))for _ in range(L)];u=[Q(r.randrange(1,8),r.randrange(1,5))for _ in range(R)];v=[Q(r.randrange(1,8),r.randrange(1,5))for _ in range(C)];RS=[{i for i in range(R)if r.randrange(2)}for _ in A];CS=[{j for j in range(C)if r.randrange(2)}for _ in B];Y={(i,j)for i in range(R)for j in range(C)if r.randrange(3)==0}
  p,parts,a=pointer(A,RS,u);q,ps,b=pointer(B,CS,v);assert target(p,q,Y)==explicit(A,B,RS,CS,u,v,Y);n+=1
  F={i for i in range(K)if r.randrange(2)};G={i for i in range(L)if r.randrange(2)};f,x=partial(parts,a,F);g,y=partial(ps,b,G)
  # One shared exponent replacement applies across both roles, sometimes
  # distinct signs/rates. Compare exact simultaneous change, not sum of deltas.
  for s,t0 in [(Q(2),Q(2)),(Q(1,2),Q(1)),(Q(1),Q(3)),(Q(2),Q(1,2))]:
   z=delta_tied(p,q,f,g,x,y,s,t0,Y);AA=[a0*s if j in F else a0 for j,a0 in enumerate(A)];BB=[b0*t0 if j in G else b0 for j,b0 in enumerate(B)];assert z==explicit(AA,BB,RS,CS,u,v,Y);n+=1
  a0=count_law(A,B,RS,CS,R,C);a1=defaultdict(Q)
  for j,s in enumerate(RS):
   for k,t0 in enumerate(CS):a1[(len(s)or R)*(len(t0)or C)]+=A[j]*B[k]/(sum(A)*sum(B))
  assert a0==a1;m+=1
  cases.append(dict(rows=R,cols=C,pointers=[K,L],literal_pair_states=K*L,group_incidence=sum(len(s)or R for s in RS)+sum(len(s)or C for s in CS),alias_cells=len(Y)))
 out=dict(exact_attention_and_edit_checks=n,exact_count_pushforward_checks=m,seconds=time.perf_counter()-t,cases=cases,scope='generic constructed complete product domains/separable positive weights; no observed table or language data')
 open('native_partition_attention_check.json','w').write(json.dumps(out,indent=2));print({k:v for k,v in out.items()if k!='cases'})
if __name__=='__main__':test()
