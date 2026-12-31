"""Exact complexity/undecidability boundary compilers for actual LVM1.
Source-only finite controls; no external data.
"""
from latent_program import *

def constant_zero(R=2):
 return Program(1,R,0,1,(0,)*R,0,(0,),{(0,DEFAULT):((Ins(HALT),1),)})

def compile_minsky(instructions,initial=0):
 """Deterministic two-counter machine, initial counters zero.
 inc(i,dst); dec(i,nonzero_dst,zero_dst); halt.
 Cursor positions are bounded counters. Overflow or fuel exhaustion
 returns fallback0, genuine halt emits1. Over ALL finite input word
 lengths, equivalence to constant_zero iff machine never halts."""
 I=tuple(tuple(a)for a in instructions);n=len(I)
 if not n or not 0<=initial<n:raise ValueError("machine")
 K=2*n+1;stop=2*n;R={(stop,DEFAULT):((Ins(HALT),1),)}
 for j,a in enumerate(I):
  q=2*j;r=q+1
  if a[0]=="halt"and len(a)==1:
   R[q,DEFAULT]=((Ins(EMIT,1,stop),1),);R[r,DEFAULT]=((Ins(HALT),1),);continue
  if a[0] not in ("inc","dec")or len(a)!=(3 if a[0]=="inc"else 4)or a[1]not in (0,1)or any(not isinstance(t,int)or not 0<=t<n for t in a[2:]):raise ValueError("instruction")
  c=a[1]
  if a[0]=="inc":
   R[q,DEFAULT]=((Ins(READ_F,c,r),1),)
   R[r,DEFAULT]=((Ins(JUMP,0,2*a[2]),1),)
   R[r,EOF]=((Ins(HALT),1),) # capacity overflow (not simulated transition)
  else:
   R[q,DEFAULT]=((Ins(READ_B,c,r),1),)
   R[r,DEFAULT]=((Ins(JUMP,0,2*a[2]),1),)
   R[r,EOF]=((Ins(JUMP,0,2*a[3]),1),)
 return Program(K,2,0,1,(2,2),0,(2*initial,),R)

def compile_cnf(clauses,n):
 """One fixed-fuel deterministic LVM1 slot evaluates arbitrary CNF.
 Input variable true iff corresponding raw byte==1; missing false.
 Every Boolean assignment realized by some finite raw input word.
 Output1 iff assignment satisfies CNF, else fallback0."""
 C=tuple(tuple(row)for row in clauses)
 if not isinstance(n,int)or n<0 or any(not isinstance(x,int)or isinstance(x,bool)or not x or abs(x)>n for row in C for x in row):raise ValueError("formula")
 if any(not row for row in C):return constant_zero(1)
 if not C:return Program(2,1,0,2,(0,),0,(0,),{(0,DEFAULT):((Ins(EMIT,1,1),1),),(1,DEFAULT):((Ins(HALT),1),)})
 E={};k=0
 for i,row in enumerate(C):
  for j,l in enumerate(row):E[i,j]=k;k+=abs(l)+2
 yes=k;no=k+1;K=k+2;R={(yes,DEFAULT):((Ins(EMIT,1,no),1),),(no,DEFAULT):((Ins(HALT),1),)}
 for i,row in enumerate(C):
  ok=E[i+1,0]if i+1<len(C)else yes
  for j,l in enumerate(row):
   q=E[i,j];k=abs(l);bad=E[i,j+1]if j+1<len(row)else no
   R[q,DEFAULT]=((Ins(SEEK_F,0,q+1),1),)
   for s in range(k):R[q+1+s,DEFAULT]=((Ins(READ_F,0,q+2+s),1),)
   r=q+k+1
   R[r,DEFAULT]=((Ins(JUMP,0,bad if l>0 else ok),1),)
   R[r,1]=((Ins(JUMP,0,ok if l>0 else bad),1),)
 # Acyclic forward blocks; enough fixed semantic fuel for all paths.
 return Program(K,1,0,K+1,(0,),0,(0,),R)
