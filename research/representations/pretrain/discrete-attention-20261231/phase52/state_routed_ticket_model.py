"""Learn normalized ticket rows conditioned on a learned causal state feature.

Equivalent feature descriptors are shared. All output weights of each routed
state are optimized jointly, paid actual row rank code; source-only experiment
reuses learned CSF1 gate/operation candidates, not heldout or hand labels.
"""
from fractions import Fraction as F
from collections import defaultdict
from causal_squared_features import base_wire,base_counts,count_word,seq,events
from intrinsic_ticket_layers import block_opt,law,count,rank,unrank
from affine_address_template import uv,readuv
import math,time
def row_wire(row,q,K):
 if row is None:return b'\0'
 t0,v=row;D=t0+sum(v);x=(t0-1,)+v;caps=(K-1,)+(K,)*q
 n=count(caps,D-1);L=((n-1).bit_length()+7)//8
 return b'\1'+uv(D)+rank(x,caps).to_bytes(L,'little')
def module_wire(m,q):
 u,h,s,K,R=m
 return seq(u)+seq(h)+uv(s)+uv(K)+b''.join(row_wire(r,q,K)for r in R)
def wire(model):
 M,q,L=model
 return b'SRL1'+base_wire(M,q)[4:]+uv(len(L))+b''.join(module_wire(m,q)for m in L)
def route(m,x):
 u,h,s,K,R=m
 if h and (len(h)>len(x)or x[-len(h):]!=h):return None
 z=count_word(x,u);i=z&1 if s==0 else int(z>0)
 return R[i]
def predict(model,x):
 M,q,L=model;c=base_counts(M,x,q);D=sum(c);p=tuple(F(a,D)for a in c)
 for m in L:
  r=route(m,x)
  if r is not None:p=law(p,*r)
 return p
def likelihood(model,E):
 return math.prod(predict(model,x)[y]**n for x,C in E for y,n in C.items())
def choose_module(E,M,q,u,h,s,K,seconds):
 start=time.perf_counter();end=start+seconds;G=[[],[]]
 for x,C in E:
  if h and (len(h)>len(x)or x[-len(h):]!=h):continue
  z=count_word(x,u);i=z&1 if s==0 else int(z>0);a=base_counts(M,x,q);D=sum(a)
  for y,n in C.items():G[i].append((y,F(a[y],D),F(1),F(0),n))
 R=[];raw=F(1);complete=True;rows=0
 for g in G:
  if not g:R.append(None);continue
  _,r,A=block_opt(g,q,K,max(0,end-time.perf_counter()));complete&=r['complete'];rows+=len(A)
  base=math.prod(p**n for y,p,C,B,n in g);best=(F(1),None,F(1))
  for D,t0,v,p,L in A:
   row=(t0,v);b=len(row_wire(row,q,K))-1;ratio=p/base;paid=ratio/F(1<<(8*b))
   if paid>best[0]:best=paid,row,ratio
  _,row,z=best;R.append(row);raw*=z
 m=u,h,s,K,tuple(R);L=len(module_wire(m,q));paid=raw/F(1<<(8*L))
 return m,dict(complete=complete,raw_gain=raw,paid_gain=paid,rows=rows,wire=L,seconds=time.perf_counter()-start)

def fit_from_learned(E,old,seconds):
 M,q,W=old;start=time.perf_counter();end=start+seconds
 # Reuse actual learned gates and state algebra; no gold operation.
 C=set()
 for (u,h,s),y in W:
  if s in(1,3):C.add((u,h,0))
  if s==2:C.add((u,h,1))
 base=(M,q,());best=F(1),base;R=[]
 # Original ternary coefficients use 2 logical bits; compare all admissible
 # positive unsigned ticket widths up to that representation contract.
 for u,h,s in sorted(C):
  for b in range(1,3):
   if time.perf_counter()>=end:break
   K=(1<<b)-1;z,r=choose_module(E,M,q,u,h,s,K,end-time.perf_counter())
   if r['paid_gain']>best[0]:best=r['paid_gain'],(M,q,(z,))
   R.append(dict(feature=(u,h,s),ticket_bits=b,wire=r['wire'],complete=r['complete'],raw_gain_bits=math.log2(r['raw_gain'].numerator)-math.log2(r['raw_gain'].denominator),paid_gain_bits=math.log2(r['paid_gain'].numerator)-math.log2(r['paid_gain'].denominator)))
 return best[1],R
def control():
 from causal_squared_features import read as oldread,wire as oldwire,likelihood as oldlikelihood
 from itertools import product
 import pathlib,json
 old=oldread(pathlib.Path('causal_squared_source_model.bin').read_bytes())
 docs=[x+(3,4+(x.count(1)&1))for n in range(8)for x in product((1,2),repeat=n)]
 E=events(docs);M,R=fit_from_learned(E,old,30)
 a=oldlikelihood(*old,E);b=likelihood(M,E);L=len(wire(M));L0=len(oldwire(*old))
 def bits(p):return -math.log2(p.numerator)+math.log2(p.denominator)
 return dict(old_bytes=L0,new_bytes=L,old_nll=bits(a),new_nll=bits(b),paid_delta_vs_old=bits(a)+8*L0-bits(b)-8*L,models=R,modules=M[2])
if __name__=='__main__':
 import json;print(json.dumps(control()))

def read(data):
 from collections import Counter
 if data[:4]!=b'SRL1':raise ValueError('magic')
 q,i=readuv(data,4);L,i=readuv(data,i)
 def rt(i):
  n,i=readuv(data,i);C={}
  for _ in range(n):a,i=readuv(data,i);c,i=readuv(data,i);C[a]=c
  return Counter(C),i
 def rs(i):
  n,i=readuv(data,i);x=[]
  for _ in range(n):a,i=readuv(data,i);x.append(a)
  return tuple(x),i
 C,i=rt(i);n,i=readuv(data,i);B={}
 for _ in range(n):h,i=rs(i);t,i=rt(i);B[h]=t
 n,i=readuv(data,i);M=[]
 for _ in range(n):
  u,i=rs(i);h,i=rs(i);s,i=readuv(data,i);K,i=readuv(data,i);R=[]
  for _ in range(2):
   tag=data[i];i+=1
   if tag==0:R.append(None);continue
   if tag!=1:raise ValueError('row')
   D,i=readuv(data,i);caps=(K-1,)+(K,)*q;r=count(caps,D-1);z=((r-1).bit_length()+7)//8
   v=unrank(caps,D-1,int.from_bytes(data[i:i+z],'little'));i+=z;R.append((v[0]+1,v[1:]))
  M.append((u,h,s,K,tuple(R)))
 if i!=len(data):raise ValueError('trailing')
 return (L,B,C),q,tuple(M)
