"""Portable exact streaming raw-byte probability for SGM1.
Boundary state + unfinished lexical choice state vectors, all paths preserved.
"""
import sys,json,time,hashlib
from pathlib import Path
from fractions import Fraction as F
import numpy as np
import segmental as S
import latent as L
class Decoder:
 def __init__(self,cp):
  b,self.n,lex,q=S.unpack(cp);self.lex=[b'']+lex;self.E,self.R,self.M,P=map(L.exact_rows,q);self.pi=P[0];self.B=S.base_table(b);self.reset()
 def reset(self):self.f=list(self.pi);self.pending={};self.prev=256;self.pos=0
 def basevector(self):
  row=self.B[self.prev];v=[F(1)]
  for depth in range(8):
   out=[]
   for i,p in enumerate(v):
    q=F(int(row[(1<<depth)+i-1]),256);out.extend((p*(1-q),p*q))
   v=out
  return v
 def starts(self):
  return [[self.f[s]*self.E[s][t] for s in range(self.n)] for t in range(len(self.lex))]
 def vector(self):
  V=self.starts();a=sum(V[0],F(0));p=[a*v for v in self.basevector()]
  for t,x in enumerate(self.lex[1:],1):p[x[0]]+=sum(V[t],F(0))
  for (t,k),v in self.pending.items():p[self.lex[t][k]]+=sum(v,F(0))
  assert sum(p,F(0))==1;return p
 def advance(self,y):
  V=self.starts();p=self.basevector()[y];bound=[F(0)]*self.n;open_={}
  def complete(t,v):
   W=sum(v,F(0))
   for s in range(self.n):bound[s]+=self.M[t][0]*v[s]+self.M[t][1]*W*self.R[t][s]
  complete(0,[p*x for x in V[0]])
  def add(t,k,v):
   k+=1
   if k==len(self.lex[t]):complete(t,v);return
   key=(t,k);old=open_.get(key)
   open_[key]=[a+b for a,b in zip(old,v)] if old is not None else v
  for t,x in enumerate(self.lex[1:],1):
   if x[0]==y:add(t,0,V[t])
  for (t,k),v in self.pending.items():
   if self.lex[t][k]==y:add(t,k,v)
  z=sum(bound,F(0))+sum((sum(v,F(0)) for v in open_.values()),F(0));assert z>0
  self.f=[x/z for x in bound];self.pending={k:[x/z for x in v] for k,v in open_.items()};self.prev=int(y);self.pos+=1
  if self.pos==S.DOC:self.reset()
  return z

def check(cp,initial,raw,lib):
 st=time.perf_counter();d=Decoder(cp);P=F(1);off=[0];ts=[];ls=[];bn=[]
 for i,y in enumerate(raw):
  v=d.vector();assert sum(v,F(0))==1 and all(x>0 for x in v);bn.append(int(d.basevector()[y]*(1<<64)));p=d.advance(y);assert p==v[y];P*=p
  ts.append(0);ls.append(1);s=raw[i:]
  for t,x in enumerate(d.lex[1:],1):
   n=min(len(s),len(x))
   if s[:n]==x[:n]:ts.append(t);ls.append(len(x) if len(x)<=len(s) else 0)
  off.append(len(ts))
 G=(np.array(off,np.int64),np.array(ts,np.uint16),np.array(ls,np.uint16));(sc,M),_,_=S.run(cp,G,np.array(bn,np.uint64),lib,DOC=len(raw))
 hat=F(2)**sc.S
 for z,n in sc.Z.items():hat*=F(z)**(-n)
 e=F((1<<64)-M,1<<64);assert e*hat<=P<=hat/e
 _,n,lex,q=S.unpack(cp);_,n0,l0,q0=S.unpack(initial);assert n==n0
 common=set(lex)&set(l0);old={x:i+1 for i,x in enumerate(l0)};new={x:i+1 for i,x in enumerate(lex)};keys=[b'']+sorted(common);old[b'']=new[b'']=0
 changes=[]
 for a,b in zip([q[0][:,[new[x] for x in keys]],q[1][[new[x] for x in keys]],q[2][[new[x] for x in keys]],q[3]], [q0[0][:,[old[x] for x in keys]],q0[1][[old[x] for x in keys]],q0[2][[old[x] for x in keys]],q0[3]]):
  aa=a.astype(np.int16)-a.min(axis=-1,keepdims=True);bb=b.astype(np.int16)-b.min(axis=-1,keepdims=True);changes.append(int(np.count_nonzero(aa!=bb)))
 print(json.dumps(dict(type="DECODER",raw_prefix_bytes=len(raw),all256_normalized=len(raw),exact_likelihood_in_native_certificate=True,likelihood_numerator_bits=P.numerator.bit_length(),likelihood_denominator_bits=P.denominator.bit_length(),pending_latent_choices=len(d.pending),
 lexemes_born=len(set(lex)-set(l0)),lexemes_removed=len(set(l0)-set(lex)),common_lexemes=len(common),common_gauge_canonical_ticket_changes=changes,
 distinct_reset_rows=len({r.tobytes() for r in q[1]}),distinct_mode_rows=len({r.tobytes() for r in q[2]}),actual_score=sc.bits(),sec=time.perf_counter()-st,sha256=hashlib.sha256(cp).hexdigest())),flush=True)
if __name__=="__main__":check(Path(sys.argv[1]).read_bytes(),Path(sys.argv[2]).read_bytes(),Path(sys.argv[3]).read_bytes()[:2],S.loadlib(sys.argv[4]))
