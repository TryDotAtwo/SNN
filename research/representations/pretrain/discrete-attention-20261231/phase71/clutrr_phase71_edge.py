"""Shared raw lexical edge law + discrete probabilistic relation composition.
Source-only weak supervision. All-use exact row changes; no relation names.
"""
from pathlib import Path
from collections import Counter,defaultdict
from fractions import Fraction as F
from time import perf_counter
from math import log2
from dataclasses import dataclass
import json
from clutrr_phase68_schema import Schema,records
from clutrr_phase68_heads import treewire,treeread,leafwire,counts,loss,law,replace,predict,contexts
from clutrr_phase68_compact import bankwire,bankread
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from raw_semantic_launch_world import wire as ns_wire

def ef(e):
 d,Z=e;S={b'D'+bytes([d])}
 for h,V in enumerate(Z):
  for x in V:S.update((b'W'+x,b'Z'+bytes([h])+x,b'P'+bytes([d,h])+x))
  for x,y in zip(V,V[1:]):S.add(b'B'+bytes([d,h])+field(x)+field(y))
 return frozenset(S)
def treelaw(T,e):return predict(T,ef(e))
def leaf(T,e):
 f=ef(e)
 while T[0]:T=T[3] if T[1]in f else T[2]
 return T[1]
def ratio(old,new,n):
 q=F(1)
 for a,b,k in zip(old,new,n):
  if k:q*=(b/a)**k
 return q

def treefit(D,C,end):
 E=[ef(e)for e,y in D];Y=[y for e,y in D];I=tuple(range(len(Y)));T=(0,counts(Y,I,C));L={():I};events=[];proposals=0
 while perf_counter()<end:
  opts=[]
  for path,J in sorted(L.items()):
   if perf_counter()>=end:break
   old=counts(Y,J,C);B=defaultdict(lambda:[0]*C)
   for i in J:
    for f in E[i]:B[f][Y[i]]+=1
   for f,b in B.items():
    a=tuple(x-y for x,y in zip(old,b));b=tuple(b)
    if not sum(a)or not sum(b):continue
    node=(1,f,(0,a),(0,b));fee=len(field(treewire(replace(T,path,node))))-len(field(treewire(T)));g=loss(old)-loss(a)-loss(b)-8*fee;proposals+=1
    if g>0:opts.append((g,-fee,f,path,node,old,a,b))
  if not opts:break
  opts.sort(key=lambda x:x[:4],reverse=True);best=None
  for g,fee0,f,path,node,old,a,b in opts:
   q=ratio(law(old),law(a),a)*ratio(law(old),law(b),b)*F(2)**(8*fee0)
   if q>1:best=(g,f,path,node);break
  if best is None:break
  g,f,path,node=best;J=L.pop(path);L[path+(0,)]=tuple(i for i in J if f not in E[i]);L[path+(1,)]=tuple(i for i in J if f in E[i]);T=replace(T,path,node);events.append(dict(paid_log2_proposal=g,bytes=len(treewire(T)),leaves=len(L)))
 return T,dict(proposals=proposals,events=events,leaves=len(L),bytes=len(treewire(T)),scope='positive physical code exact ratio verified; rank float proposal only, not global optimizer')
def rowkey(i,j,C):return i*C+j
def rowread(z,p,C):a,k=treeread(z,p,C);assert a[0]==0;return a[1],k
@dataclass
class EdgeHead:
 base:bytes
 schema:Schema
 A:tuple
 T:tuple
 prior:tuple
 K:dict
 gate:tuple
 def wire(self):
  C=len(self.A);z=bytearray(b'CLR2'+field(self.base)+field(self.schema.wire())+field(bankwire(self.A))+field(treewire(self.T))+field(leafwire(self.prior))+put(len(self.K)))
  for k,v in sorted(self.K.items()):assert 0<=k<C*C and v!=self.prior;z+=put(k)+leafwire(v)
  return bytes(z)+put(self.gate[0])+put(self.gate[1])
 @classmethod
 def read(cls,z):
  assert z[:4]==b'CLR2';B,p=readfield(z,4);w,p=readfield(z,p);S=Schema.read(w);w,p=readfield(z,p);A=bankread(w);w,p=readfield(z,p);T,k=treeread(w,0,len(A));assert k==len(w);w,p=readfield(z,p);P,k=rowread(w,0,len(A));assert k==len(w);n,p=get(z,p);K={}
  for _ in range(n):k,p=get(z,p);v,p=rowread(z,p,len(A));assert k not in K;K[k]=v
  a,p=get(z,p);b,p=get(z,p);M=cls(B,S,A,T,P,K,(a,b));assert p==len(z)and M.wire()==z;return M
 def output(self,paths):
  C=len(self.A);prior=law(self.prior);rows={k:law(v)for k,v in self.K.items()}
  if not paths:return prior
  out=[F(0)]*C
  for p in paths:
   if not p:d=prior
   else:
    d=treelaw(self.T,p[0])
    for q in p[1:]:
     e=treelaw(self.T,q);u=list(prior)
     # Default law total mass one, sparse exact deviations; shared rows.
     for k,r in rows.items():
      i,j=divmod(k,C);a=d[i]*e[j]
      for y in range(C):u[y]+=a*(r[y]-prior[y])
     d=tuple(u)
   for i,v in enumerate(d):out[i]+=v/len(paths)
  assert sum(out)==1 and all(v>0 for v in out);return tuple(out)
 def laws(self,rawctx):return [self.output(self.schema.parse(w,q)[0])for w,q in rawctx]

def source_groups(T,V,C):
 # exact equal lexical leaf-path observations share computation, not labels.
 G=defaultdict(Counter)
 for paths,y in V:
  g=tuple(sorted(tuple(leaf(T,e)for e in p)for p in paths));G[g][y]+=1
 W=[];Y=[];N=[]
 for g,H in G.items():
  u=[F(0)]*(C*C)
  for a,b in g:
   x=law(a);z=law(b)
   for i in range(C):
    for j in range(C):u[rowkey(i,j,C)]+=x[i]*z[j]/len(g)
  for y,n in H.items():W.append(tuple(u));Y.append(y);N.append(n)
 return W,Y,N,len(G)
def round_nonnegative(x):return int(x+F(1,2))
def composefit(M,V,end):
 C=len(M.A);W,Y,N,ngroups=source_groups(M.T,V,C);pr=law(M.prior);P=[pr[y]for y in Y];events=[];offers=0;groups=len(W);T0=perf_counter()
 while perf_counter()<end:
  best=None;oldwire=len(M.wire());P0=list(P);opts=[]
  for k in range(C*C):
   if perf_counter()>=end:break
   r=law(M.K.get(k,M.prior));post=[F(0)]*C
   for w,y,n,p in zip(W,Y,N,P):post[y]+=n*w[k]*r[y]/p
   cand=tuple(round_nonnegative(x)for x in post)
   # EM rounded-count birth proposal plus exact deletion; code fees decisive.
   for v in sorted({cand,M.prior}):
    if v==M.K.get(k,M.prior):continue
    R=law(v);K=dict(M.K)
    if v==M.prior:K.pop(k,None)
    else:K[k]=v
    m=EdgeHead(M.base,M.schema,M.A,M.T,M.prior,K,M.gate);fee=len(m.wire())-oldwire
    p=[a+w[k]*(R[y]-r[y])for a,w,y in zip(P,W,Y)];assert all(x>0 for x in p);g=sum(n*log2(float(b/a))for a,b,n in zip(P,p,N))-8*fee;offers+=1
    if g>0:opts.append((g,-fee,k,v,m,p))
  if not opts:break
  opts.sort(key=lambda z:z[:4],reverse=True)
  for g,fee0,k,v,m,p in opts:
   if perf_counter()>=end:break
   q=F(2)**(8*fee0)
   for a,b,n in zip(P,p,N):q*=(b/a)**n
   if q>1:best=(g,m,p);break
  if best is None:break
  g,M,P=best;events.append(dict(paid_log2_proposal=g,active_rows=len(M.K),bytes=len(M.wire()),elapsed=perf_counter()-T0));print('composition',events[-1],flush=True)
 return M,dict(groups=ngroups,group_labels=groups,offers=offers,updates=events,seconds=perf_counter()-T0,scope='exact all-use accepted row replacement; budget-limited proposal menu')
def rawtable(raw,M):
 R=[];known=0;Z=list(contexts(raw));D=M.laws([(w,q)for i,w,q in Z]);
 for (i,w,q),v in zip(Z,D):
  T=Counter()
  for a,p in zip(M.A,v):
   k=min(len(a),len(raw)-i)
   if k and p and raw[i:i+k]==a[:k]:T[k,int(k<len(a))]+=p
  if i<len(raw):R.append((i,T));known+=bool(T)
 return ns_wire(R),known
if __name__=='__main__':
 t=perf_counter();R=list(records(Path('clutrr_phase68_fit.raw').read_bytes()));S=Schema.read(Path('clutrr_phase68_schema.bin').read_bytes());A=tuple(sorted({a+b'\n\n'for i,w,q,a in R}));I={a:i for i,a in enumerate(A)};D=[];V=[];P=[0]*len(A);length=Counter()
 for i,w,q,y in R:
  y=I[y+b'\n\n'];P[y]+=1;paths,k=S.parse(w,q);length[k if paths else 0]+=1
  if paths and k==1 and len(paths)==1:D.append((paths[0][0],y))
  if paths and k==2:V.append((paths,y))
 end=t+83.846;T,j=treefit(D,len(A),end);print('edge tree',j,'direct',len(D),flush=True);B=Path('clutrr_phase68_raw_ppm_copy.bin').read_bytes();M=EdgeHead(B,S,A,T,tuple(P),{},(1,1));Path('clutrr_phase71_edge_uncomposed.bin').write_bytes(M.wire());M,k=composefit(M,V,end);z=M.wire();assert EdgeHead.read(z).wire()==z;Path('clutrr_phase71_edge_composed.bin').write_bytes(z);ns,n=rawtable(Path('clutrr_phase68_fit.raw').read_bytes(),M);Path('clutrr_phase71_edge_composed.nsl').write_bytes(ns);J=dict(scope='source-only shared lexical edge categorical composition, no test',length=dict(length),direct_single=len(D),multi=len(V),labels=len(A),tree=j,composition=k,code_bytes=len(z),matched=n,seconds=perf_counter()-t);Path('clutrr_phase71_edge_result.json').write_text(json.dumps(J,indent=2));print('complete',J['code_bytes'],J['seconds'],flush=True)
