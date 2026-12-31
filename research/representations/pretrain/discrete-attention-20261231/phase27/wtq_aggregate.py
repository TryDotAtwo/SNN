"""Learn conditional selection of observable partition aggregate emissions.
Cardinality is a supplied generic reduction; raw language chooses native programs.
"""
import math,time,json,hashlib,struct
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
from wtq_grouped_attention import Data,Base,Table,Programs,FEATURES,LOCAL,REL,LOG2,learn_head,matrix,fitmix,trans,obj,lexical,prior,pw
from wtq_aggregate_preflight import split,emission
ROOT=Path('wikitablequestions_v102_train')
def emit_vectors(T):
 N=len(T.val);groups=[np.zeros(N,np.int32),np.repeat(np.arange(T.R),T.C),np.tile(np.arange(T.C),T.R),np.array(T.eq)];_,S=emission(T);A=[T.val]
 for r,f,k,v in S:A.append([v[i]for i in groups[r]])
 return A
class AData(Data):
 def __init__(self,D,B,keep=False):
  super().__init__(D,B,keep=keep);N=len(self.Y);self.EM=np.empty((33,N),bool);self.EM[0]=self.Y;self.emit={}
  for i,(q,p,y,g)in enumerate(D):
   if p not in self.emit:self.emit[p]=emit_vectors(Table((ROOT/p).read_bytes()))
   V=self.emit[p];l,r=self.offset[i:i+2]
   for j in range(1,len(V)):self.EM[j,l:r]=np.fromiter((x==y for x in V[j]),bool,count=r-l)
  self.rawsupport=np.add.reduceat(np.any(self.EM,axis=0).astype(np.int32),self.idx)>0
class AProg:
 def __init__(self,A,heads):self.A=A;self.P=Programs(A,heads);self.last=None;self.M=None;self.probs={}
 def mass(self,p):return self.P.mass(p[0])
 def prob(self,p):
  if p not in self.probs:
   u,e=p
   if u!=self.last:self.M=self.P.mass(u);self.last=u
   self.probs[p]=self.A.doclogsum(np.where(self.A.EM[e],self.M,-np.inf))
  return self.probs[p]
def wire(heads,programs,k,F):
 b=bytearray(b'WGA2');b+=bytes([len(heads),len(FEATURES)]);x=[int(v)+7 for h in heads for v in h];x+=([0]if len(x)%2 else []);b+=bytes(x[i]|(x[i+1]<<4)for i in range(0,len(x),2));b+=bytes([len(programs)])+struct.pack('<H',int(k[0]));
 for (u,e),v in zip(programs,k[1:]):b+=pw(u)+bytes([e])+struct.pack('<H',int(v))
 b+=struct.pack('<I',len(F))
 for w,j,s in F:
  z=w.encode();b+=struct.pack('<H',len(z))+z+bytes([j,1 if s>0 else 0])
 return bytes(b)
def native_search(A,P,heads,programs,k,relation,deadline):
 programs=list(programs);M,z=matrix(A,P,programs);k,ll=fitmix(M,z,k,deadline);trace=[]
 while time.perf_counter()<deadline and len(programs)<255:
  C=set();W=len(wire(heads,programs,k,[]));paths={u for u,e in programs}
  for u in paths:
   for e in range(33):C.add((u,e))
   if relation:
    for r in range(3):
     for h in range(2):
      # Safe projection identity: start h stationary, consecutive same group
      # overwrites former conditional independent of its head.
      if len(u)==1 and h==u[0]:continue
      if len(u)>1 and u[-1][0]==r:continue
      v=u+((r,h),)
      for e in {x for a,x in programs if a==u}:C.add((v,e))
  C.difference_update(programs);best=None
  for c in sorted(C):
   if time.perf_counter()>=deadline:break
   u=programs+[c];MM,zz=matrix(A,P,u);w=np.r_[k,0];d=len(wire(heads,u,w,[]))-W
   for i,x in enumerate(k):
    if not x:continue
    a,l=trans(MM,zz,w,i,len(w)-1);g=l-ll-d*8*LOG2
    if a and g>0 and (best is None or g>best[0]):best=(g,c,i,a)
  if best is None:break
  g,c,i,a=best;programs.append(c);k=np.r_[k,a];k[i]-=a;M,z=matrix(A,P,programs);k,ll=fitmix(M,z,k,deadline);trace.append(dict(program=c,prior=k.tolist(),ll=ll,net_birth=g));print('NATIVE',relation,trace[-1],flush=True)
 return programs,k,trace

def metrics(A,B,P,progs,k,F,modal=False):
 a=prior(A,k,F);M,z=matrix(A,P,progs);ll=float(np.sum(np.log((a*M).sum(axis=1))+z,dtype=np.longdouble));out=dict(nll=-ll,mean_bits=-ll/len(A.D)/LOG2,copy_support=int(A.cover.sum()),aggregate_union_support=int(A.rawsupport.sum()))
 if modal:
  M=[np.exp(P.mass(p)) for p in progs];c=Counter();mode=B.mode()
  for i,(q,p,y,g)in enumerate(A.D):
   s=defaultdict(float);l,r=A.offset[i:i+2];V=A.emit[p]
   for j,(_,e)in enumerate(progs):
    pj=M[j][l:r]*a[i,j+1]
    for x,w in zip(V[e],pj):s[x]+=w
   pred=max(s,key=s.get);c['native_modal_exact']+=pred==y;s.setdefault(mode,0.);pb=a[i,0];pred=max(s,key=lambda x:s[x]+pb*math.exp(B.log(x)));c['full_modal_exact']+=pred==y;c['all']+=1;c['new_noncopy_exact']+=pred==y and not A.cover[i] and A.rawsupport[i];c['modal_base']+=pred==mode
  out['counts']=dict(c)
 return out

def go():
 t=time.perf_counter();D,V=split();B=Base(D);A=AData(D,B);Path('wtq_aggregate_base.bin').write_bytes(B.wire());meta=dict(fit=A.meta,union_support=int(A.rawsupport.sum()),conditional_docs=len(V),fit_groups_sha=hashlib.sha256(''.join(sorted(set(x[3]for x in D))).encode()).hexdigest(),conditional_groups_sha=hashlib.sha256(''.join(sorted(set(x[3]for x in V))).encode()).hexdigest(),seconds=time.perf_counter()-t);Path('wtq_aggregate_split.json').write_text(json.dumps(meta,indent=2));print('SPLIT',meta,flush=True)
 h0,T0=learn_head(A,LOCAL,time.perf_counter()+90);h1,T1=learn_head(A,range(len(FEATURES)),time.perf_counter()+90);heads=[h0,h1];P=AProg(A,heads);p0=[((0,),0),((1,),0)];M,z=matrix(A,P,p0);k0,ll=fitmix(M,z,[256,0,0],time.perf_counter()+30);print('COPY',k0,ll,flush=True);p1,k1,T=native_search(A,P,heads,p0,k0,False,time.perf_counter()+120);p2,k2,T2=native_search(A,P,heads,p1,k1,True,time.perf_counter()+120)
 arms=[];L=[];models=[]
 for name,ps,ks in [('copy',p0,k0),('aggregate',p1,k1),('relation',p2,k2)]:
  pp,kk,F,Z=lexical(A,P,heads,ps,ks,time.perf_counter()+90);w=wire(heads,pp,kk,F);Path('wtq_aggregate_'+name+'.bin').write_bytes(w);f=metrics(A,B,P,pp,kk,F);a=dict(name=name,programs=pp,k=kk.tolist(),features=F,wire=len(w),fit=f,priced=f['nll']+len(w)*8*LOG2,sha=hashlib.sha256(w).hexdigest());arms.append(a);L.append(Z);models.append((pp,kk,F));print('FIT',name,a,flush=True)
 freeze=dict(arms=arms,heads=[x.tolist()for x in heads],head_traces=[T0,T1],direct_aggregate_trace=T,relation_trace=T2,lexical_traces=L,split=meta,fit_seconds=time.perf_counter()-t);Path('wtq_aggregate_freeze.json').write_text(json.dumps(freeze,indent=2));print('FROZEN',[(x['name'],x['wire'],x['fit'])for x in arms],flush=True)
 C=AData(V,B,True);Q=AProg(C,heads)
 for a,(p,k,F)in zip(arms,models):a['conditional']=metrics(C,B,Q,p,k,F,True)
 out=dict(freeze=freeze,conditional=C.meta,conditional_union=int(C.rawsupport.sum()),seconds=time.perf_counter()-t,scope='new exact-content disjoint nested official TRAIN only; known generic cardinality basis, learned selection, raw answer exact')
 Path('wtq_aggregate_result.json').write_text(json.dumps(out,indent=2));print('RESULT',[(a['name'],a['conditional'])for a in arms],flush=True)
if __name__=='__main__':go()
