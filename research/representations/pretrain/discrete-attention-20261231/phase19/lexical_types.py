"""Learn a complete byte-class hierarchy from raw documents, no lexer/labels.
Brown-style exact empirical class-bigram objective, finite physical wire.
"""
import math,gzip,json,time,hashlib
import numpy as np
from native_em import load_docs,split,nested
from gsm_raw_arithmetic import uv
BOS=256;EOS=257
def f(n):
 n=np.asarray(n,dtype=np.float64);return np.where(n>0,n*np.log(np.maximum(n,1)),0.)
def counts(D):
 T=np.zeros((258,258),dtype=np.int64);C=np.zeros(256,dtype=np.int64)
 for d in D:
  x=np.frombuffer(d,dtype=np.uint8).astype(np.int32);C+=np.bincount(x,minlength=256)
  a=np.r_[BOS,x];b=np.r_[x,EOS];T+=np.bincount(a*258+b,minlength=258*258).reshape(258,258)
 return T,C
def code(T,C,parts):
 # Mapping and sufficient counts sufficient to decode exactly smoothed law.
 w=bytearray(b'CBG1'+uv(len(parts)-2));labels=[0]*256
 for i,P in enumerate(parts[:-2]):
  for y in P:labels[y]=i
 w+=b''.join(uv(i) for i in labels)
 w+=b''.join(uv(int(i)) for i in C)
 inds=np.argwhere(T)
 w+=uv(len(inds))
 for i,j in inds:w+=uv(int(i))+uv(int(j))+uv(int(T[i,j]))
 return gzip.compress(w,mtime=0)
def smoothed(T,C,parts):
 K=len(parts)-2
 # BOS and byte classes may emit; EOS never emits, BOS never a target.
 row=T.sum(1);z=-(T*np.log(T+.5)).sum()+np.sum(row*np.log(row+(K+1)*.5))
 z-=np.sum(C*np.log(C+.5))
 z+=sum(sum(int(C[y]) for y in P)*math.log(sum(int(C[y]) for y in P)+len(P)*.5) for P in parts[:-2])
 return float(z)
def delta_pairs(T,parts,C):
 # All pairs scored with vectorized exact empirical sufficient-statistic delta (numeric logs).
 K=len(parts)-2;M=T.shape[0];F=f(T);r=T.sum(1);v=np.array([sum(int(C[y]) for y in P) for P in parts[:-2]])
 R=np.full((K,K),-np.inf)
 for i in range(K-1):
  J=np.arange(i+1,K);a=T[i];b=T[J]
  rr=f(a+b)-F[i]-F[J]
  cc=f(T[:,i,None]+T[:,J])-F[:,i,None]-F[:,J]
  # rows and columns outside merged pair; 2x2 block replaced jointly
  q=rr.sum(1)-rr[:,i]-rr[np.arange(len(J)),J]+cc.sum(0)-cc[i,:]-cc[J,np.arange(len(J))]
  block=T[i,i]+T[i,J]+T[J,i]+T[J,J]
  q+=f(block)-F[i,i]-F[i,J]-F[J,i]-F[J,J]
  q-=f(r[i]+r[J])-f(r[i])-f(r[J])
  q-=f(v[i]+v[J])-f(v[i])-f(v[J])
  R[i,J]=q
 i,j=np.unravel_index(np.argmax(R),R.shape);return int(i),int(j),float(R[i,j])
def merge(T,P,i,j):
 Q=[p for k,p in enumerate(P) if k!=j];Q[i]=tuple(sorted(P[i]+P[j]))
 U=T.copy();U[i,:]+=U[j,:];U[:,i]+=U[:,j];U=np.delete(np.delete(U,j,0),j,1)
 return U,Q
def empirical(T,C,P):
 row=T.sum(1);v=[sum(int(C[y]) for y in p) for p in P[:-2]]
 return float(f(T).sum()-f(row).sum()+f(C).sum()-f(v).sum())
def fit(D):
 T,C=counts(D);P=[(i,) for i in range(256)]+[(BOS,),(EOS,)];history=[];tree=[];best=None;t=time.perf_counter();old=empirical(T,C,P)
 while True:
  w=code(T,C,P);nll=smoothed(T,C,P);price=nll+len(w)*8*math.log(2)
  row=dict(classes=len(P)-2,proper_nll=nll,wire=len(w),priced=price,sha=hashlib.sha256(w).hexdigest())
  history.append(row)
  if best is None or price<best['priced']:
   best={**row,'partition':[list(p) for p in P[:-2]]};open('lexical_best.bin','wb').write(w)
  if len(P)==3:break
  i,j,d=delta_pairs(T,P,C)
  a,b=P[i],P[j];T,P=merge(T,P,i,j);now=empirical(T,C,P)
  assert abs((now-old)-d)<1e-6*max(1,abs(d)),(d,now-old)
  tree.append(dict(left=list(a),right=list(b),merged=list(P[i]),empirical_ll_delta=d));old=now
  if len(P)%32==0:print('classes',len(P)-2,'best',best['classes'],time.perf_counter()-t,flush=True)
 R=dict(best=best,history=history,tree=tree,bytes=sum(map(len,D)),docs=len(D),seconds=time.perf_counter()-t,scope='nested former FIT raw all bytes; no external or earlier conditional DEV, no target class labels')
 open('lexical_types_result.json','w').write(json.dumps(R,indent=2));print('RESULT',best,flush=True)
if __name__=='__main__':
 D=[d for s,d in load_docs() if split(d)!=0 and nested(d)!=0];fit(D)
