"""Type-run factorization retaining exact within-type raw transition structure."""
import math,gzip,json,time,hashlib
import numpy as np
from lexical_types import counts,f,BOS,EOS
from native_em import load_docs,split,nested
from gsm_raw_arithmetic import uv
def stats(T,P):
 K=len(P);D=np.zeros((K,K),np.int64);to=np.zeros((258,K),np.int64);fr=np.zeros((K,258),np.int64)
 for i,p in enumerate(P):to[:,i]=T[:,p].sum(1);fr[i,:]=T[p,:].sum(0)
 for i,p in enumerate(P):D[i]=to[p,:].sum(0)
 np.fill_diagonal(D,0)
 ex=T.sum(1).copy();en=T.sum(0).copy();inside=0.
 for i,p in enumerate(P):
  ex[p]-=to[p,i];en[p]-=fr[i,p];inside+=f(T[np.ix_(p,p)]).sum()
 return D,to,fr,ex,en,inside
def ll(T,P,S):
 D,to,fr,ex,en,inside=S
 return float(inside+f(ex).sum()-f(T.sum(1)).sum()+f(D).sum()-f(D.sum(1)).sum()+f(en).sum()-f(D.sum(0)).sum())
def pairs(T,P,S):
 D,to,fr,ex,en,inside=S;K=len(P)-2;F=f(D);o=D.sum(1);v=D.sum(0)
 out=np.full((K,K),-np.inf)
 for i in range(K-1):
  J=np.arange(i+1,K);rr=f(D[i]+D[J])-F[i]-F[J];cc=f(D[:,i,None]+D[:,J])-F[:,i,None]-F[:,J]
  d=rr.sum(1)-rr[:,i]-rr[np.arange(len(J)),J]+cc.sum(0)-cc[i,:]-cc[J,np.arange(len(J))]
  d-=F[i,J]+F[J,i]
  cross=D[i,J]+D[J,i]
  d-=f(o[i]+o[J]-cross)-f(o[i])-f(o[J])
  d-=f(v[i]+v[J]-cross)-f(v[i])-f(v[J])
  p=P[i]
  for k,j in enumerate(J):
   q=P[j];new=f(T[np.ix_(p,q)]).sum()+f(T[np.ix_(q,p)]).sum()
   new+=f(ex[p]-to[p,j]).sum()-f(ex[p]).sum()+f(ex[q]-to[q,i]).sum()-f(ex[q]).sum()
   new+=f(en[p]-fr[j,p]).sum()-f(en[p]).sum()+f(en[q]-fr[i,q]).sum()-f(en[q]).sum()
   out[i,j]=d[k]+new
 i,j=np.unravel_index(np.argmax(out),out.shape);return int(i),int(j),float(out[i,j])
def proper(T,P,S):
 D,to,fr,ex,en,inside=S;row=T.sum(1);N=0.;K=len(P)-2
 # Internal raw transitions and exit Bernoulli combined categorical.
 for i,p in enumerate(P):
  if i==len(P)-1:continue # EOS never emits
  # BOS has no allowed within-type emission, only exit
  m=0 if i==len(P)-2 else len(p)
  N+=float(np.sum(row[p]*np.log(row[p]+(m+1)*.5))-np.sum(ex[p]*np.log(ex[p]+.5)))
  if m:
   x=T[np.ix_(p,p)];N-=float(np.sum(x*np.log(x+.5)))
 # External type transitions: same type and BOS target impossible; EOS available.
 for i in range(len(P)-1):
  a=D[i];m=K+1-(i<K)
  N+=float(a.sum()*math.log(a.sum()+m*.5)-np.sum(a*np.log(a+.5)))
 # entry symbol conditioned on destination type (EOS singleton, BOS unused).
 for i,p in enumerate(P):
  x=en[p];N+=float(x.sum()*math.log(x.sum()+len(p)*.5)-np.sum(x*np.log(x+.5)))
 return N
def code(T,P,S):
 D,to,fr,ex,en,inside=S;w=bytearray(b'CRG1'+uv(len(P)-2));lab=np.zeros(258,np.int64)
 for i,p in enumerate(P):lab[p]=i
 w+=b''.join(uv(int(i)) for i in lab[:256])
 # All sufficient statistics encoded; root boundaries implicit.
 I=[]
 for i,p in enumerate(P):
  if i>=len(P)-2:continue
  for x in p:
   for y in p:
    if T[x,y]:I.append((x,y,int(T[x,y])))
 w+=uv(len(I))
 for x,y,c in I:w+=bytes([x,y])+uv(c)
 w+=b''.join(uv(int(x)) for x in ex)
 w+=b''.join(uv(int(x)) for x in en)
 nz=np.argwhere(D);w+=uv(len(nz))
 for i,j in nz:w+=uv(int(i))+uv(int(j))+uv(int(D[i,j]))
 return gzip.compress(w,mtime=0)
def fit(D):
 T,C=counts(D)
 # observed byte singleton; all empirically unseen bytes form one escape class.
 used=[(i,) for i in range(256) if C[i]>0];unseen=tuple(i for i in range(256) if C[i]==0)
 P=[list(p) for p in used+([unseen] if unseen else [])]+[[BOS],[EOS]]
 hist=[];tree=[];best=None;t=time.perf_counter();S=stats(T,P);old=ll(T,P,S)
 while True:
  w=code(T,P,S);n=proper(T,P,S);p=n+len(w)*8*math.log(2)
  z=dict(classes=len(P)-2,nll=n,wire=len(w),priced=p,sha=hashlib.sha256(w).hexdigest());hist.append(z)
  if best is None or p<best['priced']:best={**z,'partition':P.copy()};open('lexical_run_best.bin','wb').write(w)
  if len(P)==3:break
  i,j,d=pairs(T,P,S);a,b=P[i],P[j];P=P.copy();P[i]=sorted(a+b);P.pop(j);S=stats(T,P);now=ll(T,P,S)
  assert abs(now-old-d)<1e-5*max(1,abs(d)),(i,j,now-old,d)
  tree.append(dict(left=a,right=b,merged=P[i],delta=d));old=now
  if len(P)%16==0:print('K',len(P)-2,'best',best['classes'],'time',time.perf_counter()-t,flush=True)
 out=dict(best=best,history=hist,tree=tree,bytes=sum(map(len,D)),docs=len(D),seconds=time.perf_counter()-t)
 open('lexical_run_result.json','w').write(json.dumps(out,indent=2));print('RESULT',best,flush=True)
if __name__=='__main__':fit([d for s,d in load_docs() if split(d)!=0 and nested(d)!=0])
