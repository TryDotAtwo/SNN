"""FIT-only fixed-library role and lexical refinement, before any reserve.
Same initial paired modes and equal additional budget, actual code price.
"""
import sys,time,json,hashlib,math
from pathlib import Path
import numpy as np
from multiworld_role_learner import read,Batch,Base,rows,stable,wire,decodep,encodep,exact_metrics
from wtq_grouped_attention import LOG2,fitmix,obj

def log_prior(B,k,F,tied):
 n=B.N if tied else B.W;L=np.full((n,len(k)),-np.inf);x=np.array(k);z=np.full(len(k),-np.inf);np.log(x,out=z,where=x>0);L[:]=z;lex=B.lexg if tied else B.lexw
 for w,j,s in F:
  if w in lex:L[lex[w],j]+=s*LOG2
 return L

def score(L,P):
 x=P-P.max(axis=1,keepdims=True);z=L+x;m=z.max(axis=1);return float(np.sum(m+np.log(np.exp(z-m[:,None]).sum(axis=1))-np.log(np.exp(x).sum(axis=1)),dtype=np.longdouble))
def refine(B,a,seconds):
 t=time.perf_counter();D=t+seconds;tied=a['name']=='tied';theta=np.array(a['theta'],np.int32);noise=a['noise'];P=[decodep(p)for p in a['programs']];k=np.array(a['k'],np.int32);F=[tuple(x)for x in a['features']];A=[B.role(r,theta[r])for r in range(4)];L=rows(B,A,P,noise,tied);Q=log_prior(B,k,F,tied);ll=score(L,Q);trace=[];lex=B.lexg if tied else B.lexw;used={(w,j)for w,j,s in F};R=[(w,I)for w,I in lex.items()if len(I)>8*(len(w.encode())+5)]
 while time.perf_counter()<D:
  progress=False
  # One full role sweep, followed by lexical sweep, no manual choice of role.
  for r in range(4):
   if not any(p[0]!='L' and ((r==p[0]and p[2]!=2)or(r==p[1]and p[2]!=1))for p in P):continue
   for j in range(9):
    if time.perf_counter()>=D:break
    best=(ll,int(theta[r,j]),None,None)
    for v in range(-7,8):
     if v==theta[r,j]or time.perf_counter()>=D:continue
     h=theta[r].copy();h[j]=v;U=B.role(r,h);AA=list(A);AA[r]=U;Z=rows(B,AA,P,noise,tied);q=score(Z,Q)
     if q>best[0]:best=(q,v,U,Z)
    if best[2]is not None:
     ll,v,A[r],L=best;theta[r,j]=v;progress=True;trace.append(('role',r,j,v,ll));print('REFINE',a['name'],trace[-1],flush=True)
  # Refit global noise ticket and global prior if no conditional features.
  for v in range(256):
   if time.perf_counter()>=D:break
   Z=rows(B,A,P,v,tied);q=score(Z,Q)
   if q>ll:noise=v;ll=q;L=Z;progress=True
  if not F and time.perf_counter()<D:
   M,z=stable(L);kk,q=fitmix(M,z,k,D)
   if q>ll:k=kk;Q=log_prior(B,k,F,tied);ll=q;progress=True
  # One best lexical coordinate over all actual word incidences, priced.
  q=Q-Q.max(axis=1,keepdims=True);pi=np.exp(q);pi/=pi.sum(axis=1,keepdims=True);p=L+q;p-=p.max(axis=1,keepdims=True);p=np.exp(p);p/=p.sum(axis=1,keepdims=True);best=None
  for w,I in R:
   if time.perf_counter()>=D:break
   for s in(-1,1):
    v=2.**s-1.;G=(np.log1p(v*p[I])-np.log1p(v*pi[I])).sum(axis=0);cost=8*LOG2*(len(w.encode())+5)
    for j in np.argsort(G)[::-1]:
     g=float(G[j])-cost
     if g<=0:break
     if(w,int(j))not in used and(best is None or g>best[0]):best=(g,w,I,int(j),s)
  if best is not None:
   g,w,I,j,s=best;F.append((w,j,s));used.add((w,j));Q[I,j]+=s*LOG2;ll=score(L,Q);progress=True;trace.append(('lexical',w,j,s,g));print('REFINE',a['name'],trace[-1],flush=True)
  if not progress:break
 # Remove zero native columns and corresponding features; fixed base ticket remains.
 keep=[j for j,v in enumerate(k)if v or j==0];mp={j:i for i,j in enumerate(keep)};P=[P[j-1]for j in keep[1:]];k=k[keep];F=[(w,mp[j],s)for w,j,s in F if j in mp and k[mp[j]]]
 return(theta,noise,P,k,F),trace,time.perf_counter()-t
if __name__=='__main__':
 path,prefix,budget=sys.argv[1],sys.argv[2],float(sys.argv[3]);R=json.loads(Path(prefix+'_freeze.json').read_text());D=read(path);B=Base([(q,'',y,g)for g,q,W in D for _,y in W]);base=Path(prefix+'_base.bin').read_bytes();assert B.wire()==base;A=Batch(D,B);out=[];models=[];t=time.perf_counter()
 for a in R['arms']:
  m,tr,sec=refine(A,a,budget);theta,noise,P,k,F=m;w=wire(theta,k,P,noise,F);name=a['name'];Path(prefix+'_'+name+'_refined.bin').write_bytes(w);b=dict(name=name,theta=theta.tolist(),noise=int(noise),programs=[encodep(p)for p in P],k=k.tolist(),features=F,wire=len(w),sha=hashlib.sha256(w).hexdigest(),trace=tr,seconds=sec);out.append(b);models.append(m);print('REFINED_ARM',name,len(w),sec,flush=True)
 ref=dict(arms=out,source=R['source'],original_freeze_sha=hashlib.sha256(Path(prefix+'_freeze.json').read_bytes()).hexdigest(),additional_budget_each=budget,scope='FIT-only refinement before any reserve, identical mode/library and code ABI');Path(prefix+'_refined_freeze.json').write_text(json.dumps(ref,indent=2));print('BOTH_REFINED_FROZEN',flush=True)
 for a,m in zip(out,models):a['fit_exact']=exact_metrics(A,B,m);print('EXACT',a['name'],a['fit_exact'],flush=True)
 Path(prefix+'_refined_result.json').write_text(json.dumps(dict(freeze=ref,seconds=time.perf_counter()-t),indent=2))
