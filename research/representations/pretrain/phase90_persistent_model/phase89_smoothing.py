from pathlib import Path
from fractions import Fraction
from raw_lexical_odds import put,get
from raw_record_schema import field,readfield
from phase88_frozen_context import read
import json,numpy as np,math,time,hashlib,resource
def cpwire(base,eta):
 eta=Fraction(eta);assert eta>0
 return b'FNG2'+put(eta.numerator)+put(eta.denominator)+field(base)
def cpread(z):
 if z[:4]!=b'FNG2':return Fraction(0),read(z)
 a,p=get(z,4);b,p=get(z,p);base,p=readfield(z,p);assert p==len(z)and cpwire(base,Fraction(a,b))==z
 return Fraction(a,b),read(base)
def lam(t,eta):
 if not eta:return 1
 return max(1,(t*eta.numerator+eta.denominator-1)//eta.denominator)
def exact_score(z,raw):
 eta,rows=cpread(z);D=max(map(len,rows),default=0);tab={c:(dict(r),sum(u for y,u in r),lam(len(r),eta))for c,r in rows.items()};loss=0.
 for i,y in enumerate(raw):
  p=Fraction(1,256)
  for d in range(min(D,i)+1):
   c=raw[i-d:i]if d else b''
   if c in tab:
    r,n,k=tab[c];p=(k*p+r.get(y,0))/(n+k)
  loss+=math.log2(p.denominator)-math.log2(p.numerator)
 return loss
def calibrate():
 t=time.monotonic();base=Path('phase88_frozen_context_selected.bin').read_bytes();rows=read(base);keys=list(rows);R=len(keys);mp={c:i for i,c in enumerate(keys)}
 parent=np.full(R,-1,np.int32)
 for i,c in enumerate(keys):
  for d in range(len(c)-1,-1,-1):
   s=c[-d:]if d else b''
   if s in mp:parent[i]=mp[s];break
  assert parent[i]<i
 levels=[np.array([i for i,c in enumerate(keys)if len(c)==d],np.int32)for d in sorted(set(map(len,keys)))]
 meta=json.load(open('phase89_smoothing_prep.json'));G=len(meta['groups']);A=np.memmap('phase89_all_counts.bin',mode='r',dtype='<u4',shape=(G,R,256));L=np.memmap('phase89_leaf_counts.bin',mode='r',dtype='<u4',shape=(G,R,256));C=A.sum(axis=0);fac=np.array(meta['quantization_factors'],np.uint64)
 # Fixed source-developed structure; count fitting excludes each entire book.
 U=[];T=[];N=[];maxT=1;maxRatio=1.
 for g in range(G):
  u=(C-A[g])//fac[:,None];tt=np.count_nonzero(u,axis=1);nn=u.sum(axis=1)
  U.append(u.astype(np.float64));T.append(tt);N.append(nn.astype(np.float64));maxT=max(maxT,int(tt.max()));good=tt>0
  if good.any():maxRatio=max(maxRatio,float(np.max(nn[good]/tt[good])))
 kmin=-math.ceil(math.log2(maxT));kmax=math.ceil(math.log2(maxRatio))+1
 etas=[Fraction(0)]+[Fraction(2)**k for k in range(kmin,kmax+1)]
 vals=[]
 for eta in etas:
  losses=[]
  for g in range(G):
   u,tt,nn=U[g],T[g],N[g];la=np.ones(R,np.float64)if not eta else np.maximum(1,(tt*eta.numerator+eta.denominator-1)//eta.denominator).astype(np.float64)
   P=np.empty((R,256),np.float64)
   for ids in levels:
    pa=parent[ids];q=np.full((len(ids),256),1/256,np.float64);m=pa>=0
    if m.any():q[m]=P[pa[m]]
    P[ids]=(u[ids]+la[ids,None]*q)/(nn[ids,None]+la[ids,None])
   losses.append(float(np.sum(L[g]*(-np.log2(P)))))
  cost=len(base)if not eta else len(cpwire(base,eta));b=sum(losses);vals.append({'eta':str(eta),'cross_book_NLL':b,'per_book':losses,'code_bytes':cost,'paid_NLL':b+8*cost})
  print(str(eta),b,flush=True)
 best=min(vals,key=lambda x:x['paid_NLL']);e=Fraction(best['eta']);z=base if not e else cpwire(base,e);assert cpread(z)[1]==rows
 Path('phase89_smoothed_selected.bin').write_bytes(z)
 out={'scope':'source-only cross-book calibration, heldout book counts removed but context structure/quantization were learned on full source; not independent validation or global optimum','book_groups':meta['groups'],'source_bytes':meta['bytes'],'selected':best,'candidates':vals,'eta_scale':[kmin,kmax],'seconds':time.monotonic()-t,'rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'sha':hashlib.sha256(z).hexdigest()}
 Path('phase89_smoothing_result.json').write_text(json.dumps(out,indent=2));print('best',best,'seconds',out['seconds'])
if __name__=='__main__':calibrate()
