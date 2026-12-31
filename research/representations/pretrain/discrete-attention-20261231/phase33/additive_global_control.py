"""Stronger all-key global memory control with natural one-byte all-set coding."""
import math,struct,sys,json,time,subprocess
from pathlib import Path
import numpy as np
from bayesian_state_fit import load,counts
from additive_attention_fit import readbay,setwire
def wire(base,e,U,K):
    return b'AQM1'+struct.pack('<H',len(base))+base+struct.pack('<Hh',1,e)+b'\2'+setwire(U,K)
if __name__=='__main__':
 st=time.perf_counter();path,basepath,out=sys.argv[1:4];K,T,x=load(path);base=Path(basepath).read_bytes();q=x['q'].astype(int);y=x['y'].astype(int);P=x['b'].astype(float)/2.**64;E=readbay(base,K);n,c=counts(K,T,x);a=np.exp2(E[q].astype(float));num=a*P+c;den=a+n;N=np.arange(T);C=np.zeros(T,np.int64)
 for v in np.unique(y):
  I=np.flatnonzero(y==v);C[I]=np.arange(len(I))
 l0=np.log2(num)-np.log2(den);h=math.ceil(math.log2(T+1));lo=-(62-max(int(E.max()),h));hi=62-h-max(0,-int(E.min()));best=None
 for e in range(lo,hi+1):
  r=2.**e;z=np.log2(num+r*C)-np.log2(den+r*N)-l0;G=np.bincount(q,weights=z,minlength=K)
  for U in (np.flatnonzero(G>0),np.flatnonzero(G>16),np.arange(K)):
   if not len(U):continue
   w=wire(base,e,U,K);g=float(G[U].sum());val=g-8*(len(w)-len(base))
   if best is None or val>best[0]:best=(val,g,w,e,len(U))
 val,g,w,e,k=best;Path(out+'.bin').write_bytes(w);cert=json.loads(subprocess.check_output(['./additive_attention_cert',path,basepath,out+'.bin']))
 r=dict(priced_proposal=val,raw_gain=g,exponent=e,query_members=k,wire=len(w),cert=cert,wall=time.perf_counter()-st)
 Path(out+'.json').write_text(json.dumps(r,indent=2));print(r)
