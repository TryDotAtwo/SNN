"""Scale FIT-only one temporal provider birth over frozen strongest APX."""
import sys,time,struct,json,hashlib,math,subprocess
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from bayesian_state_fit import load,counts
from temporal_window_rank import groups,wc
def parse(b):
 assert b[:4]==b'APX1';J,=struct.unpack_from('<H',b,4);p=6;E=[];k=[]
 for _ in range(J):
   a,g=struct.unpack_from('<hB',b,p);p+=3;z=None
   if g==1:z,=struct.unpack_from('<h',b,p);p+=2
   elif g in (2,3):z,=struct.unpack_from('<I',b,p);p+=4
   w,=struct.unpack_from('<H',b,p);p+=2;E.append((a,g,z));k.append(w)
 assert p==len(b) and sum(k)==256;return E,k
def packet(E,k):
 E=[a for a,w in zip(E,k)if w];k=[int(w)for w in k if w];z=bytearray(b'APX1'+struct.pack('<H',len(E)))
 for (a,g,b),w in zip(E,k):
  z+=struct.pack('<hB',a,g)
  if g==1:z+=struct.pack('<h',b)
  if g in (2,3):z+=struct.pack('<I',b)
  z+=struct.pack('<H',w)
 return bytes(z)
def fit(path,base,out,budget,cap):
 st=time.perf_counter();K,T,x=load(path);q=x['q'].astype(np.int64);y=x['y'].astype(np.int64);B=x['b'].astype(float)/2.**64;n,c=counts(K,T,x);N=np.arange(T);C=np.zeros(T,np.int64)
 for v in np.unique(y):I=np.flatnonzero(y==v);C[I]=np.arange(len(I))
 E,k=parse(Path(base).read_bytes());L=[];alph=[]
 for a,g,b in E:
  if g==2:
   z=json.loads(subprocess.check_output(['./program_mixture_cert',path,'PPMLOG',str(a),str(b*12)]));L.append(np.asarray(z['logs_bits'])*math.log(2));continue
  assert g<2;A=2.**a;num=A*B+c;den=A+n
  if g==1:W=2.**b;num+=W*C;den+=W*N
  else:alph.append(a)
  L.append(np.bincount(q,weights=np.log(num)-np.log(den),minlength=K))
 L0=np.array(L).T;oldwire=Path(base).stat().st_size
 def score(L,k):
  I=np.flatnonzero(k);return float(np.sum(logsumexp(L[:,I]+np.log(np.asarray(k)[I]/256)[None,:],axis=1)))/math.log(2)
 old=score(L0,k);Q=groups(q);Y=groups(q*256+y);best=None;tried=0
 for W in (1<<i for i in range(T.bit_length())if (1<<i)<T):
  if time.perf_counter()-st>=budget:break
  nn=wc(Q,W,T);cc=wc(Y,W,T)
  for a in sorted(set(alph)):
   if time.perf_counter()-st>=budget:break
   A=2.**a;l=np.bincount(q,weights=np.log(A*B+cc)-np.log(A+nn),minlength=K);L=np.column_stack((L0,l));P=E+[(a,3,W)]
   for i,w in enumerate(k):
    def val(t):
     z=k+[0];z[i]-=t;z[-1]+=t;return score(L,z),z
    lo,hi=0,w
    while lo<hi:
     m=(lo+hi)//2
     if val(m+1)[0]>val(m)[0]:lo=m+1
     else:hi=m
    for t in (lo,1,w):
     if not 0<t<=w:continue
     v,z=val(t);b=packet(P,z)
     if len(b)>cap:continue
     raw=v-old;gain=raw-8*(len(b)-oldwire)
     if best is None or gain>best[0]:best=(gain,raw,a,W,z,b);print('BEST',best[:5],'wall',time.perf_counter()-st,flush=True)
   tried+=1
 R=dict(old_bits=-old,old_wire=oldwire,tried=tried,seconds=time.perf_counter()-st,scope='one temporal support birth over exact frozen AEX/PPM prior, all dyadic W and active direct α, log-domain rank, no reserve')
 if best:
  gain,raw,a,W,z,b=best;R.update(proposal_gain=gain,raw_gain=raw,a=a,W=W,tickets=z,wire=len(b))
  if gain>0:
   trial=Path(out+'_trial.bin');trial.write_bytes(b)
   cd='APX1-v1-'+hashlib.sha256(Path(path).read_bytes()).hexdigest();v=json.loads(subprocess.check_output(['./temporal_mixture_cert',path,base,str(trial),cd]));R['cert']=v
   if v['exact_cmp_new_vs_old']>0:Path(out+'.bin').write_bytes(b);R['accepted']=True
 R.setdefault('accepted',False);R['total_seconds']=time.perf_counter()-st;Path(out+'.json').write_text(json.dumps(R,indent=2));print(R)
if __name__=='__main__':fit(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]))
