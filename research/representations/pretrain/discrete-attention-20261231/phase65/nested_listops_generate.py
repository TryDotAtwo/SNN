"""Independently generated ListOps-style task, evaluator/data adapter ONLY.
Published mathematical distribution adapted from Google LRA Apache2
generator (lra_benchmarks/data/listops.py blob bfcc53d7b545c79ac1e6866d1206e5187ea0c2b8).
The learner must not import this file or use the anonymous map."""
from pathlib import Path
import random,hashlib,json,sys
from math import floor
TASK='astra-independent-nested-raw-listops-20261231-v1'
def rng(domain):
 return random.Random(int.from_bytes(hashlib.sha256((TASK+'/'+domain).encode()).digest(),'big'))
def tokens():
 names=[b'@a',b'@b',b'@c',b'@d'];r=rng('opaque-operator-map');r.shuffle(names);return names
def reducer(k,V):
 if k==0:return min(V)
 if k==1:return max(V)
 if k==2:
  x=sorted(V);n=len(x);return x[n//2]if n%2 else (x[n//2-1]+x[n//2])//2
 return sum(V)%10
def tree(r,depth=1,force=False):
 if depth>=10 or(not force and r.random()>1/4):
  x=r.randrange(10);return str(x).encode(),x,1,depth
 k=r.randrange(4);a=r.randint(2,10);V=[tree(r,depth+1)for _ in range(a)];s=b'('+tokens()[k]+b' '+b' '.join(x[0]for x in V)+b')'
 return s,reducer(k,[x[1]for x in V]),2+sum(x[2]for x in V),max(x[3]for x in V)
def main(mode,out,cap,train_hashes=None):
 assert mode in ('fit','test','stress');r=rng(mode);seen=set();U=bytearray();H=[];n=0;attempts=0;depth={};length={}
 if train_hashes:
  seen=set(json.load(open(train_hashes)))
 while True:
  if mode=='test'and n>=1000:break
  x,y,k,d=tree(r,1,True);attempts+=1
  if mode=='stress'and not 500<k<2000:continue
  h=hashlib.sha256(x).hexdigest()
  if h in seen:continue
  z=x+b'='+str(y).encode()+b'\n'
  if mode!='test'and len(U)+len(z)>int(cap):break
  U+=z;H.append(h);seen.add(h);n+=1;depth[d]=depth.get(d,0)+1;length[k]=length.get(k,0)+1
 Path(out+'.raw').write_bytes(U);Path(out+'_expression_hashes.json').write_text(json.dumps(H))
 M=dict(scope='independent generated mathematical data; no official benchmark score and no side labels to learner',mode=mode,records=n,raw_bytes=len(U),raw_sha=hashlib.sha256(U).hexdigest(),attempts=attempts,max_depth=10,max_arity=10,branch_probability='1/4',depth_counts=depth,length_min=min(length)if length else None,length_max=max(length)if length else None,primary_operator_root=True,official_source_blob='bfcc53d7b545c79ac1e6866d1206e5187ea0c2b8',seed_domain=mode)
 Path(out+'_meta.json').write_text(json.dumps(M,indent=2));print(M)
if __name__=='__main__':main(*sys.argv[1:])
