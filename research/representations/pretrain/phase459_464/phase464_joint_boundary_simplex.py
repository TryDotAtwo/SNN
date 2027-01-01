"""Complete positive source-witnessed conditional raw boundary mixture.
All directed row contrasts from actual Phase461, misses and neutral
fallback exact. Any unobserved-positive row is pointwise dominated by
neutral (cannot increase actual target). Compare all unary mixtures
and all joint mixtures with same physical code and full shared simplex.
"""
from pathlib import Path
from phase462_joint_boundary_fit import active,wire
from relative_pointer_matrix import Matrix,Solver,NativeGradient,primitive
from relative_pointer_packet import Budget
from recovered_source_base import u
from causal_native_package import blob
from fractions import Fraction as F
import pickle,json,time,sys,resource,numpy as np
def main(sec):
 t=time.monotonic();K,C,P=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes());assert C[0]==(0,0)
 mx=max(abs(v) for _,old,hit in P for box in (old,*hit.values()) for v in box);shift=max(0,(mx+K).bit_length()-62);D=1<<shift;B=Budget(sys.maxsize,int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024//8,1<<20,sec)
 X=Matrix.__new__(Matrix);X.B=B;X.columns=C;X.bits=K.bit_length()-1-shift;X.S=K//D;X.n=len(P);X.k=len(C);X.floors=[];X.valid=True;X.cells=2*X.n*X.k+X.n;B.take(X.cells)
 X.lo=np.zeros((X.n,X.k),dtype='<i8');X.hi=np.zeros_like(X.lo)
 for i,(geom,old,hit) in enumerate(P):
  X.floors.append(max(F(0),1+F(old[0],K)))
  for j,(a,b) in enumerate(C):
   if j==0:continue
   q=hit.get((a,b))
   if q is None:
    if not active(geom,a,b):continue
    q=old
   l,h=q;l=l//D;h=-((-h)//D);assert -(1<<63)<=l<=h<1<<63
   X.lo[i,j]=max(-X.S,l);X.hi[i,j]=h
 print('actual complete matrix',X.n,X.k,16*X.n*X.k,'seconds',time.monotonic()-t,flush=True)
 def price(row):
  active=[(c,w)for c,w in row if c!=(0,0)]
  if not active:return b'',0
  if len(active)==1:
   (a,b),w=active[0];p=wire(a,b,F(w,sum(q for c,q in row)))
  else:p=b'RBC2'+u(len(row))+b''.join(u(a)+u(b)+u(w)for (a,b),w in row)
  return p,8*len(blob(p))
 def floor(c):return min((price(((x,1),))[1]for x in c if x!=(0,0)),default=0)
 old=json.loads(Path('phase462_joint_boundary_fit.json').read_text())['models']
 def initial(k):
  q=old[k];a,b=q['rate'];return primitive(((0,b-a),(C.index(tuple(q['row'])),a)))
 def run(ids,ini,name):
  with Solver(X,NativeGradient('./librelative_pointer_matrix.so'),ids,24,price,floor,floor(tuple(C[k]for k in ids)),owner_certified=True)as s:
   R=s.run(initial=ini);p=R['best'];D=1<<24
   Q=dict(name=name,row=[dict(a=C[k][0],b=C[k][1],ticket=w)for k,w in p.row],raw=[v/D for v in p.raw],paid=[v/D for v in p.paid],fee_bits=p.fee,cp_bytes=len(p.cp),all_rate_raw_upper=None if R['raw_upper'] is None else R['raw_upper']/D,active_paid_upper=None if R['active_paid_upper'] is None else R['active_paid_upper']/D,rounds=R['rounds'],points=R['points'],reason=R['reason'])
   print(json.dumps(Q),flush=True)
   if p.paid[0]>0:Path('phase464_'+name+'.cp.private.bin').write_bytes(p.cp)
   return p,Q
 u0,Ur=run(tuple(k for k,(a,b) in enumerate(C)if not a or not b),initial('unary'),'unary')
 j0,jr=run(tuple(range(X.k)),initial('joint'),'joint')
 O=dict(scope='actual complete positive target-witnessed conditional endpoint mixture, no additional query relation; shared physical simplex, complete active miss, finite paid support proposals and open continuous bounds, no heldout',frames=X.n,columns=X.k,matrix_bits=X.bits,unary=Ur,joint=jr,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,strict_joint_over_all_unary=Ur['active_paid_upper'] is not None and jr['paid'][0]>Ur['active_paid_upper'])
 Path('phase464_joint_boundary_simplex.json').write_text(json.dumps(O,indent=2));print(json.dumps(O));X.close()
if __name__=='__main__':main(float(sys.argv[1]))
