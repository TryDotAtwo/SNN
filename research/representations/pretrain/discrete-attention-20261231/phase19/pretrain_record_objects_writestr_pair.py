"""Price every binary decoder mask coordinate (including unchanged), simultaneously with
every arbitrary raw-byte substring-triggered writer change, at fixed COMMON read tickets and addresses.
True scalar full-raw objective in real arithmetic; implementation FP64, no certified close comparisons.
"""
import numpy as np,math
from pretrain_record_objects_onebit import wire
from pretrain_record_objects_writestr_fit import gains,pack
def paired(S,P,x,y,f,A,legal):
 I=S.I;ix=S.ix;a=I.legal;coef=S.l2;best=None;plain=None;edge=None;N=len(I.words);cur=P[:,A].sum(axis=1)
 # Zero source release price is equivalent to guard absent. Adding one costs PW1/count plus length+body.
 gc=(4+S.cost[a])*coef;mask0=np.zeros(len(x),dtype=bool)
 for k in [None]+[j for j in legal if j!=256]:
  C=A.copy();z=cur
  if k is not None:z=cur+(-1 if A[k] else 1)*P[:,k];C[k]=not A[k]
  if not C.any():continue
  den=np.where(C[y],z,1.-z);eq=C[x]==C[y]
  if np.min(den)<=0:raise ArithmeticError('underflow')
  g0=np.log1p(f*(eq/den-1.));g1=np.log1p(f*((~eq)/den-1.));w0=wire(C,legal);base=math.fsum(g0)-len(w0)*coef
  W=np.bincount(ix,weights=g1-g0,minlength=N);G=I.all(W);scores=G[a]-gc
  j=int(np.argmax(scores));z0=(base,len(w0),int(k) if k is not None else -1)
  if plain is None or base>plain[0]:plain=z0
  ix0=int(a[j]);s=I.string(ix0);direct=math.fsum(W[S.mask(s)]);head=pack({s});dnet=direct-len(head)*coef
  row=dict(net=base+max(0.,dnet),prior_wire=w0.hex(),flip=int(k) if k is not None else None,
      raw_gain=math.fsum(g0)+(direct if dnet>0 else 0),guard_wire=head.hex() if dnet>0 else '',paired_change=dnet>0 and k is not None,
      best_nonempty_gain=direct,best_nonempty_net=dnet,best_nonempty_bytes=len(head))
  if k is None:edge=row
  if best is None or row['net']>best['net']:best=row
 return dict(winner=best,fixed_A=edge,best_no_writer=plain,n_mask=len(legal),n_substring_classes=len(a),cartesian_choices=len(legal)*(len(a)+1))
