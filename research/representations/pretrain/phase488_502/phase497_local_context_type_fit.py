"""Exact shared-rate score of complete actual causal context ratios
from Phase491. Directed sum/tangent uses fixed-point integers, not
a giant unrelated-denominator Fraction sum. Strict old STOP reserve.
Actual final count-model portable state encodings priced separately.
"""
from pathlib import Path
from fractions import Fraction as F
from collections import Counter,defaultdict
from directed_source_score import ticks
from recovered_source_base import u
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from causal_native_package import Reader,blob
from phase429_natural_raw_ppm import fields
import pickle,json,time,sys,resource,numpy as np,math
def ceil(x):return -((-x.numerator)//x.denominator)
def fl(x):return x.numerator//x.denominator
def states(cp,ot,d):
 T=read(cp);OV=read_overrides(ot);U=Counter();raw=defaultdict(Counter);tr=[defaultdict(Counter),defaultdict(Counter)];tp=[defaultdict(Counter),defaultdict(Counter)]
 def typ(w,k):return OV.get(w,type_of(T,w))if k else type_of(T,w)
 for c,q,y in fields():
  prev=None;W=c.split(bytes((d,)))
  for j,w in enumerate(W):
   t=256 if j==len(W)-1 else d;v=(w,t);U[v]+=1;raw[prev][v]+=1
   for k in range(2):
    a=typ(w,k);b=None if prev is None else typ(prev[0],k);tr[k][b][a]+=1;tp[k][b][v]+=1
   prev=v
 words=sorted(U);ix={v:i+1 for i,v in enumerate(words)};p=b'RCS1'+u(len(words));old=b''
 for w,t in words:
  n=0
  while n<min(len(old),len(w))and old[n]==w[n]:n+=1
  p+=u(n)+blob(w[n:])+bytes([t==256])+u(U[w,t]);old=w
 def rows(D,key,val):
  out=u(len(D))
  for k,r in sorted(D.items(),key=lambda z:key(z[0])):
   out+=u(key(k))+u(len(r));prev=0
   for a,c in sorted(r.items(),key=lambda z:val(z[0])):
    x=val(a);out+=u(x-prev)+u(c);prev=x
  return out
 z=len(p);get=lambda x:0 if x is None else ix[x];ty=lambda x:0 if x is None else x+1
 return {'unigram':z,'raw_prev':z+len(rows(raw,get,get)),'tree_factor':z+len(rows(tr[0],ty,ty)),'distributional_factor':z+len(rows(tr[1],ty,ty)),'tree_prev':z+len(rows(tp[0],ty,get)),'distributional_prev':z+len(rows(tp[1],ty,get))}
def main(sec):
 t=time.monotonic();R=pickle.loads(Path('phase497_local_context_type_ratios.private.bin').read_bytes());cp=Path('phase485_contextual_type.cp.private.bin').read_bytes();ot=Path('phase488_distributional_overrides.cp.private.bin').read_bytes();r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();state={k:0 for k in R};N=len(next(iter(R.values())));S=1<<24;out=[]
 for k,rr in R.items():
  cost0=cp if k.startswith('tree')else cp+blob(ot)if k.startswith('distributional')else b'';mode=tuple(R).index(k)
  def code(g):return b'RTL1'+u(mode)+blob(cost0)+u(g.numerator)+u(g.denominator)
  minfee=8*len(blob(code(F(1,2))));dhi=sum(ceil(S*(h-1))for l,h in rr);U=max(F(0),F(3,2)*dhi/S)
  best=dict(rate=[0,1],raw=[0.,0.],paid=[0.,0.],fee_bits=0);offers=[]
  if U>minfee:
   # Actual numeric proposal only, cap at float range avoids overflow;
   # no clipping in the exact directed score.
   V=np.array([float(min(h,F(10)**300))-1 for l,h in rr]);lo,hi=0.,1.
   for _ in range(N.bit_length()+2):
    x=(lo+hi)/2
    if (V/(1+x*V)).sum()>0:lo=x
    else:hi=x
   x=(lo+hi)/2;Gs={min(F(N-1,N),max(F(1,N),F(x).limit_denominator(N))),min(F(N-1,N),max(F(1,N),F(x).limit_denominator(127)))}
   # Physical one-byte denominator boundary plus actual event count;
   # exact points and all-rate tangent, never γ=1 (old STOP reserve).
   for g in sorted(Gs):
    a=b=dl=dh=0
    for l,h in rr:
     x=1+g*(l-1);y=1+g*(h-1);a+=ticks(x,24)[0];b+=ticks(y,24)[1];e=(h-1)/y;dl+=fl(S*e);dh+=ceil(S*e)
    U=min(U,F(b,S)+2*max(F(0),(1-g)*F(dh,S),-g*F(dl,S)))
    c=code(g);fee=8*len(blob(c));paid=[a/S-fee,b/S-fee];offers.append(dict(rate=[g.numerator,g.denominator],raw=[a/S,b/S],paid=paid,fee_bits=fee))
    if paid[0]>best['paid'][0]:best=offers[-1];Path('phase497_'+k+'.cp.private.bin').write_bytes(c)
  z=dict(mode=k,fragment_events=N,positive_ratio_events=sum(h>0 for l,h in rr),static_code_bytes=len(cost0),portable_count_state_bytes=state[k],best=best,all_rate_raw_upper=float(U),all_rate_paid_upper=max(0.,float(U)-minfee),strict_full_code_plus_state_paid_lower=best['paid'][0]-8*state[k],offers=offers);out.append(z);print(json.dumps(z),flush=True)
  if time.monotonic()-t>sec:break
 O=dict(scope='actual proper frame-local causal context raw fragment+term sequence, exact finite physical rate scores and all shared rate source upper, full static type CP charged, final portable count state physical encoding priced separately, strict old query STOP reserve. No independent or answer quality.',models=out,fragment_events=N,complete=len(out)==len(R),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase497_local_context_type_fit.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
