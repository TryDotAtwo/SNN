"""Actual complete ALL-span expected content-type counts at neutral.
Split raw spans at the learned literal delimiter incl empty/partial
fragments. For each physical chunk partition every included token into:
both cuts inside; first suffix crossing next delimiter; last prefix
from earlier live starts; full internal chunk. Positive exact directed
forward/backward old RBC2 path law, no witness trie / all-span grid.
Independent total-token moment = context path mass + crossed delimiters.
"""
from pathlib import Path
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from phase461_joint_boundary_panel import fl,ce
from causal_native_package import Reader
from fractions import Fraction as F
from collections import defaultdict,Counter
from functools import lru_cache
import pickle,json,time,resource,sys
def main(sec):
 t=time.monotonic();I=fields();S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes());D=pickle.loads(Path('phase484_content_type_source.private.bin').read_bytes());L=pickle.loads(Path('phase488_distributional_types.private.bin').read_bytes());T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint()
 @lru_cache(None)
 def typ(w):return O.get(w,type_of(T,w))
 def mul(a,b):return a[0]*b[0]//S,(a[1]*b[1]+S-1)//S
 def rate(a,p,q):return a[0]*p//q,(a[1]*p+q-1)//q
 def add(a,b):return a[0]+b[0],a[1]+b[1]
 zero=(0,0);one=(S,S);out=[];C=Counter()
 for i,(f,r)in enumerate(zip(I,P,strict=True)):
  c,q,y=f;n=len(c);H=r['hazards'];hs=tuple((x.numerator,x.denominator)for x in H);chunks=[];a=0
  for j,v in enumerate(c):
   if v==d:chunks.append((a,j));a=j+1
  chunks.append((a,n));tok=defaultdict(lambda:[0,0]);expected=zero;context=zero;target=(F(0),F(0))
  def acc(k,z):
   v=tok[k];v[0]+=z[0];v[1]+=z[1]
  for cmp in r['components']:
   co=cmp['coefficient'];A=tuple((fl(l*co[0]),ce(h*co[1]))for l,h in cmp['starts']);B=cmp['end_weights'];assert n+1==len(A)==len(B)
   Fw=[zero]*(n+1);V=[zero]*(n+1);V[n]=one if B[n]else zero
   for j in range(n-1,-1,-1):
    p,q0=hs[j];V[j]=add(rate(one,p,q0)if B[j]else zero,rate(V[j+1],q0-p,q0))
   for j in range(n):
    p,q0=hs[j];Fw[j+1]=add(rate(Fw[j],q0-p,q0),A[j])
   z=zero
   for j in range(n+1):z=add(z,mul(A[j],V[j+1]if j<n else V[n]))
   context=add(context,z);expected=add(expected,z)
   for a,b in chunks:
    # Every crossing delimiter contributes one extra raw fragment.
    if b<n:expected=add(expected,mul(Fw[b+1],V[b+1]))
    # both cuts within chunk (first/only token), and first suffix
    # crossing the next physical delimiter.
    for s in range(a,b+1):
     if not A[s][1]:continue
     v=A[s]
     if s==n and B[n]:acc(typ(b''),v)
     for e in range(s+1,b+1):
      if e==n:stop=v
      else:
       p,q0=hs[e];stop=rate(v,p,q0);v=rate(v,q0-p,q0)
      if B[e]:acc(typ(c[s:e]),stop)
      C['within_chunk_visits']+=1
     if b<n:
      # v has survived all used cuts <=b; for s=b fresh emits
      # delimiter with h_empty=0, no used STOP at same start.
      acc(typ(c[s:b]),mul(v,V[b+1]))
    # earlier live start, last prefix stops inside chunk, or complete
    # internal chunk survives next delimiter.
    v=Fw[a]
    for e in range(a,b+1):
     if e==n:stop=v
     else:
      p,q0=hs[e];stop=rate(v,p,q0);v=rate(v,q0-p,q0)
     if B[e]:acc(typ(c[a:e]),stop)
     C['earlier_chunk_visits']+=1
    if b<n:acc(typ(c[a:b]),mul(v,V[b+1]))
   h0,h1=target
   h0+=co[0]*sum((F(l,S)for s,e,l,h in cmp['hits']),F(0));h1+=co[1]*sum((F(h,S)for s,e,l,h in cmp['hits']),F(0));target=(h0,h1)
  a=sum(z[0]for z in tok.values());b=sum(z[1]for z in tok.values());assert max(a,expected[0])<=min(b,expected[1])
  assert context[0]<=S and F(context[1],S)>=target[0]
  qt=Counter(L[x]for x in D['frames'][i][1]);yt=Counter(typ(w)for w in y.split(bytes((d,))))
  out.append(dict(expect=tuple((k,l,h)for k,(l,h)in sorted(tok.items())if h),query=tuple(sorted(qt.items())),target_counts=tuple(sorted(yt.items())),context_target=target,context_mass=context,raw=r['raw'],direct=r['direct'],fixed=r['fixed'],raw_weight=r['raw_weight']))
  C['frames']+=1;C['active_content_types']+=sum(bool(v[1])for v in tok.values())
  if (i+1)%100==0:print(dict(C),'seconds',round(time.monotonic()-t,2),flush=True)
  if time.monotonic()-t>sec:raise TimeoutError
 Path('phase500_content_count_moments.private.bin').write_bytes(pickle.dumps((S,out)))
 R=dict(scope='actual complete all-span expected content fragment-type counts via positive chunk decomposition under strongest RBC2 normalized raw context prior, independent delimiter crossing total-moment parity every frame. No target-derived detector or heldout.',counts=dict(C),cache=typ.cache_info()._asdict(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase500_content_count_moments.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
