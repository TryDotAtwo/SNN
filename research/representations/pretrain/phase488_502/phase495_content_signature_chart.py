"""Actual variable-arity raw-content type signature chart.
Every raw span can start/end at arbitrary cut and includes partial/empty
fragments. Learned type decoder is input-only, all-string. Complete
target-witnessed signature trie is a finite content operation proposal;
prefix absence provably excludes ALL later matching signatures. No raw
offsets supplied at inference. Positive directed old RBC2 path law.
"""
from pathlib import Path
from raw_context_type_tree import read,type_of
from raw_context_type_projection import read_overrides
from phase429_natural_raw_ppm import fields
from phase445_natural_segment_birth import segments
from phase461_joint_boundary_panel import fl,ce
from causal_native_package import Reader
from fractions import Fraction as F
from collections import defaultdict,Counter
from functools import lru_cache
import pickle,json,time,resource,sys
def main(sec):
 t=time.monotonic();I=fields();S,P=pickle.loads(Path('phase472_matched_bank_packet.private.bin').read_bytes())
 T=read(Path('phase485_contextual_type.cp.private.bin').read_bytes());O=read_overrides(Path('phase488_distributional_overrides.cp.private.bin').read_bytes())
 r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();D=bytes((d,))
 @lru_cache(None)
 def typ(w):return O.get(w,type_of(T,w))
 actual=[tuple(typ(w)for w in f[-1].split(D))for f in I];keys=tuple(sorted(set(actual)));idx={v:i for i,v in enumerate(keys)};trie=[{}];ends={}
 for v,i in idx.items():
  n=0
  for x in v:
   j=trie[n].get(x)
   if j is None:j=len(trie);trie[n][x]=j;trie.append({})
   n=j
  ends[n]=i
 C=Counter();out=[]
 for i,(f,r)in enumerate(zip(I,P,strict=True)):
  c=f[0];n=len(c);H=r['hazards'];assert n==r['length'];comps=r['components'];Z=defaultdict(lambda:[0,0]);A=[];EM=[]
  for z in comps:
   co=z['coefficient'];A.append(tuple((fl(l*co[0]),ce(h*co[1]))for l,h in z['starts']));EM.append(z['end_weights'])
  # Context prior component weights applied BEFORE raw span STOP;
  # true old start weight and hazard still exact. Fixed directed grid.
  for s in range(n+1):
   if not any(x[s][1]for x in A):continue
   node=0;start=s;sl=sh=S;e=s
   while True:
    C['actual_prefix_visits']+=1
    typ0=typ(c[start:e]);nxt=trie[node].get(typ0)
    if nxt is not None and nxt in ends:
     q=ends[nxt]
     if e==n:vl,vh=sl,sh
     elif e==s:vl=vh=0 # actual fresh hazard0
     else:
      h=H[e];p,b=h.numerator,h.denominator;vl=sl*p//b;vh=(sh*p+b-1)//b
     l=sum(x[s][0]for x,E in zip(A,EM)if E[e]);h=sum(x[s][1]for x,E in zip(A,EM)if E[e])
     z=Z[q];z[0]+=l*vl//S;z[1]+=(h*vh+S-1)//S
     C['actual_signature_hits']+=bool(h*vh)
    if e==n:break
    if e!=s:
     q=H[e];p,b=q.numerator,q.denominator;sl=sl*(b-p)//b;sh=(sh*(b-p)+b-1)//b
    if c[e]==d:
     if nxt is None:
      C['prefix_pruned']+=1;break
     node=nxt;start=e+1
    e+=1
  # actual raw target aliases ALL have same raw content type signature;
  # complete context hit source independent of target signature scanner.
  h0=h1=F(0)
  for z in comps:
   co=z['coefficient'];h0+=co[0]*sum((F(l,S)for s,e,l,h in z['hits']),F(0));h1+=co[1]*sum((F(h,S)for s,e,l,h in z['hits']),F(0))
  q=idx[actual[i]];l,h=Z.get(q,(0,0));assert F(h,S)>=h0 and h>0
  out.append((i,tuple((k,l,h)for k,(l,h)in sorted(Z.items())if h),q,(h0,h1)))
  C['frames']+=1;C['active_signature_cells']+=sum(bool(h)for l,h in Z.values())
  if (i+1)%100==0:print(dict(C),'seconds',round(time.monotonic()-t,2),flush=True)
  if time.monotonic()-t>sec:raise TimeoutError('actual source resource limit')
 Path('phase495_content_signature_chart.private.bin').write_bytes(pickle.dumps((S,keys,out)))
 R=dict(scope='actual complete witnessed raw-content type-sequence prior classes via exact finite signature prefix pruning, every raw cut including partial/empty, strongest RBC2 prior component weights, all actual source answer aliases. No semantic labels, target offset or heldout.',counts=dict(C),signatures=len(keys),trie_nodes=len(trie),max_arity=max(map(len,keys)),cache=typ.cache_info()._asdict(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase495_content_signature_chart.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
