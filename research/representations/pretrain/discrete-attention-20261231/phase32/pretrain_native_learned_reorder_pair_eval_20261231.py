"""Matched explicit literal-swap control and same-law rank codec on actual
frozen-in-development FIT rank candidates, before any diagnostic freeze."""
import time,itertools,hashlib,json,gzip
from dataclasses import replace
import pretrain_native_shared_normalizer_deploy_20261231 as D
import pretrain_native_shared_normalizer_learner_20261231 as L
import pretrain_native_learned_reorder_deploy_20261231 as S
import pretrain_native_learned_reorder_fit_20261231 as F
import pretrain_native_learned_reorder_literals_20261231 as P
def base_head(w):
 x=gzip.decompress(w[3:]) if w.startswith(b'UZ1') else w;r=D.Reader(x)
 if r.get(4)!=b'UNR1':raise ValueError('base')
 c=r.get(1);m=D.readforest(r) if c==b'T' else D.readliteral(r) if c==b'L' else None
 if m is None:raise ValueError('codec')
 return x[:r.i]
def repack(head,P0):
 x=head+D.uv(len(P0))+b''.join(p.wire() for p in sorted(P0,key=lambda p:p.role));z=b'UZ1'+gzip.compress(x,mtime=0)
 return min((x,z),key=lambda x:(len(x),x))
def score(data,model,sorters):
 head=base_head(model.w);Q=[];raw=0.;detail={}
 for p in model.P.values():
  j=p.role;Y=tuple(F.raw_body(p,row[:j],model.M,sorters.get(j)) for row in data.fields)
  g,v,a,h=data.fitgate(j,Y);Q.append(replace(p,gate=g));raw+=v;detail[j]=dict(raw=v,hits=h,active=a,gate=g)
 w=S.wrap(repack(head,Q),sorters)
 return dict(wire=w,raw=raw,net=raw-len(w)*8*L.LN2,sorters=dict(sorters),detail=detail)
def matched(data,w):
 t=time.perf_counter();m=S.Model(w);roots={}
 for j,r in m.sorters.items():roots.setdefault(r.wire(),(r,[]))[1].append(j)
 C=[];meta=[]
 for r,J in roots.values():
  E=[]
  for j in J:
   p=m.P[j]
   for row in data.toks:
    x=tuple(row[p.source]);x=D.expand(x,m.M[p.map])[0] if p.map>=0 else x
    E.append((x,tuple(row[j])))
  q,info=P.from_rank(r,E);d=P.RankedDict(r.exceptions,r.default_anchor,r.rank)
  # Same-law rank code alternatives (dedup exact wire), plus literal table.
  U={x.wire():x for x in (r,d,q)};C.append((J,list(U.values())))
  meta.append(dict(roles=J,rank_bytes=len(r.wire()),rank_dictionary_bytes=len(d.wire()),**info))
 best_rank=None;best_pair=None;trail=[]
 for R in itertools.product(*(c[1] for c in C)):
  A={j:r for (J,_),r in zip(C,R) for j in J};z=score(data,m,A);anyrank=any(not isinstance(r,P.PairRep) for r in R)
  b=best_rank if anyrank else best_pair
  r=dict(types=[x.wire()[:4].decode() for x in R],raw=z['raw'],net=z['net'],bytes=len(z['wire']))
  if b is None or z['net']>b['net']:
   yes,c=(True,None) if b is None else F.exact(data,z,b);r['accepted']=yes;r['certificate']=c
   if yes:
    if anyrank:best_rank=z
    else:best_pair=z
  else:r['accepted']=False
  trail.append(r)
 return best_rank,best_pair,dict(roots=meta,variants=len(trail),trail=trail,wall_s=time.perf_counter()-t)
def desc(z):
 if z is None:return None
 m=S.Model(z['wire'])
 return dict(raw=z['raw'],net=z['net'],bytes=len(z['wire']),sha=hashlib.sha256(z['wire']).hexdigest(),
  types={j:r.wire()[:4].decode() for j,r in m.sorters.items()},sorters={j:dict(bytes=len(r.wire()),anchor_default=r.default_anchor,
    exceptions=len(r.exceptions),pairs=len(r.pairs) if isinstance(r,P.PairRep) else None,
    positive_ranks=sum(v>0 for v in r.rank.values()) if not isinstance(r,P.PairRep) else None) for j,r in m.sorters.items()},detail=z['detail'])
def run(data,rank_wires,literal_wires):
 best1=None;best0=None;seen=set();trail=[]
 for name,w in literal_wires.items():
  x=F.factors(data,w);a=sum(L.logfrac(z) for v in x.values() for z in v);q=dict(wire=w,raw=a,net=a-len(w)*8*L.LN2,sorters={},detail={})
  if best0 is None or F.exact(data,q,best0)[0]:best0=q
 for name,w in rank_wires.items():
  if w in seen:continue
  seen.add(w);a,b,info=matched(data,w);trail.append(dict(name=name,info=info,rank=desc(a),pair=desc(b)))
  if a is not None and (best1 is None or F.exact(data,a,best1)[0]):best1=a
  if b is not None and F.exact(data,b,best0)[0]:best0=b
 yes,c=F.exact(data,best1,best0)
 return dict(rank=desc(best1),control=desc(best0),rank_better=yes,exact_comparison=c,trail=trail,
  rank_wire=best1['wire'].hex(),control_wire=best0['wire'].hex())
