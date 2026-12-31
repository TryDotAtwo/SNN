"""Recover selected previously scored nontrivial support CP without scoring
again. Remove duplicate all-allow clone (exactly WCA with extra code)."""
from raw_semantic_success_fit_world import *
def main(rawfile,ctxfile,contextrows,head,record,out):
 j=json.load(open(record));eligible=[(i,r)for i,r in enumerate(j['rows'])if r['mask_pairs']or not r['default']]
 ix,v=max(eligible,key=lambda z:F(z[1]['paid_vs_WCA'][0]));raw=Path(rawfile).read_bytes();C=ContextModel.read(Path(ctxfile).read_bytes());E=read_contexts(contextrows);S,Z,dep,s,A,Y,menu=prepare(raw,E,C);W=Weighted.read(Path(head).read_bytes());D=defaultdict(lambda:[0]*len(S));N=0
 for (i,d,f),y in zip(Z,Y):
  if y is not None:D[d][y]+=1;N+=1
 D={d:tuple(c)for d,c in D.items()};Q=candidates(W,D);full=tuple(range(len(S)));seen=set();seq=[]
 def add(X,k):
  X=WSC.read(X.wire());z=X.wire()
  if z in seen:return False
  seen.add(z);seq.append((X,k))
  return True
 for default in (0,1):
  d0=full if default else ()
  for k in ('all stored pair outcomes','argmax stored outcome','observed direct support'):
   R={}
   for p,V in Q.items():
    if k=='all stored pair outcomes':q=full
    elif k=='argmax stored outcome':q=(max(range(len(S)),key=lambda c:(W.model.law(*p)[c],-c)),)
    else:q=max((z for z in V if z and z!=full),key=len,default=full)
    if q!=d0:R[p]=q
   add(WSC(W,default,R),k)
 stream,G,L=candidate_masks(WSC(W,1,{}),D)
 for X,k,meta in stream:
  add(X,k)
  if len(seq)>ix:break
 X,k=seq[ix];assert k==v['kind']and len(X.wire())==v['bytes']and X.default==v['default']and len(X.masks)==v['mask_pairs']
 Path(out).write_bytes(X.wire());print({'reconstructed_index':ix,'kind':k,'bytes':len(X.wire()),'paid_surrogate':v['display'],'sha':hashlib.sha256(X.wire()).hexdigest(),'no_rescore':True})
if __name__=='__main__':main(*sys.argv[1:])
