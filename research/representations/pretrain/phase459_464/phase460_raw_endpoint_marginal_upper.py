"""Same-marginal RAW endpoint coupling upper, independent of delimiter.
Actual fixed raw-start prior and causal one-byte suffix STOP induce a
proper joint start/end law. Compute endpoint and cut-crossing mass
upper in linear raw field length, without Cartesian span enumeration.
All valid same-field ordered couplings preserving BOTH marginals
have the same cut-crossing mass and each target hit at most its
start/end/crossing capacity. Safe summed upper (not LP optimum).
Compare to actual freely generated competing raw word from Phase456;
other fragment and old branches fixed. Source only.
"""
from phase455_shared_latent_span import fields,weight_boxes,segments,Hazard,Overlay,SegmentOverlay,Reader,F
from phase456_source_competitors import raw_hits,seg_hits
from pathlib import Path
import pickle,json,time,sys
from collections import Counter
def up(q):return -((-q.numerator)//q.denominator)
def main():
 t=time.monotonic();I=fields();witness=pickle.loads(Path('phase456_source_competitors.private.bin').read_bytes())
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=raw.pop(0);S=1<<H['bits'];alpha=F(*H['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));assert hz.depth<=1
 p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint();hs=F(p.uint(),p.uint());th=F(p.uint(),p.uint())
 r0=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());r1=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes())
 R=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R.pop(0)
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 C=Counter();out=[]
 for i,(f,row,srow,z) in enumerate(zip(I,raw,R,witness)):
  prior=f[:-1];w=f[-1];v=z['pred'];G=[segments(s,d)for s in prior]
  C['frames']+=1;C['witness_same']+=z['same']
  rpos,L,U=weight_boxes(prior,row['anchors'],r0,S)
  idx={p:j for j,p in enumerate(rpos)};E=[];T=[];P=[]
  for k,s in enumerate(prior):
   p=[U[idx[k,j]] for j in range(len(s)+1)];e=[];cross=[];old=0
   for j,a in enumerate(p):
    if j==len(s):e.append(old+a);break
    q=hz.rate(s[j-1:j]) if j else hz.default
    e.append(up(q*old)+up(hz.rate(b'')*a))
    old=up((1-q)*old)+up((1-hz.rate(b''))*a);cross.append(old)
   assert len(e)==len(p) and len(cross)==len(s);P.append(p);E.append(e);T.append(cross);C['raw_positions']+=len(p)
  target=list(raw_hits(prior,w));assert sorted(target)==sorted(map(tuple,row['hits']))
  H0=H1=HS=HE=0
  for k,j in target:
   end=j+len(w);HS+=P[k][j];HE+=E[k][end];a=min(P[k][j],E[k][end]);H0+=a
   H1+=min(a,min(T[k][j:end],default=S))
  C['target_hits']+=len(target)
  # Strictly valid upper also when target absent or no crossing.
  rawU=min(F(1),F(H1,S));bareU=min(F(1),F(H0,S))
  # Fixed segment component, exact target upper vs real comparator lower.
  spos,SL,SH=weight_boxes(tuple(bytes(len(g)-1)for g in G),srow['anchors'],r1,S);si={p:j for j,p in enumerate(spos)}
  def segmass(hits,box):
   return sum((F(box[si[k,j]],S)*(1-hs)**n*(1 if j+n==srow['lengths'][k]else hs) for k,j,n in hits),F(0))
  fixed=(1-alpha)*Y[-1][i][1]+alpha*th*(segmass(z['seg_target'],SH)-segmass(z['seg_comp'],SL))
  upper=fixed+alpha*(1-th)*rawU;bare=fixed+alpha*(1-th)*bareU
  C['strict_excluded_same_marginals']+=not z['same'] and upper<0
  C['strict_excluded_start_end_only']+=not z['same'] and bare<0
  C['strict_excluded_start_fixed']+=not z['same'] and fixed+alpha*(1-th)*min(F(1),F(HS,S))<0
  C['strict_excluded_end_fixed']+=not z['same'] and fixed+alpha*(1-th)*min(F(1),F(HE,S))<0
  C['crossing_tightens']+=H1<H0
  C['raw_target_absent']+=not target
  out.append((i,z['same'],fixed,rawU,bareU,upper))
 O=dict(scope='actual first raw TRAIN reference, one free witnessed competitor fixed segment/old branches. Raw donor any valid same-field ordered start/end coupling preserving actual current two marginals; upper via sum min per-hit capacity, competitor raw lower0. Not exact optimal LP; no claims general model or heldout.',counts=dict(C),upper_possible=C['frames']-C['strict_excluded_same_marginals'],upper_without_crossing=C['frames']-C['strict_excluded_start_end_only'],upper_start_fixed=C['frames']-C['strict_excluded_start_fixed'],upper_end_fixed=C['frames']-C['strict_excluded_end_fixed'],seconds=time.monotonic()-t)
 Path('phase460_raw_endpoint_marginal_upper.json').write_text(json.dumps(O,indent=2));Path('phase460_raw_endpoint_marginal_upper.private.bin').write_bytes(pickle.dumps(out));print(json.dumps(O))
if __name__=='__main__':main()
