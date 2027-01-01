"""Actual representation-aware fragment-index pointer source.
The frozen input-only delimiter defines ordered nonempty fragment
starts; each raw query-origin coordinate maps to the preceding
nonempty fragment start (leading positions to first). Relative
transport acts on fragment indices, not raw byte offsets. Raw target
only supplies all aligned source hits for exact training score.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase445_natural_segment_birth import segments
from phase444_pointer_map_certificate import weight_boxes
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from causal_native_package import Reader
from fractions import Fraction as F
from collections import defaultdict
from bisect import bisect_right
import json,pickle,hashlib,time,resource
def main():
 t=time.monotonic();I=fields();src=Path('phase438_hazard_pointer.private.jsonl').read_bytes();R=list(map(json.loads,src.splitlines()));H=R.pop(0);A=1<<H['bits'];alpha=F(*H['alpha']);p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint();h=F(p.uint(),p.uint());theta=F(p.uint(),p.uint());assert p.i==len(p.z);S0=alpha*theta;hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());Y,D=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(D)
 def fl(x):return x.numerator//x.denominator
 def ce(x):return -((-x.numerator)//x.denominator)
 out=[];ans=active=nhit=nanchor=0;copy=[0,0];maxextent=0
 for i,(f,r)in enumerate(zip(I,R)):
  w=f[-1];prior=f[:-1];G=[segments(s,d)for s in prior];assert all(G);maps=[({a:j for j,(a,b)in enumerate(g)},{b:j for j,(a,b)in enumerate(g)})for g in G];L=[len(g)-1 for g in G];N=sum(len(g)for g in G);maxextent=max(maxextent,*L);k=len(segments(w,d));assert k>0;pts=[];terminal=0
  for j,p0 in r['hits']:
   q=p0+len(w);a,b=maps[j]
   if p0 in a and q in b and b[q]>=a[p0]:
    assert b[q]-a[p0]+1==k;pts.append((j,a[p0]));terminal+=b[q]==len(G[j])-1
  Dseg=(1-h)**(k-1)*(h*(len(pts)-terminal)+terminal)/N;ans+=Dseg>0
  # Same complete current raw RNS3 donor probability interval.
  pos,Wlo,Whi=weight_boxes(prior,r['anchors'],M,A);ids={p:j for j,p in enumerate(pos)};v=hz.rate(w);s=hz.survival(w);lo=hi=F(0)
  for j,p0 in r['hits']:
   c=ids[j,p0];x=1 if p0+len(w)==len(prior[j])else v;lo+=F(Wlo[c],A)*x;hi+=F(Whi[c],A)*x
  Q0,Q1,_,_,_=Y[-1][i];B0=(1-alpha)*Q0+alpha*((1-theta)*s*lo+theta*Dseg);B1=(1-alpha)*Q1+alpha*((1-theta)*s*hi+theta*Dseg);assert 0<B0<=B1
  wl=S0*Dseg/B1;wh=S0*Dseg/B0;assert 0<=wl<=wh<1
  V=defaultdict(lambda:[0,0]);positions=[tuple(x for x,y in g)for g in G]
  for j,p0,a,b in r['anchors']:
   q=max(0,bisect_right(positions[j],p0)-1);z=V[j,q];z[0]+=a;z[1]+=b
  A0=[(j,p0,a,min(A,b))for (j,p0),(a,b)in sorted(V.items())];assert not A0 or sum(q[2]for q in A0)<=A<=sum(q[3]for q in A0)
  row=dict(lengths=L,target_len=k-1,hits=pts,anchors=A0,copy_weight=[fl(wl*A),min(A,ce(wh*A))],reserve_floor=[(1-wh).numerator,(1-wh).denominator]);out.append(row);active+=bool(A0);nhit+=len(pts);nanchor+=len(A0);copy[0]+=row['copy_weight'][0];copy[1]+=row['copy_weight'][1]
 H0=dict(format='RPT1',bits=H['bits'],frames=len(I),hazard=[h.numerator,h.denominator],alpha=[S0.numerator,S0.denominator],anchor_fields=list(range(len(I[0])-2)));z=''.join(json.dumps(r)+'\n'for r in [H0,*out]).encode();Path('phase446_segment_pointer.private.jsonl').write_bytes(z);O=dict(scope='actual natural source data-derived nonempty fragment index, monotone raw-origin projection; complete aligned raw target hit list only source score, strongest actual raw pointer+learned STOP+segment branch fixed, no test',frames=len(I),active_anchor_frames=active,anchor_positions=nanchor,aligned_hit_positions=nhit,aligned_target_frames=ans,max_fragment_index=maxextent,copy_posterior_sum=[q/A for q in copy],packet_sha256=hashlib.sha256(z).hexdigest(),prior_packet_sha256=hashlib.sha256(src).hexdigest(),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase446_segment_pointer_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
