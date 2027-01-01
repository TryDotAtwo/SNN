"""Actual TRAIN pretarget raw query-to-earlier-field occurrence posterior.
Uniformly select an observed preceding-field occurrence, condition on its
direct physical earlier-field copy parent. Exact positive directed
attribution from actual learned JLG1; no semantic feature or supplied
answer span. RPT1 records ALL target string matches for source score
only, never for runtime anchor generation. No DEV/test.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase416_raw_gate_reader import Gate
from recovered_source_base import dy
from fractions import Fraction as F
from collections import defaultdict
import struct,pickle,json,time,resource
def main():
 t=time.monotonic();I=fields();meta=json.loads(Path('phase429_raw_sequence_ppm.json').read_text());H=tuple(F(*x)for x in meta['stop_hazards']);z=Path('phase429_raw_event_tape.private.bin').read_bytes();K,T=struct.unpack_from('<QQ',z,4);assert K==len(H)==3 and z[:4]==b'RQT1';G=Gate.read(Path('phase431_learned_local_gate.cp.private.bin').read_bytes(),K);D=G.d;Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);alpha=F(999,1000);Sbits=24+T.bit_length();S=1<<Sbits
 def fl(x):return x.numerator//x.denominator
 def ce(x):return -((-x.numerator)//x.denominator)
 def hits(w,prior):
  Z=[]
  for j,s in enumerate(prior):
   if not w:Z.extend((j,k)for k in range(len(s)+1));continue
   k=s.find(w)
   while k>=0:Z.append((j,k));k=s.find(w,k+1)
  return Z
 frames=[];b0={};hist=[];f=-1;pos=0;v=0;anchors={};cross=0;peak=0;totalanchors=0;activeframes=0;rawcopy=[F(0),F(0)]
 for e in range(T):
  y,j,flags=struct.unpack_from('<HHB',z,20+37*e)
  if flags&1:f+=1;b0={};hist=[];anchors={};pos=0
  if flags&2:pos=0
  if j==2:
   if flags&2:
    # Query complete, all anchor statistics frozen before response.
    w=I[f][2];prior=I[f][:2];Plo,Phi,_,_,U=Y[2][f];assert U>0
    wl=alpha*U/((1-alpha)*Phi+alpha*U);wh=alpha*U/((1-alpha)*Plo+alpha*U);assert 0<wl<=wh<=1
    lo=sum((a for a,b in anchors.values()),F(0));hi=sum((b for a,b in anchors.values()),F(0));rawcopy[0]+=lo;rawcopy[1]+=hi
    if anchors:
     assert 0<lo<=hi;activeframes+=1
     V=[(p0,p1,max(0,fl(a*S/hi)),min(S,ce(b*S/lo)))for (p0,p1),(a,b)in sorted(anchors.items())];assert sum(a for j,k,a,b in V)<=S<=sum(b for j,k,a,b in V)
    else:V=[]
    pts=hits(w,prior);assert pts and all(0<=k<=len(prior[i])and k+len(w)<=len(prior[i])for i,k in pts)
    frames.append(dict(lengths=[len(s)for s in prior],target_len=len(w),hits=pts,anchors=V,copy_weight=[fl(wl*S),min(S,ce(wh*S))],reserve_floor=[(1-wh).numerator,(1-wh).denominator]));peak=max(peak,len(V));totalanchors+=len(V)
   continue
  keys=tuple(tuple(hist[len(hist)-k:])for k in range(0,min(D,len(hist))+1));k=next((x for x in reversed(keys)if x in b0),None);row=b0.get(k);r=G.rate(j,b''.join(q.to_bytes(2,'little')for q in k))if row else F(0)
  if j==1 and r and row:
   n,C=row;ids=C.get(y,[]);h=len(ids);prior_ids=[id for id in ids if id[0]<j]
   if prior_ids:
    if y==256:invL=invU=1/H[j]
    else:
     a,b,c,d=struct.unpack_from('<QQqq',z,20+37*e+5);invL=dy(a,c)/(1-H[j]);invU=dy(b,d)/(1-H[j])
    A0=r.numerator;B0=r.denominator;Z=B0*(n+1)-A0*n;pL=A0*invL/(Z+A0*h*invL);pU=A0*invU/(Z+A0*h*invU);assert 0<pL<=pU and h*pU<1
    for id in prior_ids:
     a,b=anchors.get(id,(F(0),F(0)));anchors[id]=a+pL,b+pU
    cross+=1
  for k in keys:
   n,C=b0.get(k,(0,{}));C.setdefault(y,[]).append((j,pos));b0[k]=(n+1,C)
  if D:hist.append(y);hist=hist[-D:]
  pos+=1
 assert len(frames)==len(I)==f+1
 header=dict(format='RPT1',bits=Sbits,frames=len(frames),hazard=[H[-1].numerator,H[-1].denominator],alpha=[alpha.numerator,alpha.denominator],anchor_fields=list(range(K-2)));Path('phase432_pointer.private.jsonl').write_text(''.join(json.dumps(w)+'\n'for w in [header,*frames]));R=dict(scope='actual source pretarget query matching prior-field physical occurrence posterior, normalized conditional on positive direct cross-field copies. All raw answer occurrences only used in source scoring packet, no supplied offset metadata, no test',frames=len(frames),active_anchor_frames=activeframes,positive_cross_parent_events=cross,total_anchor_positions=totalanchors,peak_anchor_positions=peak,expected_cross_parent_count=[float(x)for x in rawcopy],actual_answer_hit_positions=sum(len(q['hits'])for q in frames),fixed_point_bits=Sbits,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase432_natural_pointer_packet.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
