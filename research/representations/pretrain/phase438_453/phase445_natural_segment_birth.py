"""Input-source-derived raw block segmentation and proper stopped span
donor. Choose delimiter by actual lossless input dictionary code, NOT
answer labels or fit to answer offset. Start at nonempty fragment start,
STOP only at nonempty fragment ends, geometric over fragments with
forced last nonempty endpoint. No semantic word/punctuation rules.
Exact actual full source comparison to strongest RNS3 pointer+STOP.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from phase444_pointer_map_certificate import weight_boxes
from phase402_raw_observer_panel import blob
from recovered_source_base import u
from directed_source_score import fit_rate,score,ticks
from fractions import Fraction as F
from collections import Counter
import json,pickle,time,resource

def profile(inputs,d):
 C=Counter();lengths=0;blocks=0
 for w in inputs:
  s=w.split(bytes((d,)));C.update(s);lengths+=len(u(len(s)));blocks+=len(s)
 # Two actual lossless dictionary orders, both decode to exact raw
 # strings and separator. Physical ranked IDs/field length included.
 a=sorted(C);old=b'';front=len(u(len(a)))
 for x in a:
  k=0
  for i,j in zip(old,x):
   if i!=j:break
   k+=1
  front+=len(u(k))+len(blob(x[k:]));old=x
 lex=front+sum(C[x]*len(u(i))for i,x in enumerate(a))
 b=sorted(C,key=lambda x:(-C[x],x));lit=len(u(len(b)))+sum(len(blob(x))+C[x]*len(u(i))for i,x in enumerate(b))
 return min(lex,lit)+lengths+len(u(d))+1,blocks,len(C)

def segments(s,d):
 B=[];i=0
 for w in s.split(bytes((d,))):
  if w:B.append((i,i+len(w)))
  i+=len(w)+1
 return B

def main():
 t=time.monotonic();I=fields();inputs=tuple(w for f in I for w in f[:-1]);C=Counter(y for w in inputs for y in w);P={d:profile(inputs,d)for d in C};d=min(P,key=lambda x:(P[x],x));priced=P[d];S=1<<24
 # The selected input partition is frozen before response scoring.
 # Data-derived fragment duration from complete ordinary raw targets.
 N=len(I);lengths=[len(segments(f[-1],d))for f in I];assert all(lengths);h=F(N,sum(lengths));assert 0<h<=1
 W=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));head=W.pop(0);A=1<<head['bits'];alpha=F(*head['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*head['hazard']));M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());Y,D=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(D);R=[];matches=0;hit_count=0;start_count=0
 for i,(f,row)in enumerate(zip(I,W)):
  w=f[-1];prior=f[:-1];pos,L,H=weight_boxes(prior,row['anchors'],M,A);ids={p:j for j,p in enumerate(pos)};rate=hz.rate(w);surv=hz.survival(w);lo=hi=F(0);a0=a1=0;nt=0;nb=0
  # Actual segmentation source prior, fixed all nonempty starts/end
  # roles. Whole old raw span donor target exact directed interval.
  G=[segments(s,d)for s in prior];maps=[({p:j for j,(p,q)in enumerate(g)},{q:j for j,(p,q)in enumerate(g)})for g in G];ns=sum(map(len,G));assert ns>0 # actual source cohort; general runtime uses raw donor fallback if empty
  start_count+=ns
  for j,p in row['hits']:
   ix=ids[j,p];v=1 if p+len(w)==len(prior[j])else rate;lo+=F(L[ix],A)*v;hi+=F(H[ix],A)*v
   f0,f1=maps[j];q=p+len(w)
   if p in f0 and q in f1 and f1[q]>=f0[p]:
    k=f1[q]-f0[p]+1;assert k==lengths[i];nt+=1;nb+=f1[q]==len(G[j])-1
  dl,du=surv*lo,surv*hi;seg=(1-h)**(lengths[i]-1)*(h*(nt-nb)+nb)/ns if ns else F(0);matches+=seg>0;hit_count+=nt
  p,q,_,_,U=Y[-1][i];oldlo=(1-alpha)*p+alpha*dl;oldhi=(1-alpha)*q+alpha*du;newlo=(1-alpha)*p+alpha*seg;newhi=(1-alpha)*q+alpha*seg;assert 0<oldlo<=oldhi and 0<newlo<=newhi;R.append((newlo/oldhi,newhi/oldlo))
 wire=b'RSB1'+u(d)+u(h.numerator)+u(h.denominator);O=fit_rate(R,24);upper=min(x[3]for x in O)/S;O.extend([(F(0),0,0,0),(F(1),*score(R,F(1),24),0)]);best=None
 for r,a,b,_ in O:
  w=wire+u(r.numerator)+u(r.denominator)if r else b'';fee=8*len(blob(w))if w else 0;v=(a/S-fee,b/S-fee,r,a/S,b/S,w)
  if best is None or v[0]>best[0]:best=v
 O=dict(scope='actual input-only lossless dictionary-selected raw delimiter, proper nonempty block-aligned donor and actual raw segment duration, complete source all-use mixture with actual strongest RNS3 raw pointer+STOP baseline; no answer offsets, no test/correctness',input_raw_bytes=sum(map(len,inputs)),admitted_delimiters=len(C),chosen_delimiter_occurrences=C[d],selected_input_dictionary_code=priced[0],input_blocks=priced[1],dictionary_distinct=priced[2],raw_input_byte_code=sum(map(len,inputs)),frames=N,total_nonempty_prior_starts=start_count,aligned_target_frames=matches,aligned_hit_positions=hit_count,source_fragment_count=sum(lengths),fragment_stop=[h.numerator,h.denominator],rate=[best[2].numerator,best[2].denominator],raw_gain=best[3:5],paid_gain=best[:2],cp_bytes=len(best[-1]),all_rate_raw_upper=upper,accepted=best[0]>0,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase445_natural_segment_birth.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
 if O['accepted']:Path('phase445_natural_segment_birth.cp.private.bin').write_bytes(best[-1])
if __name__=='__main__':main()
