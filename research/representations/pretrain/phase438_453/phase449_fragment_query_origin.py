"""Proper source-born raw fragment copy operation on the observed query.
Input-only chosen delimiter, no semantic token labels. Old learned
JLG raw first-delimiter-or-STOP law B(w) is exact; sample fragment from
old/copy mixture, then actual old conditional delimiter-vs-STOP at
fragment end. The terminator factor cancels from exact full source ratio.
All raw observable state writes unchanged. Exact pretarget prior
physical fragment origins; response not seen until source advance.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase445_natural_segment_birth import segments
from phase416_raw_gate_reader import KModel,KReader,Gate
from recovered_portable_role_checkpoint import advance
from causal_native_package import Reader
from recovered_source_base import u
from phase402_raw_observer_panel import blob
from directed_source_score import fit_rate,score,ticks
from collections import Counter,defaultdict
from fractions import Fraction as F
import pickle,json,time,resource

def main():
 t=time.monotonic();I=fields();D=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert D.raw(4)==b'RSB1';d=D.uint();G=Gate.read(Path('phase431_learned_local_gate.cp.private.bin').read_bytes(),3);M=KModel.read(Path('phase429_ppm_cp.private.bin').read_bytes());P=KReader(M);maxr=max([G.default.get(1,F(0))]+[r for (j,k),r in G.over.items()if j==1]);assert maxr<1;S=1<<24;R=[];frames=[];matches=0;source_count=0;oldN=[0,0]
 for f in I:
  context,query,answer=f;assert P.phase==0;advance(P,context);assert P.phase==1;hist=[];mem={};B=G.d
  def keys():return tuple(b''.join(q.to_bytes(2,'little')for q in hist[len(hist)-k:])for k in range(0,min(B,len(hist))+1))
  def write(K,y):
   for k in K:mem.setdefault(k,Counter())[y]+=1
   if B:hist.append(y);hist[:]=hist[-B:]
  for y in (*context,256):write(keys(),y)
  prior=segments(context,d);C=defaultdict(list)
  for k,(a,b)in enumerate(prior):C[context[a:b]].append(k)
  assert prior
  Z=[];wp=F(1);raw=bytearray()
  for y in (*query,256):
   K=keys();k=next((k for k in reversed(K)if k in mem),None);C0=mem.get(k,Counter());n=sum(C0.values());r=G.rate(1,k)if n else F(0)
   def prob(y):
    p=P.probability(y);return (1-r)*p+r*(p+C0[y])/(n+1)
   py=prob(y);assert py>0
   if y==d or y==256:
    term=prob(d)+prob(256);w=bytes(raw);B0=wp*term;ids=tuple(C.get(w,()));v=F(len(ids),len(prior));assert 0<B0<=1 and 0<=v<=1
    R.append((v/B0,v/B0));matches+=bool(ids);source_count+=len(ids);Z.append((B0,v,ids,len(prior),y));wp=F(1);raw.clear()
   else:wp*=py;raw.append(y)
   P.observe(y);write(K,y);a,b=ticks(py,24);oldN[0]-=b;oldN[1]-=a
  assert P.phase==2;frames.append(tuple(Z));advance(P,answer)
 assert P.reset_boundary()and len(frames)==len(I);O=fit_rate(R,24);U=min(x[3]for x in O)/S;O.append((F(0),0,0,0));best=None
 for r,a,b,_ in O:
  w=b'QFC1'+u(r.numerator)+u(r.denominator)if r else b'';fee=8*len(blob(w))if w else 0;v=(a/S-fee,b/S-fee,r,a/S,b/S,w)
  if best is None or v[0]>best[0]:best=v
 Path('phase449_fragment_origin.private.bin').write_bytes(pickle.dumps(frames,protocol=5));O=dict(scope='actual natural TRAIN raw query fragment-origin proper copy, full exact JLG first delimiter/STOP law and same actual conditional terminator; no semantic labels, offsets, response input or test',frames=len(I),actual_fragment_events=len(R),matched_fragment_events=matches,physical_prior_fragment_hits=source_count,old_query_NLL=[v/S for v in oldN],old_query_rate_max=[maxr.numerator,maxr.denominator],old_query_uniform_STOP_floor=[((1-maxr)*M.h[1]).numerator,((1-maxr)*M.h[1]).denominator],rate=[best[2].numerator,best[2].denominator],raw_gain=best[3:5],paid_gain=best[:2],cp_bytes=len(best[-1]),all_rate_raw_upper=U,accepted=best[0]>0,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase449_fragment_query_origin.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
 if O['accepted']:Path('phase449_fragment_query_origin.cp.private.bin').write_bytes(best[-1])
if __name__=='__main__':main()
