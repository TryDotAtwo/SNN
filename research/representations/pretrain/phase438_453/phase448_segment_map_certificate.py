"""Free source MAP certificate for actual mixed raw/fragment donors.
Complete shared raw prefix tree, learned raw common-prefix STOP and
fragment endpoint-specific STOP; positive directed start survival.
Same actual pure old PPM phase reserve geometric whole-word envelope.
Candidate generation never observes reference; reference upper only
afterward. No raw predictions published, no heldout.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from phase445_natural_segment_birth import segments
from phase444_pointer_map_certificate import weight_boxes
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from raw_segment_pointer_overlay import SegmentOverlay
from causal_native_package import Reader
from fractions import Fraction as F
from collections import defaultdict,Counter
import json,pickle,heapq,time,sys,resource
def fl(x):return x.numerator//x.denominator
def ce(x):return -((-x.numerator)//x.denominator)
def scale(L,H,r):return fl(F(L)*r),ce(F(H)*r)

def search(prior,geom,rawpos,L,H,segpos,SL,SH,S,hz,hseg,alpha,theta,hold,deadline):
 beta=1-alpha;Q=[];serial=0;best=None;bl=F(0);other=beta*hold;nodes=vis=0;complete=True;end=[{b:i for i,(a,b)in enumerate(g)}for g in geom]
 R=[];D=[]
 for i,(f,p)in enumerate(rawpos):
  l,h=scale(L[i],H[i],alpha*(1-theta))
  if h:R.append((f,p,l,h))
 for i,(f,j)in enumerate(segpos):
  l,h=scale(SL[i],SH[i],alpha*theta)
  if h:D.append((f,geom[f][j][0],l,h))
 def push(w,R,D):
  nonlocal serial
  upper=F(sum(h for f,p,l,h in R)+sum(h for f,p,l,h in D),S)+beta*hold*(1-hold)**len(w)
  if upper<bl:return
  serial+=1;heapq.heappush(Q,(-float(upper),serial,w,R,D,upper))
 push(b'',tuple(R),tuple(D))
 while Q:
  if time.monotonic()>deadline:complete=False;break
  _,_,w,R,D,upper=heapq.heappop(Q)
  if upper<bl:continue
  n=len(w);rate=hz.rate(w);a=b=0;children=defaultdict(lambda:([],[]));nodes+=1
  for k,X in enumerate((R,D)):
   for f,p,l,h in X:
    q=p+n;vis+=1
    if k==0:r=F(1)if q==len(prior[f])else rate
    elif q in end[f]:r=F(1)if end[f][q]==len(geom[f])-1 else hseg
    else:r=F(0)
    a0,b0=scale(l,h,r);a+=a0;b+=b0
    if r<1:
     assert q<len(prior[f]);x,y=scale(l,h,1-r)
     if y:children[prior[f][q]][k].append((f,p,x,y))
  lo=F(a,S);hi=F(b,S)+beta*hold*(1-hold)**n
  if best is None or lo>bl:
   if best is not None:other=max(other,best[1])
   best=(w,hi);bl=lo
  elif w!=best[0]:other=max(other,hi)
  for y,(A,B)in children.items():push(w+bytes((y,)),tuple(A),tuple(B))
 if best is None:return None,F(0),F(1),False,nodes,vis
 remain=max((q[-1]for q in Q),default=F(0));cert=complete and bl>max(other,remain)
 return best[0],bl,max(other,remain),cert,nodes,vis

def main(sec):
 t=time.monotonic();I=fields();raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H0=raw.pop(0);S=1<<H0['bits'];alpha=F(*H0['alpha']);hold=F(*H0['hazard']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),hold);M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();hseg=F(r.uint(),r.uint());theta=F(r.uint(),r.uint());Sg=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));head=Sg.pop(0);assert head['bits']==H0['bits'];Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);results=[]
 for mode in ('joint','detached'):
  P=SegmentOverlay.read(Path('phase447_'+mode+'.cp.private.bin').read_bytes());C=Counter();nodes=vis=0;deadline=t+sec
  for i,(f,row,srow)in enumerate(zip(I,raw,Sg)):
   if time.monotonic()>deadline:break
   prior=f[:-1];G=[segments(s,d)for s in prior];rpos,L,H=weight_boxes(prior,row['anchors'],M,S)
   spos,SL,SH=weight_boxes(tuple(bytes(n-1)for n in map(len,G)),srow['anchors'],P,S)
   pred,lower,upper,cert,a,b=search(prior,G,rpos,L,H,spos,SL,SH,S,hz,hseg,alpha,theta,hold,deadline);nodes+=a;vis+=b
   if pred is None or time.monotonic()>deadline:break
   # Only now inspect the reference and its independent source score.
   w=f[-1];P0,P1,_,_,_=Y[-1][i];ridx={p:j for j,p in enumerate(rpos)};sidx={p:j for j,p in enumerate(spos)};q=F(0);k=F(0)
   for f0,p0 in row['hits']:q+=F(H[ridx[f0,p0]],S)*(1 if p0+len(w)==len(prior[f0])else hz.rate(w))
   for f0,p0 in srow['hits']:k+=F(SH[sidx[f0,p0]],S)*(1 if p0+srow['target_len']==srow['lengths'][f0]else hseg)
   U=(1-alpha)*P1+alpha*((1-theta)*hz.survival(w)*q+theta*(1-hseg)**srow['target_len']*k)
   C['complete_frames']+=1;C['unique_full_MAP_certified']+=cert;C['certified_reference_exact']+=cert and pred==w;C['certified_reference_different']+=cert and pred!=w;C['reference_not_MAP_any_competitor']+=pred!=w and lower>U;C['raw_candidate_equal_reference']+=pred==w;C['generated_candidate_empty']+=not pred;C['generated_candidate_bytes']+=len(pred)
   if C['complete_frames']%100==0:print(mode,dict(C),round(time.monotonic()-t,2),flush=True)
  results.append(dict(model=mode,counts=dict(C),prefix_nodes=nodes,physical_position_visits=vis,complete=C['complete_frames']==len(I)))
 R=dict(scope='actual TRAIN free mixed raw/segment finite donor prefix search, exact full MAP certificates via actual constant old phase STOP envelope, selected raw reference only after generation, no official EM/F1 or independent quality',models=results,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase448_segment_map_certificate.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
