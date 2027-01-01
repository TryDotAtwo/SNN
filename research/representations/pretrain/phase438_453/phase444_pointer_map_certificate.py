"""Source-only FREE donor-prefix MAP certificate for actual RNS3
joint and detached models. Candidate search never sees target. Directed
physical start weights from actual independent raw query packet;
positive finite donor prefix cylinder bounds plus complete old reserve.
No raw predictions published. Target used after search only for paired
actual exact source target upper/discrimination. Unresolved is explicit.
"""
from pathlib import Path
from phase429_natural_raw_ppm import fields
from raw_prefix_hazard import Hazard
from raw_pointer_overlay import Overlay
from fractions import Fraction as F
from collections import defaultdict,Counter
import json,pickle,time,heapq,resource,sys
def weight_boxes(fields,anchors,model,S):
 N=sum(len(s)+1 for s in fields);domain=list(range(len(fields)-1));ND=sum(len(fields[j])+1 for j in domain);T=sum(w for c,w in model.row);Ulo=Uhi=F(0);A=defaultdict(lambda:[F(0),F(0)])
 def add(f,p,a,b):v=A[f,p];v[0]+=a;v[1]+=b
 for c,w in model.row:
  r=F(w,T)
  if c.kind==0:Ulo+=r;Uhi+=r;continue
  if c.kind==1:
   vl=vh=F(0)
   for f,p,l,h in anchors:
    q=p+c.offset
    if 0<=q<=len(fields[f]):
     a,b=F(l,S),F(h,S);vl+=a;vh+=b;add(f,q,r*a,r*b)
   Ulo+=r*(1-min(F(1),vh));Uhi+=r*(1-vl)
  else:
   n=0
   for f in domain:
    l=max(0,c.offset);h=min(len(fields[f]),len(fields[f])+c.offset)
    for q in range(l,h+1):add(f,q,r/ND,r/ND);n+=1
   Ulo+=r*(1-F(n,ND));Uhi+=r*(1-F(n,ND))
 L=[];H=[];P=[]
 for f,s in enumerate(fields):
  for p in range(len(s)+1):
   a,b=A[f,p];x=Ulo/N+a;y=Uhi/N+b;L.append((x*S).numerator//(x*S).denominator);H.append(-((-(y*S).numerator)//(y*S).denominator));P.append((f,p))
 assert sum(L)<=S<=sum(H);return P,L,H
def search(fields,positions,L,H,S,h,alpha,deadline):
 reserve=1-alpha;Q=[];serial=0;N=len(positions);best=None;bl=F(0);other=reserve;nodes=vis=0;complete=True
 def push(w,z,A):
  nonlocal serial
  upper=reserve+alpha*z*F(sum(H[i]for i in A),S)
  if upper<bl:return
  serial+=1;heapq.heappush(Q,(-float(upper),serial,w,z,A,upper))
 push(b'',F(1),tuple(range(N)))
 while Q:
  if time.monotonic()>deadline:complete=False;break
  _,_,w,z,A,upper=heapq.heappop(Q)
  if upper<bl:continue
  rate=h.rate(w);vl=vh=tl=th=0;groups=defaultdict(list);n=len(w);nodes+=1
  for i in A:
   f,p=positions[i];k=p+n;vl+=L[i];vh+=H[i];vis+=1
   if k==len(fields[f]):tl+=L[i];th+=H[i]
   else:groups[fields[f][k]].append(i)
  a=alpha*z*F(tl+rate*(vl-tl),S);b=reserve+alpha*z*F(th+rate*(vh-th),S);assert a<=b
  if best is None or a>bl:
   if best is not None:other=max(other,best[1])
   best=(w,b);bl=a
  elif w!=best[0]:other=max(other,b)
  nxt=z*(1-rate)
  if nxt:
   for y,ids in groups.items():push(w+bytes((y,)),nxt,tuple(ids))
 if best is None:return None,F(0),F(1),False,nodes,vis
 remain=max((q[-1]for q in Q),default=F(0));cert=complete and bl>max(other,remain)
 return best[0],bl,max(other,remain),cert,nodes,vis
def main(sec):
 t=time.monotonic();I=fields();r=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H0=r.pop(0);S=1<<H0['bits'];alpha=F(*H0['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H0['hazard']));Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);results=[]
 for name in ('joint','detached'):
  O=Overlay.read(Path('phase440_'+name+'.cp.private.bin').read_bytes());C=Counter();nodes=vis=0;deadline=t+sec
  for i,(f,row)in enumerate(zip(I,r)):
   if time.monotonic()>deadline:break
   prior=f[:-1];pos,L,H=weight_boxes(prior,row['anchors'],O,S);pred,lo,hi,cert,a,b=search(prior,pos,L,H,S,hz,alpha,deadline);nodes+=a;vis+=b
   if pred is None or time.monotonic()>deadline:break
   # The candidate was generated WITHOUT the later reference.
   w=f[-1];P0,P1,_,_,U=Y[-1][i];ids={p:j for j,p in enumerate(pos)};z=hz.survival(w);rate=hz.rate(w);up=F(0)
   for f0,p0 in row['hits']:
    k=ids[f0,p0];up+=F(H[k],S)*(1 if p0+len(w)==len(prior[f0])else rate)
   target_upper=(1-alpha)*P1+alpha*z*up
   C['complete_frames']+=1;C['unique_full_MAP_certified']+=cert;C['certified_correct']+=cert and pred==w;C['certified_wrong']+=cert and pred!=w;C['target_not_MAP_any_competitor']+=pred!=w and lo>target_upper;C['raw_pred_equal_reference']+=pred==w;C['donor_proposal_empty']+=not pred
   if C['complete_frames']%100==0:print(name,C['complete_frames'],dict(C),round(time.monotonic()-t,2),flush=True)
  results.append(dict(model=name,counts=dict(C),prefix_nodes=nodes,physical_position_visits=vis,complete=C['complete_frames']==len(I)))
 R=dict(scope='actual TRAIN free donor prefix search (no target to generate), certified full model MAP via complete old-reserve bound where margin separates. Unresolved not treated as decoded answer. Exact projected target upper compared after candidate selection. No independent quality',models=results,seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);Path('phase444_pointer_map_certificate.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main(float(sys.argv[1]))
