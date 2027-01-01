"""Free MAP for actual finite joint conditioned raw donor bank.
Suffix positive Doob potentials on actual raw previous fields; no target
used for proposal/search. Whole model probability upper includes unchanged
old reserve and learned fragment donor. Directed integer weights.
"""
from phase448_segment_map_certificate import *
from phase461_joint_boundary_panel import ports
from pathlib import Path
import pickle,json,time,sys
def potentials(prior,hz,b,S):
 # nonempty emitted prefix hazard (all paths use same last raw byte);
 # fresh start rate handled separately.
 V=[];W=[]
 for s in prior:
  l=[0]*(len(s)+1);h=l.copy();l[-1]=h[-1]=S*int(b in ports(s,len(s)))
  for j in range(len(s)-1,-1,-1):
   r=hz.rate(s[j-1:j]) if j else hz.default;q=int(b in ports(s,j));l[j]=fl(r*q*S+(1-r)*l[j+1]);h[j]=ce(r*q*S+(1-r)*h[j+1])
  L=l[:];H=h[:]
  for j in range(len(s)):
   r=hz.rate(b'');q=int(b in ports(s,j));L[j]=fl(r*q*S+(1-r)*l[j+1]);H[j]=ce(r*q*S+(1-r)*h[j+1])
  V.append((l,h));W.append((L,H))
 return V,W
def search_bank(prior,geom,rawpos,L,H,segpos,SL,SH,S,hz,hseg,alpha,theta,hold,deadline,bank):
 beta=1-alpha;wa=alpha*(1-theta);Q=[];serial=0;best=None;bl=F(0);other=beta*hold;nodes=vis=0;complete=True;end=[{z:i for i,(x,z) in enumerate(q)}for q in geom]
 active=[];cond=[];neutral=F(1)-sum(g for a,b,g in bank)
 for a,b,g in bank:
  V,W=potentials(prior,hz,b,S);zl=zh=0
  for i,(f,p) in enumerate(rawpos):
   if a in ports(prior[f],p):
    zl+=fl(F(L[i]*W[f][0][p],S));zh+=ce(F(H[i]*W[f][1][p],S))
  if zh==0:neutral+=g;continue
  assert zl>0;active.append((a,b,g,V,W));C=[]
  for i,(f,p) in enumerate(rawpos):
   if a in ports(prior[f],p):
    l=fl(F(L[i]*S,zh)*wa*g);h=ce(F(H[i]*S,zl)*wa*g)
    if h:C.append((f,p,l,h))
  cond.append(tuple(C))
 R=[];D=[]
 for i,(f,p) in enumerate(rawpos):
  l,h=scale(L[i],H[i],wa*neutral)
  if h:R.append((f,p,l,h))
 for i,(f,j) in enumerate(segpos):
  l,h=scale(SL[i],SH[i],alpha*theta)
  if h:D.append((f,geom[f][j][0],l,h))
 def push(w,X):
  nonlocal serial
  n=len(w);z=sum(h for A in X[:2] for f,p,l,h in A)
  for C,(a,b,g,V,W) in zip(X[2:],active):
   for f,p,l,h in C:z+=ce(F(h*(V if n else W)[f][1][p+n],S))
  upper=F(z,S)+beta*hold*(1-hold)**n
  if upper<bl:return
  serial+=1;heapq.heappush(Q,(-float(upper),serial,w,X,upper))
 push(b'',(tuple(R),tuple(D),*cond))
 while Q:
  if time.monotonic()>deadline:complete=False;break
  _,_,w,X,upper=heapq.heappop(Q)
  if upper<bl:continue
  n=len(w);rate=hz.rate(w);aa=bb=0;children=defaultdict(lambda:tuple([] for _ in X));nodes+=1
  for k,A in enumerate(X):
   for f,p,l,h in A:
    q=p+n;vis+=1
    if k==1:
     r=F(1)if q in end[f] and end[f][q]==len(geom[f])-1 else hseg if q in end[f]else F(0);stop=r
    else:
     r=F(1)if q==len(prior[f])else rate
     stop=r if k==0 or active[k-2][1] in ports(prior[f],q)else F(0)
    a0,b0=scale(l,h,stop);aa+=a0;bb+=b0
    if r<1:
     assert q<len(prior[f]);x,y=scale(l,h,1-r)
     if y:children[prior[f][q]][k].append((f,p,x,y))
  lo=F(aa,S);hi=F(bb,S)+beta*hold*(1-hold)**n
  if best is None or lo>bl:
   if best is not None:other=max(other,best[1])
   best=(w,hi);bl=lo
  elif w!=best[0]:other=max(other,hi)
  for y,A in children.items():push(w+bytes((y,)),tuple(map(tuple,A)))
 if best is None:return None,F(0),F(1),False,nodes,vis,active
 remain=max((q[-1]for q in Q),default=F(0));cert=complete and bl>max(other,remain)
 return best[0],bl,max(other,remain),cert,nodes,vis,tuple((a,b,g)for a,b,g,V,W in active)
def main(sec):
 t=time.monotonic();I=fields();raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H0=raw.pop(0);S=1<<H0['bits'];alpha=F(*H0['alpha']);hold=F(*H0['hazard']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),hold);M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();hseg=F(r.uint(),r.uint());theta=F(r.uint(),r.uint());Sg=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));head=Sg.pop(0);Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A);P=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes());K,rows,panel=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes())
 q=Reader(Path('phase462_joint.cp.private.bin').read_bytes());assert q.raw(4)==b'RBC1';a,b=q.uint(),q.uint();g=F(q.uint(),q.uint())
 q=Reader(Path('phase466_direct.cp.private.bin').read_bytes());assert q.raw(4)==b'RQC1' and q.raw(1)==b'\0';a1,b1=q.uint(),q.uint();g1=F(q.uint(),q.uint());bank=((a,b,g*(1-g1)),(a1,b1,g1))
 from recovered_source_base import u
 from causal_native_package import blob
 from math import lcm,gcd
 vals=sorted((((0,0),1-sum(x[2] for x in bank)),*((((a,b),r) for a,b,r in bank))))
 T=lcm(*(r.denominator for _,r in vals));ticks=[int(r*T)for _,r in vals];v=gcd(*ticks);wire=b'RBC2'+u(len(vals))+b''.join(u(a)+u(b)+u(w//v) for ((a,b),r),w in zip(vals,ticks)if w);assert all(ticks);Path('phase467_joint_boundary_bank.cp.private.bin').write_bytes(wire)
 C=Counter();nodes=vis=0;deadline=t+sec
 for i,(f,row,srow) in enumerate(zip(I,raw,Sg)):
  if time.monotonic()>deadline:break
  prior=f[:-1];G=[segments(s,d)for s in prior];rpos,L,H=weight_boxes(prior,row['anchors'],M,S);spos,SL,SH=weight_boxes(tuple(bytes(n-1)for n in map(len,G)),srow['anchors'],P,S)
  pred,lower,upper,cert,x,y,actual_g=search_bank(prior,G,rpos,L,H,spos,SL,SH,S,hz,hseg,alpha,theta,hold,deadline,bank);nodes+=x;vis+=y
  if pred is None or time.monotonic()>deadline:break
  # Reference only now; existing complete exact source target ratio panel.
  w=f[-1];P0,P1,_,_,_=Y[-1][i];ridx={p:j for j,p in enumerate(rpos)};sidx={p:j for j,p in enumerate(spos)};r=F(0);k=F(0)
  for f0,p0 in row['hits']:r+=F(H[ridx[f0,p0]],S)*(1 if p0+len(w)==len(prior[f0])else hz.rate(w))
  for f0,p0 in srow['hits']:k+=F(SH[sidx[f0,p0]],S)*(1 if p0+srow['target_len']==srow['lengths'][f0]else hseg)
  oldU=(1-alpha)*P1+alpha*((1-theta)*hz.survival(w)*r+theta*(1-hseg)**srow['target_len']*k)
  geom,miss,hit=panel[i];U=oldU*(1+sum(r*F(hit.get((a,b),miss)[1],K)for a,b,r in actual_g))
  C['complete_frames']+=1;C['unique_full_MAP_certified']+=cert;C['certified_reference_exact']+=cert and pred==w;C['certified_reference_different']+=cert and pred!=w;C['reference_not_MAP_any_competitor']+=pred!=w and lower>U;C['raw_candidate_equal_reference']+=pred==w;C['fallback_rows']+=len(bank)-len(actual_g);C['generated_candidate_bytes']+=len(pred)
  if C['complete_frames']%100==0:print(dict(C),round(time.monotonic()-t,2),flush=True)
 O=dict(scope='actual TRAIN free full raw/segment/conditional joint-boundary MAP, no target during candidate search, exact directed whole-model reserve upper; first raw reference not official EM/F1 or independent quality',counts=dict(C),prefix_nodes=nodes,physical_position_visits=vis,full_cp_bytes=len(wire),full_fee_bits=8*len(blob(wire)),complete=C['complete_frames']==len(I),seconds=time.monotonic()-t)
 Path('phase467_joint_boundary_bank_map.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main(float(sys.argv[1]))
