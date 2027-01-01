"""Actual raw source projection for positive paired query-event binding.
Anchor weights are unconditional causal QFC1 copy-origin submass, using
actual observed query events and matching context nonempty fragment raw
starts. No annotated answer_start, raw prediction or heldout.
All source target hit rows and other branch/full direct baseline boxes.
"""
from phase455_shared_latent_span import fields,weight_boxes,segments,Hazard,Overlay,SegmentOverlay,Reader,F
from phase461_joint_boundary_panel import fl,ce
from phase462_joint_boundary_fit import active
from pathlib import Path
import pickle,json,time,sys,resource
from collections import Counter
def main():
 t=time.monotonic();I=fields();ev=pickle.loads(Path('phase449_fragment_origin.private.bin').read_bytes())
 p=Reader(Path('phase449_fragment_query_origin.cp.private.bin').read_bytes());assert p.raw(4)==b'QFC1';lam=F(p.uint(),p.uint())
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=raw.pop(0);S=1<<H['bits'];alpha=F(*H['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));assert hz.depth<=1 and hz.rate(b'')==0
 p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint();hs=F(p.uint(),p.uint());th=F(p.uint(),p.uint());wa=alpha*(1-th)
 r0=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());r1=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes())
 R=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R.pop(0)
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 K,rows,P=pickle.loads(Path('phase461_joint_boundary_panel.private.bin').read_bytes())
 q=Reader(Path('phase467_joint_boundary_bank.cp.private.bin').read_bytes());assert q.raw(4)==b'RBC2';bank=[(q.uint(),q.uint(),q.uint())for _ in range(q.uint())];T=sum(w for a,b,w in bank);assert q.i==len(q.z)
 C=Counter();out=[]
 for i,(f,row,srow,Z) in enumerate(zip(I,raw,R,ev)):
  prior=f[:-1];w=f[-1];G=[segments(s,d)for s in prior];s=prior[0];N=len(s)
  rp,L,U=weight_boxes(prior,row['anchors'],r0,S);idx={p:j for j,p in enumerate(rp)}
  raw0=raw1=F(0);hits=[];surv=hz.survival(w);rate=hz.rate(w)
  for k,j in row['hits']:
   e=j+len(w);v=surv*(1 if e==len(prior[k])else rate);l=F(L[idx[k,j]],S)*v;h=F(U[idx[k,j]],S)*v;raw0+=l;raw1+=h
   if k==0:hits.append((j,e,fl(l*S),ce(h*S)))
  sp,SL,SH=weight_boxes(tuple(bytes(len(g)-1)for g in G),srow['anchors'],r1,S);si={p:j for j,p in enumerate(sp)};sl=sh=F(0)
  for k,j in srow['hits']:
   n=srow['target_len'];v=(1-hs)**n*(1 if j+n==srow['lengths'][k]else hs)
   sl+=F(SL[si[k,j]],S)*v;sh+=F(SH[si[k,j]],S)*v
  fixed0=(1-alpha)*Y[-1][i][0]+alpha*th*sl;fixed1=(1-alpha)*Y[-1][i][1]+alpha*th*sh
  B0=fixed0+wa*raw0;B1=fixed1+wa*raw1
  geom,miss,D=P[i];dl=dh=F(0)
  for a,b,wgt in bank:
   if a==b==0:continue
   x,y=D.get((a,b),miss if active(geom,a,b)else(0,0))
   dl+=F(wgt*x,K*T);dh+=F(wgt*y,K*T)
  Bc=(B0*(1+dl),B1*(1+dh));assert 0<Bc[0]<=Bc[1]
  # Keep actual event IDs/order even those with zero copy mass.
  anchor=[];nt=len(Z)
  for j,(B,D,ids,NN,y) in enumerate(Z):
   assert NN==len(G[0]) and D==F(len(ids),NN)
   if not ids:continue
   m=lam/(NN*((1-lam)*B+lam*D))
   l,h=fl(m*S),ce(m*S)
   for k in ids:anchor.append((G[0][k][0],j,l,h))
  # State uses actual context source positions, no raw source bytes copied.
  starts=tuple((L[idx[0,j]],U[idx[0,j]])for j in range(N+1))
  hazards=tuple(hz.rate(s[j-1:j])if j else hz.default for j in range(N))
  out.append(dict(length=N,events=nt,anchors=tuple(sorted(anchor)),starts=starts,hazards=hazards,hits=tuple(hits),fixed=(fixed0,fixed1),raw=(raw0,raw1),direct=Bc,raw_weight=wa))
  C['frames']+=1;C['context_positions']+=N+1;C['query_events']+=nt;C['physical_anchor_events']+=len(anchor);C['context_target_hits']+=len(hits)
 Path('phase468_ordered_anchor_packet.private.bin').write_bytes(pickle.dumps((S,out)))
 O=dict(scope='actual source raw context-only paired binding input projection, all observed event IDs and causal QFC submass, actual earlier raw hit masses; strongest direct RBC2 comparison. No target metadata or heldout.',counts=dict(C),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase468_ordered_anchor_packet.json').write_text(json.dumps(O,indent=2));print(json.dumps(O))
if __name__=='__main__':main()
