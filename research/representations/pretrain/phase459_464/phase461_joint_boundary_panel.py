"""Actual causal raw joint endpoint operation panel.
Native raw cut observer: left/right adjacent byte or pair (BOS/EOS sentinel),
including the unconstrained wildcard. Complete positive target-witnessed
conjunctions across BOTH start/end; no semantic labels or answer offsets.
For each joint row, conditional raw donor on its actual start/end predicate
under current full proper raw law, fallback old if impossible. Full
normalizer via positive forward flow, never enumerate Cartesian spans.
Detached control for later query-conditioned transfer grammar.
"""
from phase455_shared_latent_span import fields,weight_boxes,segments,Hazard,Overlay,SegmentOverlay,Reader,F
from pathlib import Path
from collections import defaultdict,Counter
from itertools import product
import pickle,json,time,sys,resource
def fl(q):return q.numerator//q.denominator
def ce(q):return -((-q.numerator)//q.denominator)
# Canonical physical cut observer: no fitted raw identity/position.
# Codes: 0 unconstrained; 1..257 left; 258..514 right; 515... pair.
def ports(s,j):
 a=s[j-1] if j else 256;b=s[j] if j<len(s) else 256
 return (0,1+a,258+b,515+a*257+b)
def main():
 t=time.monotonic();I=fields()
 raw=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=raw.pop(0);S=1<<H['bits'];alpha=F(*H['alpha']);hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));assert hz.depth<=1 and hz.rate(b'')==0 and all(0<v<1 for v in hz.rows.values())
 p=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert p.raw(4)==b'RSB1';d=p.uint();hs=F(p.uint(),p.uint());th=F(p.uint(),p.uint());wa=alpha*(1-th)
 r0=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());assert any(c.kind==2 and c.offset!=0 and w>0 for c,w in r0.row);r1=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes())
 R=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R.pop(0)
 Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 # Observed source targets provide only actual inverse raw hit positions,
 # not dataset annotated start or any target-conditioned inference.
 C=Counter();rows=set();panel=[];K=1<<40
 for i,(f,row,srow) in enumerate(zip(I,raw,R)):
  prior=f[:-1];w=f[-1];G=[segments(s,d)for s in prior]
  rp,L,U=weight_boxes(prior,row['anchors'],r0,S);assert min(L)>0;idx={p:j for j,p in enumerate(rp)}
  target=defaultdict(lambda:[F(0),F(0)]);raw0=raw1=F(0)
  survival=hz.survival(w);rate=hz.rate(w)
  for k,j in row['hits']:
   e=j+len(w);v=survival*(1 if e==len(prior[k])else rate);lo=F(L[idx[k,j]],S)*v;hi=F(U[idx[k,j]],S)*v
   raw0+=lo;raw1+=hi
   for a,b in product(ports(prior[k],j),ports(prior[k],e)):
    target[a,b][0]+=lo;target[a,b][1]+=hi
  assert len(target)>0
  rows.update(target)
  # Fixed existing old/fragment branch absolute target score.
  sp,SL,SH=weight_boxes(tuple(bytes(len(g)-1)for g in G),srow['anchors'],r1,S);si={p:j for j,p in enumerate(sp)};sl=sh=F(0)
  for k,j in srow['hits']:
   n=srow['target_len'];v=(1-hs)**n*(1 if j+n==srow['lengths'][k]else hs)
   sl+=F(SL[si[k,j]],S)*v;sh+=F(SH[si[k,j]],S)*v
  B0=(1-alpha)*Y[-1][i][0]+alpha*th*sl+wa*raw0;B1=(1-alpha)*Y[-1][i][1]+alpha*th*sh+wa*raw1;assert 0<B0<=B1
  # Actual presence of each predicate on causal earlier fields: full
  # positive span support iff some start<end or terminal empty at same cut.
  geom=[];den=defaultdict(lambda:[0,0]);bys=defaultdict(set)
  for a,b in target:bys[a].add(b)
  for k,s in enumerate(prior):
   O=[ports(s,j) for j in range(len(s)+1)];first={};last={}
   for j,g in enumerate(O):
    for a in g:first.setdefault(a,j);last[a]=j
   geom.append((first,last,set(O[-1])))
   # Compute only target-supported normalizers. Every missed target row
   # has zero hit mass if active, so only physical support truth is needed.
   # Each start-filtered positive scan accumulates all requested end observers.
   for a,E in bys.items():
    if a not in first:continue
    lo=hi=0
    for j,g in enumerate(O):
     z=idx[k,j];al=L[z] if a in g else 0;ah=U[z] if a in g else 0
     if j==len(s):el=lo+al;eh=hi+ah
     else:
      q=hz.rate(s[j-1:j]) if j else hz.default
      qn,qd=q.numerator,q.denominator
      el=lo*qn//qd;eh=(hi*qn+qd-1)//qd
      lo=lo*(qd-qn)//qd+al;hi=(hi*(qd-qn)+qd-1)//qd+ah
     for b in g:
      if b in E:den[a,b][0]+=el;den[a,b][1]+=eh
    C['scan_positions']+=len(O)
  contrast={}
  def box(dlo,dhi):return fl(K*min(dlo/B0,dlo/B1)),ce(K*max(dhi/B0,dhi/B1))
  old=box(-wa*raw1,-wa*raw0)
  for a,bb in bys.items():
   for b in bb:
    dl,dh=den[a,b];yl,yh=target[a,b]
    assert dh>0 and 0<=yl<=yh
    # Positive actual conditional donor, directed source probability.
    v0=yl*S/dh;v1=min(F(1),yh*S/dl) if dl else F(1)
    contrast[a,b]=box(wa*(v0-raw1),wa*(v1-raw0))
  # Neutral wildcard/wildcard must be EXACT identity (within boxes).
  assert contrast[0,0][0]<=0<=contrast[0,0][1]
  panel.append((geom,old,contrast))
  C['frames']+=1;C['target_pair_rows']+=len(contrast)
  if C['frames']%100==0:print(dict(C),'distinct',len(rows),'seconds',round(time.monotonic()-t,2),flush=True)
 Path('phase461_joint_boundary_panel.private.bin').write_bytes(pickle.dumps((K,tuple(sorted(rows)),panel)))
 R=dict(scope='actual source/baseline normalized raw cut observer panel, variable raw start/end no fixed delimiter; all positive target-witnessed conjunctive rows; complete active miss semantics; no target annotation or heldout',counts=dict(C),candidate_rows=len(rows),seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
 Path('phase461_joint_boundary_panel.json').write_text(json.dumps(R,indent=2));print(json.dumps(R))
if __name__=='__main__':main()
