"""Complete source-supported proper variable duration simplex with fixed actual
learned start law. Desired number of fragment ends is drawn by shared discrete
operation, truncated at physical end; existing geometric law is neutral column.
Target not used by execution; all witnessed duration columns generated from
source, absent lengths pointwise dominated by next witnessed length.
Exact positive source mixture score and global concavity upper, code-priced.
No query-relative endpoint claim or independent evaluation.
"""
from phase455_shared_latent_span import fields, weight_boxes,segments,Hazard,Overlay,SegmentOverlay,Reader,blob,u,F
from relative_pointer_matrix import Matrix,Column,Solver,NativeGradient
from relative_pointer_packet import Budget
from pathlib import Path
import pickle,json,time,resource,sys,math,numpy as np
def main(sec):
 t=time.monotonic();I=fields()
 P0=list(map(json.loads,Path('phase438_hazard_pointer.private.jsonl').read_text().splitlines()));H=P0.pop(0);S=1<<H['bits'];alpha=F(*H['alpha'])
 r=Reader(Path('phase445_natural_segment_birth.cp.private.bin').read_bytes());assert r.raw(4)==b'RSB1';d=r.uint();hs=F(r.uint(),r.uint());th=F(r.uint(),r.uint());wa=alpha*th
 M=Overlay.read(Path('phase440_joint.cp.private.bin').read_bytes());M2=SegmentOverlay.read(Path('phase447_joint.cp.private.bin').read_bytes())
 R0=list(map(json.loads,Path('phase446_segment_pointer.private.jsonl').read_text().splitlines()));R0.pop(0)
 hz=Hazard(Path('phase437_natural_joint_stop.cp.private.bin').read_bytes(),F(*H['hazard']));Y,A=pickle.loads(Path('phase430_natural_field_tape.private.bin').read_bytes());assert not any(A)
 K=tuple(sorted(set(x['target_len'] for x in R0 if x['hits'])));C=(Column(0,0),)+tuple(Column(1,k) for k in K)
 # reuse certified generic simplex scorer independent of direction semantics.
 B=Budget(sys.maxsize,int(next(x.split()[1]for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')))*1024//8,1<<20,sec)
 X=Matrix.__new__(Matrix);X.B=B;X.columns=C;X.bits=44;X.S=1<<X.bits;X.n=len(I);X.k=len(C);X.floors=[];X.valid=True;X.cells=2*X.n*X.k+X.n;B.take(X.cells)
 X.lo=np.zeros((X.n,X.k),dtype='<i8');X.hi=np.zeros_like(X.lo)
 hits=term=0
 for i,(f,raw,row) in enumerate(zip(I,P0,R0)):
  prior=f[:-1];w=f[-1];G=[segments(s,d)for s in prior]
  rp,Rlo,Rhi=weight_boxes(prior,raw['anchors'],M,S);ri={p:j for j,p in enumerate(rp)}
  sp,L,U=weight_boxes(tuple(bytes(len(g)-1)for g in G),row['anchors'],M2,S);si={p:j for j,p in enumerate(sp)}
  rl=rh=F(0)
  for j,p in raw['hits']:
   v=1 if p+len(w)==len(prior[j])else hz.rate(w);rl+=F(Rlo[ri[j,p]],S)*v;rh+=F(Rhi[ri[j,p]],S)*v
  pl,ph,_,_,_=Y[-1][i];fixed0=(1-alpha)*pl+alpha*(1-th)*hz.survival(w)*rl;fixed1=(1-alpha)*ph+alpha*(1-th)*hz.survival(w)*rh
  k=row['target_len'];al=ah=bl=bh=0
  for j,p in row['hits']:
   v=si[j,p];hits+=1
   if p+k==row['lengths'][j]:bl+=L[v];bh+=U[v];term+=1
   else:al+=L[v];ah+=U[v]
  survival=(1-hs)**k
  D0=survival*(hs*al+bl)/S;D1=survival*(hs*ah+bh)/S
  B0=fixed0+wa*D0;B1=fixed1+wa*D1;assert 0<B0<=B1
  X.floors.append(max(F(0),fixed0/B1))
  for j,c in enumerate(K,1):
   # exact duration donor, censored at physical end.
   v0=F((al if c==k else 0)+(bl if c>=k else 0),S);v1=F((ah if c==k else 0)+(bh if c>=k else 0),S)
   # correlated old/new start weights only relax, never overclaim.
   q=wa*(v0-D1);p=wa*(v1-D0);a=min(q/B0,q/B1);b=max(p/B0,p/B1)
   lo=max(-X.S,(a*X.S).numerator//(a*X.S).denominator);hi=-((-b*X.S).numerator//(-b*X.S).denominator)
   assert -(1<<63)<=lo<=hi<1<<63
   X.lo[i,j]=lo;X.hi[i,j]=hi
 print('duration menu',K,'hits',hits,'terminal',term,flush=True)
 def price(row):
  if row==((C[0],1),):return b'',0
  p=b'RDS1'+u(len(row))+b''.join(u(c.kind)+u(c.offset)+u(w)for c,w in row);return p,8*len(blob(p))
 def floor(c):return min((price(((x,1),))[1]for x in c if x.kind),default=0)
 with Solver(X,NativeGradient('./librelative_pointer_matrix.so'),tuple(range(X.k)),24,price,floor,floor(C),owner_certified=True)as solver:
  # One full convex face proposal is necessary after the single-column
  # neutral tangent is loose; use it to tighten global raw upper even if
  # code cost makes the dense point unprofitable.
  dense=solver.active(tuple(range(X.k)),((0,1),))
  rbest=max(solver.points.values(),key=lambda p:p.raw[0])
  solver.tangent(rbest)
  R=solver.run(initial=dense.row if dense is not None else ((0,1),));p=R['best'];G=1<<24
  o=dict(scope='complete actual witnessed deterministic fragment-duration columns plus old geometric law; fixed strongest actual learned start law, all-use source positive mixture, proper physical end censoring; no relational or heldout quality claim',frames=X.n,columns=X.k,actual_hits=hits,terminal_hits=term,selected=[dict(kind=C[k].kind,duration_additional_fragments=C[k].offset,ticket=w)for k,w in p.row],raw=[v/G for v in p.raw],paid=[v/G for v in p.paid],cp_bytes=len(p.cp),fee_bits=p.fee,all_rate_raw_upper=None if R['raw_upper'] is None else R['raw_upper']/G,rounds=R['rounds'],points=R['points'],reason=R['reason'],seconds=time.monotonic()-t,RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
  Path('phase459_segment_duration_simplex.json').write_text(json.dumps(o,indent=2));print(json.dumps(o))
  if p.paid[0]>0:Path('phase459_segment_duration_simplex.cp.private.bin').write_bytes(p.cp)
 X.close()
if __name__=='__main__':main(float(sys.argv[1]))
