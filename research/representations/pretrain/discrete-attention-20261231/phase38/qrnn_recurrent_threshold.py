"""Actual integer QRNN update-gate local proposal ledger and exact causal replay."""
import sys,time,struct,hashlib,json,collections
from pathlib import Path
import numpy as np
import qrnn as Q
def read():
 cp=Path(sys.argv[2]).read_bytes();raw=Path(sys.argv[3]).read_bytes();n=Q.Net(cp);x,y=Q.ids(raw,n.a);return cp,raw,n,x,y
def baseline(net,x,y):
 D=net.h;P=np.zeros((x.shape[1],D),np.int64);p=[];h=[];n=[];az=[];z=[];l=[];s=Q.Score()
 for xt,yt in zip(x,y):
  p.append(P.copy());az.append(net.af[0].run(P,xt).copy());H,lg,aux=net.step(P,xt,True)
  n.append(np.rint(aux[4]*(1<<Q.SH)).astype(np.int64));h.append(H.copy())
  Z,S=Q.partition(lg,yt);assert isinstance(Z,np.ndarray);z.append(Z)
  l.append(lg[np.arange(len(yt)),yt]-lg.min(axis=1));s.add(Z,S);P=H
 return tuple(np.array(a) for a in (p,h,n,az,z,l))+(s,)
def export():
 t=time.perf_counter();cp,raw,net,x,y=read();P,H,N,A,Z,L,S=baseline(net,x,y)
 em,se=net.q[0];w,sw=net.q[3];b,sb=net.q[6];o,so=net.q[9];ob,sob=net.q[10];D=net.h;K=net.K
 assert em.shape==(K+1,D) and w.shape==(D,D)
 assert all(np.max(np.abs(a))<=7 for a in (P,H,N,em,w,b,o,ob))
 za=net.af[0].S;assert za==max(se,sw+Q.SH,sb)
 def i(a):return a.astype('i1').tobytes()
 out=Path(sys.argv[4]);out.write_bytes(struct.pack('<4sIIIiiiiiiii',b'QRE1',len(raw),D,K,se,sw,sb,so,sob,Q.SH,Q.SG,za)+i(em)+i(w)+i(b)+i(o)+i(ob)+i(P)+i(H)+i(N)+A.astype('<i8').tobytes()+x.astype('<u2').tobytes()+y.astype('<u2').tobytes())
 print(json.dumps(dict(rows=len(raw),D=D,K=K,bytes=out.stat().st_size,baseline_loss=S.bits(),cp_sha=hashlib.sha256(cp).hexdigest(),raw_sha=hashlib.sha256(raw).hexdigest(),seconds=time.perf_counter()-t)))
def replay():
 t=time.perf_counter();cp,raw,net,x,y=read();P,H,N,A,Z,L,S=baseline(net,x,y);base_sec=time.perf_counter()-t
 r=json.loads(Path(sys.argv[4]).read_text());tensor,i,j=r['tensor'],r['i'],r['j'];assert tensor in [0,3,6];orig=net.q[tensor][0]
 old=int(orig[i,j]if tensor!=6 else orig[j]);sc=net.q[tensor][1];old_scale=sc+(Q.SH if tensor==3 else 0);Saz=net.af[0].S;assert Saz>=old_scale
 coefficient=((x==i) if tensor==0 else P[:,:,i]if tensor==3 else np.ones(x.shape,np.int64)).astype(np.int64)*(1<<(Saz-old_scale))
 print(json.dumps(dict(type='BASE',tensor=tensor,i=i,j=j,old=old,base_bits=S.bits(),baseline_seconds=base_sec)),flush=True)
 best=S;bestcp=None;bestv=old;out=[]
 for v in range(-7,8):
  if v==old:continue
  ts=time.perf_counter();a=[(a.copy(),s)for a,s in net.q]
  if tensor!=6:a[tensor][0][i,j]=v
  else:a[tensor][0][j]=v
  newcp=Q.pack(net.a,net.h,a);assert len(newcp)==len(cp);q=Q.Net(newcp)
  # Local edit exact on baseline pre-state (all occurrences; gate affects only one H_i).
  Az=A[:,:,j]+coefficient*(v-old);u=Q.gate(Az,Saz)
  Hnew=Q.round_scale((Q.DG-u)*P[:,:,j]+u*N[:,:,j],Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
  marks=Hnew!=H[:,:,j];state=P[0].copy();prev=np.zeros(x.shape[1],bool);counts=collections.Counter(S.Z);target=S.S;active=0;divs=0;rejoin=0
  for k,(xt,yt) in enumerate(zip(x,y)):
   assert np.array_equal(state[~prev],P[k][~prev])
   use=prev|marks[k];idx=np.flatnonzero(use);active+=len(idx)
   nxt=H[k].copy();is_diff=np.zeros_like(prev)
   if len(idx):
    ns,lg,_=q.step(state[idx],xt[idx],False);nxt[idx]=ns;rz,rr=Q.partition(lg,yt[idx])
    assert isinstance(rz,np.ndarray);rr0=int(L[k,idx].sum());counts.subtract(map(int,Z[k,idx]));counts.update(map(int,rz));target+=int(rr)-rr0
    is_diff[idx]=np.any(ns!=H[k,idx],axis=1);divs+=int(is_diff.sum());rejoin+=int((prev&~is_diff).sum())
    # For same-prestate starts, local one-coordinate prediction must be exact.
    st=~prev[idx]
    assert np.array_equal(ns[st,j],Hnew[k,idx[st]]) and np.array_equal(np.delete(ns[st],j,axis=1),np.delete(H[k,idx[st]],j,axis=1))
   state=nxt;prev=is_diff
  sc1=Q.Score();sc1.N=S.N;sc1.S=target;sc1.Z=+counts;assert all(z>=0 for z in counts.values());assert min(sc1.Z.values())>0 and sum(sc1.Z.values())==S.N
  gain=S.bits()-sc1.bits();sign=Q.cmp(sc1,S);vs=Q.cmp(sc1,best)if sign>0 else -1
  if vs>0:best=sc1;bestcp=newcp;bestv=v
  d=dict(type='CANDIDATE',v=v,marked=int(marks.sum()),active_rows=active,skipped_rows=S.N-active,diverged_rows=divs,rejoins=rejoin,gain_bits=gain,exact_vs_old=sign,exact_vs_best=vs,seconds=time.perf_counter()-ts);out.append(d);print(json.dumps(d),flush=True)
 passed=False;direct_sec=None
 if bestcp is not None:
  ts=time.perf_counter();direct=Q.fullscore(Q.Net(bestcp),x,y);assert direct.Z==best.Z and direct.S==best.S and Q.cmp(direct,S)>0;direct_sec=time.perf_counter()-ts;passed=True;Path(sys.argv[5]).write_bytes(bestcp)
 print(json.dumps(dict(type='RESULT',accepted=bestcp is not None,best_v=bestv,gain_bits=S.bits()-best.bits(),wire=len(cp),full_direct_exact_parity=passed,direct_seconds=direct_sec,complete_seconds=time.perf_counter()-t,exact_counts=dict(Q.COUNTS),cp_sha=hashlib.sha256(bestcp).hexdigest()if bestcp else None)),flush=True)
if __name__=='__main__':(export if sys.argv[1]=='export'else replay)()
