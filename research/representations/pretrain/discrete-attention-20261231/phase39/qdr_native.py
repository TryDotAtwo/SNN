"""Portable 4-bit two-gate causal network; identity reset has no stored weights.
Native discrete training uses no gradients/master weights."""
import sys,struct,time,hashlib,json,collections
from pathlib import Path
import numpy as np
import qrnn as Q
ACTIVE=[0,2,3,5,6,8,9,10]
def wire(a,h):
 K=len(a)+int(len(a)<256);sh=Q.shapes(K,h)
 return 4+2+len(a)+2+3+sum(2+(int(np.prod(sh[i]))+1)//2 for i in ACTIVE)
def pack(a,h,qs):
 out=bytearray(b'QDR1')+struct.pack('<H',len(a))+bytes(a)+struct.pack('<HBBB',h,Q.WBITS,Q.HBITS,Q.SG+1)
 for i in ACTIVE:
  q,s=qs[i];f=(q.reshape(-1)&15).astype(np.uint8);out+=struct.pack('<h',s)
  if len(f)%2:f=np.pad(f,(0,1))
  out+=(f[0::2]|(f[1::2]<<4)).tobytes()
 assert len(out)==wire(a,h);return bytes(out)
def unpack(cp):
 assert cp[:4]==b'QDR1';n=struct.unpack_from('<H',cp,4)[0];a=list(cp[6:6+n]);h,wb,hb,gb=struct.unpack_from('<HBBB',cp,6+n);assert (wb,hb,gb)==(Q.WBITS,Q.HBITS,Q.SG+1)
 K=n+int(n<256);pos=11+n;z=Q.shapes(K,h);q=[]
 for i,v in enumerate(z):
  if i not in ACTIVE:
   q.append((np.full(v,2 if i==7 else 0,np.int64),0));continue
  s,=struct.unpack_from('<h',cp,pos);pos+=2;N=int(np.prod(v));b=(N+1)//2;k=np.frombuffer(cp,dtype=np.uint8,count=b,offset=pos);pos+=b
  t=np.empty(2*b,np.uint8);t[0::2]=k&15;t[1::2]=k>>4;x=t[:N].astype(np.int64);x=np.where(x>=8,x-16,x).reshape(v);assert np.all((-7<=x)&(x<=7));q.append((x,s))
 assert pos==len(cp);return a,h,q
class Net(Q.Net):
 def __init__(self,cp):
  a,h,q=unpack(cp);super().__init__(Q.pack(a,h,q));self.cp=cp
 def step(self,h,x,cache=False):
  az=self.af[0].run(h,x);u=Q.gate(az,self.af[0].S)
  an=self.af[2].run(h,x);n=Q.round_scale(an,self.af[2].S,Q.SH,-Q.QH,Q.QH)
  H=Q.round_scale((Q.DG-u)*h+u*n,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
  oo=self.out.run(H);lg=Q.round_scale(oo,self.out.S,0)
  if not cache:return H,lg,None
  aux=(u,n,az,an)
  return H,lg,aux
def base(net,x,y,mode):
 t=time.perf_counter();D=net.h;P=np.zeros((x.shape[1],D),np.int64);p=[];h=[];n=[];an=[];z=[];l=[];s=Q.Score()
 for xt,yt in zip(x,y):
  p.append(P.copy());H,lg,aux=net.step(P,xt,True);u,N,az,aa=aux
  n.append(N.copy()if mode=='z' else u.copy());an.append(az.copy()if mode=='z'else aa.copy());h.append(H.copy())
  Z,S=Q.partition(lg,yt);assert isinstance(Z,np.ndarray);z.append(Z);l.append(lg[np.arange(len(yt)),yt]-lg.min(axis=1));s.add(Z,S);P=H
 return tuple(np.array(a)for a in(p,h,n,an,z,l))+(s,time.perf_counter()-t,)
def init(raw,cap):
 a=sorted(set(raw));K=len(a)+int(len(a)<256);h=1
 while wire(a,h+1)<=cap:h+=1
 assert wire(a,h)<=cap
 q=[Q.qarray(p)for p in Q.init(K,h)];return pack(a,h,q)
def head_export(net,x,y,path):
 t=time.perf_counter();D=net.h;W,sw=net.q[-2];B,sb=net.q[-1];K=W.shape[1];h=np.zeros((x.shape[1],D),np.int64);pp=[]
 for xt in x:h,_,_=net.step(h,xt);pp.append(h.astype('i1'))
 H=np.concatenate(pp);Y=y.ravel().astype('<u2');Path(path).write_bytes(struct.pack('<4sIIIiii',b'QHE1',len(H),D,K,sw,sb,Q.SH)+W.astype('i1').tobytes()+B.astype('i1').tobytes()+H.tobytes()+Y.tobytes());return time.perf_counter()-t
def gate_export(net,x,y,path,mode,ledger):
 t=time.perf_counter();P,H,N,A,Z,L,S,bt=ledger;gate=0 if mode=='z'else 2
 em,se=net.q[gate];w,sw=net.q[gate+3];b,sb=net.q[gate+6];o,so=net.q[9];ob,sob=net.q[10];D=net.h;K=net.K;za=net.af[gate].S
 assert za>=max(se,sw+Q.SH,sb)
 def i(a):return a.astype('i1').tobytes()
 Path(path).write_bytes(struct.pack('<4sIIIiiiiiiii',b'QRE1'if mode=='z'else b'QNE1',x.size,D,K,se,sw,sb,so,sob,Q.SH,Q.SG,za)+i(em)+i(w)+i(b)+i(o)+i(ob)+i(P)+i(H)+i(N)+A.astype('<i8').tobytes()+x.astype('<u2').tobytes()+y.astype('<u2').tobytes());return time.perf_counter()-t
def editcp(net,edits):
 a=[(u.copy(),s)for u,s in net.q]
 for tensor,i,j,v in edits:
  assert tensor in ACTIVE and -7<=v<=7
  if a[tensor][0].ndim==2:a[tensor][0][i,j]=v
  else:a[tensor][0][j]=v
 return pack(net.a,net.h,a)
def coalesced(net,x,y,rank,ledger,mode):
 t=time.perf_counter();P,H,N,A,Z,L,S,_=ledger;tensor,i,j=rank['tensor'],rank['i'],rank['j'];g=0 if mode=='z'else 2;assert tensor in [g,g+3,g+6]
 orig=net.q[tensor][0];old=int(orig[i,j]if orig.ndim==2 else orig[j]);V=[v for v in range(-7,8)if v!=old];D=len(V);sa=net.af[g].S;weights=net.q;tix=tensor-g
 c0=1<<(sa-net.q[tensor][1]-(Q.SH if tix==3 else 0));coeff=((x==i)if tix==0 else P[:,:,i]if tix==3 else np.ones(x.shape,np.int64)).astype(np.int64)*c0
 es=weights[g][1];ws=weights[g+3][1]+Q.SH;bs=weights[g+6][1]
 E=weights[g][0][:,j]*(1<<(sa-es));W=weights[g+3][0][:,j]*(1<<(sa-ws));B=weights[g+6][0][j]*(1<<(sa-bs))
 def f(z):return Q.gate(z,sa)if mode=='z'else Q.round_scale(z,sa,Q.SH,-Q.QH,Q.QH)
 def trans(h,u,n):return Q.round_scale((Q.DG-u)*h+u*n,Q.SG+Q.SH,Q.SH,-Q.QH,Q.QH)
 def override(h,xx,v):
  az=net.af[0].run(h,xx);u=Q.gate(az,net.af[0].S);an=net.af[2].run(h,xx);n=Q.round_scale(an,net.af[2].S,Q.SH,-Q.QH,Q.QH)
  if mode=='z':u[:,j]=v
  else:n[:,j]=v
  H=trans(h,u,n);oo=net.out.run(H);lg=Q.round_scale(oo,net.out.S,0);return H,lg
 marks=[]
 for v in V:
  k=f(A[:,:,j]+coeff*(v-old));HH=trans(P[:,:,j],k,N[:,:,j])if mode=='z'else trans(P[:,:,j],N[:,:,j],k)
  marks.append(HH!=H[:,:,j])
 marks=np.array(marks);state=np.broadcast_to(P[0],(D,)+P[0].shape).copy();prev=np.zeros((D,x.shape[1]),bool)
 counts=[collections.Counter(S.Z)for _ in V];targets=[S.S]*D;active=unique=0
 for k,(xt,yt)in enumerate(zip(x,y)):
  cand,doc=np.nonzero(prev|marks[:,k]);active+=len(cand);nxt=np.broadcast_to(H[k],(D,)+H[k].shape).copy();dif=np.zeros_like(prev)
  if len(cand):
   h=state[cand,doc];xx=xt[doc];dd=np.asarray(V,dtype=np.int64)[cand]-old;az=h@W+E[xx]+B;coef=((xx==i)if tix==0 else h[:,i]if tix==3 else np.ones(len(h),np.int64)).astype(np.int64)*c0;v=f(az+coef*dd)
   key=np.ascontiguousarray(np.concatenate([h.astype('i1').view('u1'),xx.astype('<u2').view('u1').reshape(-1,2),v.astype('i1').view('u1')[:,None]],axis=1)).view('V'+str(h.shape[1]+3)).ravel()
   _,idx,inv=np.unique(key,return_index=True,return_inverse=True);unique+=len(idx)
   hh,lg=override(h[idx],xx[idx],v[idx]);nxt[cand,doc]=hh[inv];dif[cand,doc]=np.any(hh[inv]!=H[k,doc],axis=1)
   raw=lg[inv];rz,_=Q.partition(raw,yt[doc]);rr=raw[np.arange(len(doc)),yt[doc]]-raw.min(axis=1)
   for z in range(D):
    ii=cand==z
    if not np.any(ii):continue
    rows=doc[ii];counts[z].subtract(map(int,Z[k,rows]));counts[z].update(map(int,rz[ii]));targets[z]+=int(rr[ii].sum())-int(L[k,rows].sum())
  state=nxt;prev=dif
 best=S;bv=old; gains=[]
 for k,v in enumerate(V):
  assert all(z>=0 for z in counts[k].values());s=Q.Score();s.N=S.N;s.S=targets[k];s.Z=+counts[k];assert sum(s.Z.values())==S.N
  z=Q.cmp(s,best);gains.append([v,S.bits()-s.bits(),Q.cmp(s,S)])
  if z>0:bv=v;best=s
 cp=editcp(net,[(tensor,i,j,bv)]);assert len(cp)==len(net.cp)
 # Full independent whole-model verification before acceptance.
 check=Q.fullscore(Net(cp),x,y);assert check.Z==best.Z and check.S==best.S
 return cp,best,dict(tensor=tensor,i=i,j=j,best=bv,old=old,all_candidate_gains=gains,active=active,unique=unique,gain_bits=S.bits()-best.bits(),seconds=time.perf_counter()-t)
