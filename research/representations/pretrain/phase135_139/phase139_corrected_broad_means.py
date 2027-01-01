"""Exact sparse source broad observation correction under verified BOP1.
No old DGR requery, no dense corrected grid copy. Update only actual
publicly active odds rows and affected adjacent source counts.
"""
import argparse,json,resource,mmap,os,hashlib,struct
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from broad_public_odds_pair import PairLeafModel,Z
from predictive_state_operations import Work
import math
T0=perf_counter();R=struct.Struct('<QqQq');V=struct.Struct('<Qqq')
def dy(m,e):return F(m<<e)if e>=0 else F(m,1<<-e)
def grid(q,r,inside,S):
 a,b=q
 def tilt(x):return r*x/(1-x+r*x)
 x,y=tilt(a),tilt(b)
 if not 0<=x<=y<=1:raise ValueError('actual positive corrected group mass')
 def f(t):return F(1)if t<=F(1,2)else(1-t)/t
 if inside:l,h=f(y),f(x)
 else:l,h=-f(1-y),-f(1-x)
 return l.numerator*S//l.denominator,-(-h.numerator*S//h.denominator)
def cells(p,v,S):
 a,b=p;c,d=v;L=[];H=[]
 for x,y in ((S+a,S+b),(S-b,S-a)):
  for z,w in ((S+c,S+d),(S-d,S-c)):
   L.append(x*z);H.append(y*w)
 A=(a*c,a*d,b*c,b*d)
 return L,H,min(A),max(A)
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','means','control','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();W=Work(math.inf,math.inf,a.seconds);J=json.loads(Path(a.means).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());cp=Path(str(a.control)+'.proposal.private.bin').read_bytes();N=len(raw);out=Path(a.out)
 if not J['complete'] or J['source']!=I or K['source']!=I or J['old_sha256']!=sha(old)or K['old_sha256']!=sha(old)or K['cp_sha256']!=sha(cp)or K['cp_bytes']!=len(cp):raise ValueError('actual verified corrected old/source identity')
 model=PairLeafModel.read(cp);bits=J['bits'];S=1<<bits
 if model.old!=old or model.warmup!=2:raise ValueError('actual same verified warmup/old')
 with MassPacket(a.mass,a.partition,old,raw,O)as M:
  with FrozenPublicTape(a.tape,old,raw,O,W)as T:
   if M.mask!=model.mask or model.base.cp!=T.base or J['partition_sha256']!=sha(M.mask_bytes) or J['mass_sha256']!=M.receipt['mass']['sha256']:raise ValueError('actual same corrected broad channel')
   table=model.compiled_pairs();active=np.asarray([q!=Z for q in table],bool);leaf=np.frombuffer(T.leaf,dtype='<u4');Y=np.frombuffer(raw,dtype=np.uint8);label=np.asarray([(M.mask>>i)&1 for i in range(256)],np.uint8);V0=M.masses
   A={};changed=set();t=perf_counter()
   for a0,b in zip(O,O[1:]):
    for i0 in np.flatnonzero(active[leaf[a0+2:b]])+a0+2:
     i=int(i0);r=table[int(leaf[i])][int(label[Y[i-1]])];m,e,n,f=R.unpack_from(V0,32*i);q=(dy(m,e),dy(n,f));A[i]=grid(q,r,bool(label[Y[i]]),S);changed.add(i)
     if i+1<b:changed.add(i+1)
     W.charge(1,len(A)+len(changed),'actual sparse public odds corrected broad mean')
   if len(A)!=K['calls']:raise ValueError('actual same active source control count')
   prep=perf_counter()-t;V0.release();del leaf,Y
   with Path(str(a.means)+'.means.private.bin').open('rb')as f:
    if os.fstat(f.fileno()).st_size!=16*N or hashlib.file_digest(f,'sha256').hexdigest()!=J['mean_packet']['sha256']:raise ValueError('actual same immutable old broad means')
    with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as m:
     X=np.frombuffer(m,dtype='<i8').reshape(N,2);C0=J['row_counts'];L=C0['celllo'][:];H=C0['cellhi'][:];M0,M1=C0['mu_sum_ticks'];P0,P1=C0['pair_sum_ticks'];forced=J['profile']['forced']
     def oldm(i):return tuple(map(int,X[i]))
     def newm(i):return A[i]if i in A else oldm(i)
     for i,v in A.items():
      a1,b1=oldm(i);M0+=v[0]-a1;M1+=v[1]-b1;forced+=int(v[0]==v[1] and abs(v[0])==S)-int(a1==b1 and abs(a1)==S)
     for i in changed:
      a1,b1,u,v=cells(oldm(i-1),oldm(i),S);a2,b2,x,y=cells(newm(i-1),newm(i),S)
      for j in range(4):L[j]+=a2[j]-a1[j];H[j]+=b2[j]-b1[j]
      P0+=x-u;P1+=y-v;W.charge(1,len(A)+len(changed),'actual affected adjacent source count correction')
     del X
   q=atomic_bytes(str(out)+'.overlay.private.bin',b''.join(V.pack(i,*A[i])for i in sorted(A)))
 R0=dict(source=I,old_dgr_sha256=sha(old),corrected_bop_sha256=sha(cp),old_mean_sha256=J['mean_packet']['sha256'],partition_sha256=J['partition_sha256'],bits=bits,complete=True,active_corrected_rows=len(A),affected_transitions=len(changed),overlay=q,profile=dict(rows=N,forced=forced),row_counts=dict(calls=C0['calls'],roles=C0['roles'],docs=C0['docs'],celllo=L,cellhi=H,count_denominator=C0['count_denominator'],mu_sum_ticks=[M0,M1],pair_sum_ticks=[P0,P1]),sparse_transform_seconds=prep,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='exact directed corrected broad neutral means under actual verified BOP1 public old base, sparse overlay, only affected source transitions recomputed, no old observer')
 atomic_bytes(out.with_suffix('.json'),(json.dumps(R0,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in R0.items()if k not in('overlay','partition_sha256','old_mean_sha256')},sort_keys=True),flush=True)
if __name__=='__main__':main()
