"""Exact sparse corrected mass q' grid under verified BOP; same active
positions and original R32 mass, no re-observation. Private overlay only."""
import argparse,hashlib,json,math,resource,struct,mmap,os
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from broad_mass_packet import MassPacket
from phase134_public_tape import FrozenPublicTape
from broad_public_odds_pair import PairLeafModel
from predictive_state_operations import Work
from phase139_corrected_broad_means import dy
T0=perf_counter();R=struct.Struct('<QqQq');V=struct.Struct('<Qqq')
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','corrected','control','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);a=p.parse_args()
 resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit));raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();B=Path(str(a.control)+'.proposal.private.bin').read_bytes();J=json.loads(Path(a.corrected).with_suffix('.json').read_text());K=json.loads(Path(a.control).with_suffix('.json').read_text());W=Work(math.inf,math.inf,a.seconds)
 if not J['complete']or J['source']!=I or K['source']!=I or J['old_dgr_sha256']!=sha(old)or J['corrected_bop_sha256']!=sha(B)or K['cp_sha256']!=sha(B):raise ValueError('actual same BOP/source')
 model=PairLeafModel.read(B);pairs=model.compiled_pairs();bits=J['bits'];S=1<<bits;n=J['active_corrected_rows'];out=bytearray()
 with MassPacket(a.mass,a.partition,old,raw,O)as M,FrozenPublicTape(a.tape,old,raw,O,W)as T:
  if M.mask!=model.mask or sha(M.mask_bytes)!=J['partition_sha256'] or model.old!=old or model.base.cp!=T.base or model.warmup!=2:raise ValueError('actual same source mass channel')
  with open(str(a.corrected)+'.overlay.private.bin','rb')as f:
   if os.fstat(f.fileno()).st_size!=24*n or hashlib.file_digest(f,'sha256').hexdigest()!=J['overlay']['sha256']:raise ValueError('actual same prior corrected µ overlay')
   with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)as h:
    L=np.frombuffer(T.leaf,dtype='<u4');M0=M.masses;d=0;last=-1
    for i,_,_ in V.iter_unpack(h):
     if i<=last or i>=len(raw):raise ValueError('actual sorted corrected support')
     last=i
     while i>=O[d+1]:d+=1
     if i<O[d]+2:raise ValueError('actual warmup selection')
     r=pairs[int(L[i])][(M.mask>>raw[i-1])&1];m,e,u,w=R.unpack_from(M0,32*i)
     def f(q):return r*q/(1-q+r*q)
     lo,hi=f(dy(m,e)),f(dy(u,w))
     if not 0<=lo<=hi<=1:raise ValueError('actual directed positive group mass')
     out+=V.pack(i,(lo.numerator*S)//lo.denominator,-(-hi.numerator*S//hi.denominator));W.charge(1,n,'actual sparse corrected q grid')
    del L;M0.release()
 if len(out)!=24*n or n!=K['calls']:raise ValueError('actual same support')
 q=atomic_bytes(str(a.out)+'.q.private.bin',out);z=dict(source=I,old_sha256=sha(old),corrected_bop_sha256=sha(B),means_overlay_sha256=J['overlay']['sha256'],mass_sha256=M.receipt['mass']['sha256'],partition_sha256=J['partition_sha256'],bits=bits,rows=n,complete=True,q=q,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='exact directed same-support corrected BOP group-mass q grid, no old observer')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(z,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in z.items()if k!='q'}),flush=True)
if __name__=='__main__':main()
