"""Exact directed nested accepted odds TRAIN group mass/neutral mean grids.
One immutable original R32 source, decoded compiled BOP×ROP rate products,
no old observer or test. Dense grids are private reusable derived state."""
import argparse,json,math,resource,hashlib,mmap,os,ctypes as C
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from array import array
from contextlib import ExitStack
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from broad_mass_packet import MassPacket
from broad_public_odds_pair import PairLeafModel
from remote_odds_model import RemoteOdds
from remote_odds_native import rate_bank,bank
from public_odds_native import rate_shape,Rate
from latent_role_program import Limits
from predictive_state_operations import Work
from pst_structured_memory_fit import Physical
from sqa_native import borrowed
T0=perf_counter()
class Stats(C.Structure):
 _fields_=[(k,C.c_uint64)for k in ('rows','docs','bop_active','rop_active','product_active','forced','mean_wide','q_wide')]+[('seconds',C.c_double)]
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','partition','mass','tape','proposal','score','bop-report','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--q-grid',action='store_true');a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();J=json.loads(Path(a.score).with_suffix('.json').read_text());M=RemoteOdds.read(cp);B=PairLeafModel.read(M.old);R=J['result'];w=R['native']['id_width'];q=J['rate_ids'];N=len(raw);bits=J['bits']
 if J['source']!=I or J['old_dgr_sha256']!=sha(old)or J['cp_sha256']!=sha(cp)or J['cp_bytes']!=len(cp)or not R['complete']or q['bytes']!=w*N or w not in(1,2,4)or B.old!=old or B.mask!=M.mask:raise ValueError('actual same accepted nested source')
 K=json.loads(Path(a.bop_report).read_text())
 if K['source']!=I or K['cp_sha256']!=sha(M.old):raise ValueError('actual same accepted BOP report')
 W=Work(math.inf,math.inf,a.seconds);P=Physical(a.as_limit,'as');L=Limits(a.as_limit,N+1,N+1,a.as_limit//8,8*a.as_limit,W)
 A=B.compiled_pairs();oldrates=bank(r for p0 in A for r in p0);newrates=rate_bank(M);products=bank(r*s for r in oldrates for s in newrates)
 oi={v:i for i,v in enumerate(oldrates)};pi={v:i for i,v in enumerate(products)}
 oldmap=array('I',(oi[v]for p0 in A for v in p0));pm=array('I',(pi[r*s]for r in oldrates for s in newrates));rates=rate_shape((products,),len(products),L,T0+a.seconds)
 f=C.CDLL(a.lib).nested_odds_grid;f.restype=C.c_int;U=C.c_uint64;Z=C.c_void_p;I0=C.c_uint
 f.argtypes=[Z,Z,Z,U,Z,U,Z,Z,U,U,U,Z,I0,U,Z,C.POINTER(Rate),U,I0,Z,Z,C.c_double,C.POINTER(Stats)]
 P.admit(16*N*(1+int(a.q_grid)));means=np.empty((N,2),dtype='<i8');qq=np.empty((N,2),dtype='<i8')if a.q_grid else None;stats=Stats()
 with MassPacket(a.mass,a.partition,old,raw,O)as G,FrozenPublicTape(a.tape,old,raw,O,W)as T,open(str(a.score)+'.ids.private.bin','rb')as f0:
  if M.mask!=G.mask or T.base!=M.base.cp or os.fstat(f0.fileno()).st_size!=q['bytes']or hashlib.file_digest(f0,'sha256').hexdigest()!=q['sha256']:raise ValueError('actual same immutable source packets')
  with mmap.mmap(f0.fileno(),0,access=mmap.ACCESS_READ)as ids:
   with ExitStack()as S:
    mass=G.masses;S.callback(mass.release);leaf=memoryview(T.leaf).cast('B').toreadonly();S.callback(leaf.release);p0=memoryview(ids).toreadonly();S.callback(p0.release)
    off=array('Q',O);mask=G.mask_bytes
    def ptr(v):return S.enter_context(borrowed(v,len(v)*getattr(v,'itemsize',1)))
    t=perf_counter();rc=f(ptr(raw),ptr(leaf),ptr(mass),N,ptr(off),len(O)-1,ptr(mask),ptr(oldmap),len(A),B.warmup,len(oldrates),ptr(p0),w,len(newrates),ptr(pm),rates,len(products),bits,None if qq is None else qq.ctypes.data,means.ctypes.data,a.seconds-(perf_counter()-T0),C.byref(stats));elapsed=perf_counter()-t
 if rc or stats.rows!=N or stats.docs!=len(O)-1 or stats.rop_active!=R['native']['active']:raise ValueError(('actual complete nested directed grid',rc))
 if not R['native']['old_corrected']<=stats.bop_active<=K['calls']:raise ValueError('actual same BOP active source')
 if all(all(r!=1 for r in p0)for p0 in B.pairs)and stats.bop_active!=K['calls']:raise ValueError('actual full decoded BOP nonneutral parity')
 h=atomic_bytes(str(a.out)+'.means.private.bin',memoryview(means).cast('B'));g=None if qq is None else atomic_bytes(str(a.out)+'.q.private.bin',memoryview(qq).cast('B'))
 ret=dict(source=I,old_dgr_sha256=sha(old),corrected_rop_sha256=sha(cp),bits=bits,complete=True,prior_rate_ids_sha256=q['sha256'],mean_packet=h,q_packet=g,products=len(products),statistics={k:getattr(stats,k)for k,_ in Stats._fields_},native_seconds=elapsed,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual decoded BOP×ROP products and immutable source mass, exact outward q and neutral mean grid, no old observer, TRAIN only')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k not in('prior_rate_ids_sha256','mean_packet','q_packet')},sort_keys=True),flush=True)
if __name__=='__main__':main()
