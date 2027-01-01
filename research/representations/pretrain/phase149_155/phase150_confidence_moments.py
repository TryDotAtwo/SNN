"""Actual TRAIN data-derived scalar confidence cut offers and exact leaf
moments under frozen ROP. Starts with the minimal structural split;
next cut only if actual physical readout justifies continuation.
"""
import argparse,ctypes as C,json,math,resource,mmap,hashlib,os
from pathlib import Path
from time import perf_counter
from fractions import Fraction as F
from array import array
import numpy as np
from phase131_dgr_frozen_ledger import meta_source,atomic_bytes
from phase134_role_bound import sha
from phase134_public_tape import FrozenPublicTape
from remote_odds_model import RemoteOdds
from frozen_remote_provider import Provider
from predictive_state_operations import Work
from confidence_quantizer import ScalarClassifier,separator
from phase140_remote_ancestor import verify_map
T0=perf_counter()
class Cell(C.Structure):
 _fields_=[('n',C.c_uint64)]+[(k,C.c_int64)for k in ('dl','dh','vl','vh')]
class Split(C.Structure):
 _fields_=[('lo',C.c_uint64),('hi',C.c_uint64),('gain',C.c_double),('left',C.c_uint64),('right',C.c_uint64)]
class Stats(C.Structure):
 _fields_=[(k,C.c_uint64)for k in ('calls','present','missing','docs','atoms','components','cuts')]
def main():
 p=argparse.ArgumentParser()
 for k in ('raw','meta','base','tape','proposal','score','grid','provider','lib','out'):p.add_argument('--'+k,required=True)
 p.add_argument('--seconds',type=float,required=True);p.add_argument('--as-limit',type=int,required=True);p.add_argument('--cut-offers',type=int,required=True);a=p.parse_args();resource.setrlimit(resource.RLIMIT_AS,(a.as_limit,a.as_limit))
 raw,O,I=meta_source(a.raw,a.meta);old=Path(a.base).read_bytes();cp=Path(str(a.proposal)+'.proposal.private.bin').read_bytes();M=RemoteOdds.read(cp);J=json.loads(Path(a.grid).with_suffix('.json').read_text());K=json.loads(Path(a.score).with_suffix('.json').read_text());N=len(raw);bits=J['bits'];S=1<<bits
 if not J['complete']or J['source']!=I or K['source']!=I or J['corrected_rop_sha256']!=sha(cp)or K['cp_sha256']!=sha(cp)or J['old_dgr_sha256']!=sha(old)or J['prior_rate_ids_sha256']!=K['rate_ids']['sha256']or J['q_packet'] is None or a.cut_offers<1:raise ValueError('actual same verified ROP source')
 W=Work(math.inf,math.inf,a.seconds);lib=C.CDLL(a.lib);f=lib.confidence_cut_proposals;g=lib.confidence_leaf_moments;f.restype=g.restype=C.c_int;Z=C.c_void_p;U=C.c_uint64;D=C.c_uint
 f.argtypes=[Z,Z,Z,Z,U,Z,U,Z,D,C.POINTER(Split),U,C.POINTER(Stats)]
 g.argtypes=[Z,Z,Z,Z,Z,U,Z,U,Z,D,Z,U,U,Z,C.POINTER(Stats)]
 with Provider(a.provider,cp,raw,O,a.score)as P,FrozenPublicTape(a.tape,old,raw,O,W)as T,open(str(a.grid)+'.means.private.bin','rb')as m0,open(str(a.grid)+'.q.private.bin','rb')as q0:
  if P.receipt['native']['output_width']!=4 or T.base!=M.base.cp:raise ValueError('actual same uint32 parent geometry')
  with verify_map(m0,16*N,J['mean_packet']['sha256'])as mm,verify_map(q0,16*N,J['q_packet']['sha256'])as qq:
   Y=np.frombuffer(raw,dtype=np.uint8);P0=np.frombuffer(P.remote,dtype='<u4');X=np.frombuffer(mm,dtype=np.uint8);Q=np.frombuffer(qq,dtype=np.uint8);V=np.frombuffer(T.leaf,dtype='<u4');Off=np.asarray(O,dtype='<u8');mask=np.frombuffer(M.mask.to_bytes(32,'little'),dtype=np.uint8)
   A=(Split*a.cut_offers)();B=Stats();t=perf_counter();rc=f(Y.ctypes.data,Q.ctypes.data,X.ctypes.data,P0.ctypes.data,N,Off.ctypes.data,len(O)-1,mask.ctypes.data,bits,A,a.cut_offers,C.byref(B));proposal_seconds=perf_counter()-t
   if rc or B.calls!=P.receipt['native']['recipe_calls']or B.present!=P.receipt['native']['present']or B.missing!=P.receipt['native']['missing']:raise ValueError(('actual complete cut proposal source',rc))
   cuts=[];offer=[]
   for i in range(B.cuts):
    a0=A[i];c=separator(F(a0.lo,2*S),F(a0.hi,2*S),W);cuts.append(c);offer.append(dict(priority_gain_bits=a0.gain,left=a0.left,right=a0.right,wire_bytes=len(ScalarClassifier((c,)).wire())))
   cuts=tuple(sorted(cuts));C0=np.asarray([-(-c.numerator*(2*S)//c.denominator)for c in cuts],dtype='<u8');k=len(cuts)+1;R=len(T.B.rows);n=R*2*(2*k+1);out=(Cell*n)();st=Stats()
   t=perf_counter();rc=g(Y.ctypes.data,Q.ctypes.data,X.ctypes.data,P0.ctypes.data,V.ctypes.data,N,Off.ctypes.data,len(O)-1,mask.ctypes.data,bits,None if not len(C0)else C0.ctypes.data,len(C0),R,C.addressof(out),C.byref(st));moment_seconds=perf_counter()-t
   del Y,P0,X,Q,V,Off,mask
 if rc or (st.calls,st.present,st.missing,st.docs)!=(B.calls,B.present,B.missing,B.docs)or sum(x.n for x in out)!=B.calls:raise ValueError(('actual same complete confidence leaf moments',rc))
 enc=ScalarClassifier(cuts).wire();q=atomic_bytes(str(a.out)+'.classifier.private.bin',enc);h=atomic_bytes(str(a.out)+'.cells.private.bin',memoryview(out).cast('B'))
 ret=dict(source=I,corrected_rop_sha256=sha(cp),bits=bits,complete=True,contexts=R,cells_per_context=2*(2*k+1),cell_bytes=C.sizeof(Cell),classifier=q,moments=h,code_cells=k,proposal=offer,stats={k:getattr(B,k)for k,_ in Stats._fields_},proposal_seconds=proposal_seconds,moment_seconds=moment_seconds,full_seconds=perf_counter()-T0,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='actual source-derived ordered confidence cut proposals (numeric priority), exact certified per-leaf odds moments, no old observer/test')
 atomic_bytes(Path(a.out).with_suffix('.json'),(json.dumps(ret,indent=2)+'\n').encode());print(json.dumps({k:v for k,v in ret.items()if k not in('classifier','moments')},sort_keys=True),flush=True)
if __name__=='__main__':main()
