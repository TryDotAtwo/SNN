"""Native frozen incumbent posterior and zero-copy packed moment export."""
import ctypes as C
from semantic_context_copy_dual import U,Z,R,structure,u64,gate,cap,Unresolved
from semantic_context_multi import MultiIndex

class PostStats(C.Structure):
 _fields_=[(k,R)for k in ("absolute","raw","relative_original","complete","censor")]+[(k,U)for k in ("bytes","records","channels","old_runs","terms","wide_ratios","named")]+[(k,C.c_double)for k in ("backward_seconds","forward_seconds","total_seconds")]
class ExportStats(C.Structure):
 _fields_=[(k,U)for k in ("bytes","records","named","counts","arc_posterior")]+[("seconds",C.c_double)]
assert C.sizeof(PostStats)==240 and C.sizeof(ExportStats)==48

class PackedMoments:
 """ctypes arrays directly consumable by NumPy. off row i contains all
 complete lengths l=1..off[i+1]-off[i] in chronological order.
 R32 fields (lo.m,lo.e,hi.m,hi.e), value m*2^e.
 User must release all external views before close; their process
 memory and any float conversion/cache are outside native payload.
 """
 def __init__(self,bank,arrays,stats):
  self.bank=bank;self.arrays=arrays;self.stats=stats;self.named=stats["named"];self.held=True
  self.bank.aux_named+=self.named
 def __getattr__(self,k):
  d=self.__dict__.get("arrays",{})
  if k in d:return d[k]
  raise AttributeError(k)
 def close(self):
  if self.held:
   self.bank.aux_named-=self.named;self.held=False;self.arrays.clear()
 def __del__(self):
  try:self.close()
  except Exception:pass

class Posterior:
 def __init__(self,multi,tickets,a,b,memory,seconds):
  self.multi=multi;self.bank=multi.bank;self.lib=self.bank.lib;self.h=None;self.held=False
  v=tuple(map(u64,tickets))
  if len(v)!=multi.R:raise ValueError("incumbent ticket vector")
  if not hasattr(self.bank,"aux_named"):raise ValueError("use current dual wrapper with aux accounting")
  for k,r,args in (
   ("sio_context_posterior_prepare",Z,[Z,U,Z,U,U,U,C.c_double,Z,Z]),
   ("sio_context_posterior_free",None,[Z]),
   ("sio_context_posterior_export",C.c_int,[Z,Z,U,Z,U,Z,Z,Z,Z,U,Z,Z,Z,Z,Z,U,C.c_double,Z])):
   f=getattr(self.lib,k);f.restype=r;f.argtypes=args
  ix,avail=multi.ready(memory);T=(U*len(v))(*v);s=PostStats();rc=C.c_int()
  self.h=self.lib.sio_context_posterior_prepare(ix,multi.R,T,*gate(a,b),avail,seconds,C.byref(s),C.byref(rc))
  if not self.h:raise Unresolved(("incumbent posterior",rc.value))
  self.plan=structure(s);self.bank.aux_named+=self.plan["named"]
  for x in multi.indices:x.users+=1
  self.held=True
 def close(self):
  if self.h:self.lib.sio_context_posterior_free(self.h);self.h=None
  if self.held:
   self.bank.aux_named-=self.plan["named"]
   for x in self.multi.indices:x.users-=1
   self.held=False
 def __del__(self):
  try:self.close()
  except Exception:pass
 def export(self,memory,seconds,counts=False,arc_posterior=False,literal=False):
  if not self.h or not self.bank.prepared.h:raise Unresolved("closed posterior")
  _,available=self.multi.ready(memory);N=self.plan["bytes"];M=self.plan["records"]
  named=8*(N+1)+32*(M+3*N+int(literal)*N)+(24*(M+2*N)if counts else 0)+(32*(M+N)if arc_posterior else 0)
  if named>available:raise Unresolved("packed posterior output cap")
  A={"off":(U*(N+1))(),"lambda_complete":(R*M)(),"lambda_strict":(R*N)(),"lambda_denom":(R*N)(),"copy_launch":(R*N)()}
  if literal:A["literal"]=(R*N)()
  if counts:
   A.update(current_denom=(U*(3*N))(),current_complete=(U*(3*M))(),current_strict=(U*(3*N))())
  if arc_posterior:A.update(rho_complete=(R*M)(),rho_strict=(R*N)())
  s=ExportStats()
  rc=self.lib.sio_context_posterior_export(self.h,A["off"],N+1,A["lambda_complete"],M,A["lambda_strict"],A["lambda_denom"],A["copy_launch"],A.get("literal"),N,
    A.get("current_denom"),A.get("current_complete"),A.get("current_strict"),A.get("rho_complete"),A.get("rho_strict"),available,seconds,C.byref(s))
  if rc:raise Unresolved(("packed posterior export",rc))
  q=structure(s)
  if q["named"]!=named:raise AssertionError("packed byte accounting")
  return PackedMoments(self.bank,A,q)
