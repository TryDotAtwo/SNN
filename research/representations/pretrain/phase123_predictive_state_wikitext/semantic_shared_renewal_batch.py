"""Batched exact outward SIO candidate replay. No corpus access."""
import ctypes as C
import struct
from math import gcd
from semantic_shared_renewal_io import Prepared,Score,structure,Unresolved,U,I,Z

class BatchStats(C.Structure):
    _fields_=[(k,U)for k in ("candidates","heads","ports","passive_blocks","transfer_blocks","direct_blocks",
                         "positions","old_coeffs","inverse_steps","semantic_coeffs","propagations",
                         "transfer_cells","max_frontier","named_bytes")]+[(k,C.c_double)for k in ("packet_seconds","score_seconds","total_seconds")]
assert C.sizeof(BatchStats)==136

def packet(heads,candidates):
    # Dedup exact NSL bytes, retaining only actually offered heads.
    W=[];at={};rows=[]
    for h,a,b,f in candidates:
        if not 0<=h<len(heads) or type(a)!=int or type(b)!=int or not 0<=a+b<(1<<64) or a<0 or b<0 or not a+b or type(f)!=int or not -(1<<63)<=f<(1<<63):raise ValueError("candidate gate/head/fee")
        ns=bytes(heads[h])
        if ns not in at:at[ns]=len(W);W.append(ns)
        g=gcd(a,b);rows.append((at[ns],a//g,b//g,f))
    if not rows:raise ValueError("nonempty candidate menu")
    z=bytearray(b'SIB1'+struct.pack('<QQ',len(W),len(rows)))
    for w in W:z+=struct.pack('<Q',len(w))+w
    for row in rows:z+=struct.pack('<IQQq',*row)
    return bytes(z)

class BatchPrepared(Prepared):
    def __init__(self,*args,**kw):
        super().__init__(*args,**kw)
        f=self.lib.sio_batch;f.restype=C.c_int
        f.argtypes=[Z,Z,U,U,U,C.c_double,C.c_int,Z,Z]
    def batch(self,heads,candidates,memory,seconds,route="auto"):
        candidates=tuple(candidates);z=packet(heads,candidates)
        out=(Score*len(candidates))();s=BatchStats();r={"auto":0,"direct":1,"transfer":2}[route]
        rc=self.lib.sio_batch(self.h,C.c_char_p(z),len(z),len(candidates),memory,seconds,r,out,C.byref(s))
        if rc:raise Unresolved(("batched full candidate score",rc))
        return tuple(structure(x)for x in out),structure(s)
