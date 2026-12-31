"""Native exact multi-cell direct transformed donor ledger/scorer.
TMG1 stores old DGR CP, canonical sparse byte map, actual positive odds.
No raw checkpoint/dictionaries included; caller supplies permitted source.
"""
from phase111_transducer import *
import ctypes as C
class MultiRecord(C.Structure):_fields_=[('term',Term),('forbidden',U*4),('full',U*4)]
class MaskDebit(C.Structure):_fields_=[('full',U*4),('debit',Debit)]
class MultiPrep(C.Structure):_fields_=[(k,U)for k in ('docs','events','available','complete_terms','strict_terms','groups','debits','named')]+[('seconds',C.c_double)]
class Query(C.Structure):_fields_=[('D',R),('cheap_bound',R),('debit',Debit)]+[(k,U)for k in ('terms','groups','group_visits','mask_visits','route')]

def mapwire(pairs):
    if isinstance(pairs,(bytes,bytearray)):z=bytes(pairs)
    else:z=b"".join(bytes((a,b))for a,b in sorted(pairs.items()if isinstance(pairs,dict)else pairs))
    if len(z)%2 or len(z)>512 or any(a==b for a,b in zip(z[::2],z[1::2]))or any(a>=b for a,b in zip(z[::2],z[2::2])):raise ValueError("canonical TMG1 map")
    return z
def tmg_wire(inc,pairs,tn,td):
    direct_read(inc);z=mapwire(pairs);uint64(tn);uint64(td)
    if not z or not tn or not td:raise ValueError("nonempty learned map and positive rate")
    return b"TMG1"+field(inc)+field(z)+put(tn)+put(td)
def tmg_read(cp):
    if cp[:4]!=b"TMG1":raise ValueError("TMG1")
    inc,p=readfield(cp,4);z,p=readfield(cp,p);tn,p=get(cp,p);td,p=get(cp,p)
    if p!=len(cp)or tmg_wire(inc,z,tn,td)!=cp:raise ValueError("canonical TMG1")
    return inc,z,tn,td

class NativeMulti:
    def __init__(self,lib,inc,raw,offsets,memory,seconds):
        t=perf_counter();self.raw=bytes(raw);self.base,k,wn,wd,dn,dd=fields(inc);self.M=NativeFrozen(lib,self.base,memory,seconds);self.lib=self.M.lib;self.h=None
        try:
            for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd):uint64(x)
            if not offsets or offsets[0]!=0 or offsets[-1]!=len(raw)or any(a>b for a,b in zip(offsets,offsets[1:])):raise ValueError("actual doc offsets")
            off=(U*len(offsets))(*offsets);p=MultiPrep();rc=C.c_int();f=self.lib.multitransducer_prepare;f.restype=Z;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,U,C.c_double,Z,Z]
            free=self.lib.multitransducer_free;free.argtypes=[Z];free.restype=None
            self.h=f(self.M.h,C.c_char_p(self.raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,memory-self.M.preparation['named'],seconds-(perf_counter()-t),C.byref(p),C.byref(rc))
            if not self.h:raise Unresolved(('multitransducer prepare',rc.value))
            self.stats=structure(p);self.group_count=p.groups;self.debit_count=p.debits
            for name,args in (('group_info',[Z,U,Z,Z,Z]),('group',[Z,U,Z,U,Z,U]),('debits',[Z,Z,U]),('bound',[Z,Z,U,Z]),('query',[Z,Z,U,Z]),('terms',[Z,Z,U,Z,U])):
                q=getattr(self.lib,'multitransducer_'+name);q.argtypes=args;q.restype=C.c_int
        except BaseException:self.close();raise
    def group_info(self,g):
        b=U();n=U();r=R();rc=self.lib.multitransducer_group_info(self.h,g,C.byref(b),C.byref(n),C.byref(r))
        if rc:raise Unresolved(('TMG1 group info',rc))
        return b.value,n.value,r
    def group(self,g):
        b,n,r=self.group_info(g);z=(C.c_uint8*b)();v=(MultiRecord*n)()
        rc=self.lib.multitransducer_group(self.h,g,z,b,v,n)
        if rc:raise Unresolved(('TMG1 group',rc))
        return bytes(z),v,r
    def debits(self):
        v=(MaskDebit*self.debit_count)();rc=self.lib.multitransducer_debits(self.h,v,len(v))
        if rc:raise Unresolved(('TMG1 debits',rc))
        return v
    def bound(self,pairs):
        z=mapwire(pairs);q=Query();rc=self.lib.multitransducer_bound(self.h,C.c_char_p(z),len(z),C.byref(q))
        if rc:raise Unresolved(('TMG1 bound',rc))
        return q
    def query(self,pairs):
        z=mapwire(pairs);q=Query();rc=self.lib.multitransducer_query(self.h,C.c_char_p(z),len(z),C.byref(q))
        if rc:raise Unresolved(('TMG1 query',rc))
        return q
    def terms(self,pairs,count=None):
        z=mapwire(pairs);n=self.query(z).terms if count is None else count;v=(Term*n)()
        rc=self.lib.multitransducer_terms(self.h,C.c_char_p(z),len(z),v,n)
        if rc:raise Unresolved(('TMG1 terms',rc))
        return np.ctypeslib.as_array(v)
    def close(self):
        if self.h:self.lib.multitransducer_free(self.h);self.h=None
        self.M.close()
def score_multi(lib,inc,pairs,tn,td,raw,offsets,memory,seconds,fee=0,code=None):
    z=mapwire(pairs)
    if code is not None and tmg_read(code)!=(inc,z,tn,td):raise ValueError("actual TMG1 code/law mismatch")
    t=perf_counter();base,k,wn,wd,dn,dd=fields(inc);M=NativeFrozen(lib,base,memory,seconds)
    try:
        for x in (*offsets,len(raw),len(offsets)-1,k,wn,wd,dn,dd,tn,td):uint64(x)
        off=(U*len(offsets))(*offsets);s=Score();f=M.lib.multitransducer_score;f.restype=C.c_int;f.argtypes=[Z,Z,U,Z,U,U,U,U,U,U,Z,U,U,U,I,U,C.c_double,Z]
        rc=f(M.h,C.c_char_p(raw),len(raw),off,len(offsets)-1,k,wn,wd,dn,dd,C.c_char_p(z),len(z),tn,td,fee,memory-M.preparation['named'],seconds-(perf_counter()-t),C.byref(s))
        if rc:raise Unresolved(('TMG1 score',rc))
        return structure(s)
    finally:M.close()

