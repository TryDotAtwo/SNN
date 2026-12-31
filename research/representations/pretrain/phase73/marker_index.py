"""Exact observational byte-marker index; native sparse SAM or direct scan.
Training-only source occurrence quotient, never a deployment occurrence oracle.
"""
import ctypes as C
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter
U=C.c_uint64;UI=C.c_uint32;Z=C.c_void_p

class Refuse(RuntimeError):pass
class Stats(C.Structure):
    _fields_=[(k,U)for k in ("raw_bytes","augmented","states","transitions","valid_classes","named_peak","named_retained")]+[("seconds",C.c_double)]
class Info(C.Structure):
    _fields_=[(k,U)for k in ("state","link","minlen","maxlen","representative_end","count","owner_count","weight_lo","weight_hi")]
class Query(C.Structure):
    _fields_=[("state",U),("length",U)]
class Threshold(C.Structure):
    _fields_=[("count",U),("weight_lo",U),("weight_hi",U)]
assert tuple(map(C.sizeof,(Stats,Info,Query,Threshold)))==(64,72,16,24)

def uint(v):
    if type(v)!=int or v<0:raise ValueError("uint")
    a=bytearray()
    while v>=128:a.append((v&127)|128);v>>=7
    a.append(v);return bytes(a)
def field(w):return uint(len(w))+w
def raw_ends(raw,marker,resets=()):
    """Exact overlapping occurrences, no future semantics assumed."""
    if not isinstance(marker,bytes)or not marker:raise ValueError("nonempty marker")
    b=(0,)+tuple(resets)+(len(raw),);out=[]
    for a,z in zip(b,b[1:]):
        i=a
        while True:
            p=raw.find(marker,i,z)
            if p<0:break
            out.append(p+len(marker));i=p+1
    return tuple(out)
def deadline_check(deadline):
    if deadline is not None and perf_counter()>=deadline:raise Refuse("marker deadline")
@dataclass(frozen=True)
class MarkerClass:
    state:int
    link:int
    minlen:int
    maxlen:int
    representative_end:int
    count:int
    owner_count:int
    tariff:int
    @property
    def minimum_literal_fee(self):return self.minlen+len(uint(self.minlen))

class MarkerIndex:
    def __init__(self,lib,raw,*,resets=(),tariff=None,memory,seconds=-1,direction="end"):
        if direction not in ("start","end"):raise ValueError("direction")
        raw=bytes(raw);self.N=len(raw);self.direction=direction;resets=tuple(resets)
        if any(type(x)!=int or not 0<x<len(raw)for x in resets)or any(a>=b for a,b in zip(resets,resets[1:])):raise ValueError("reset order")
        if direction=="start":
            raw=raw[::-1];resets=tuple(self.N-x for x in reversed(resets))
            if tariff is not None:tariff=tuple(reversed(tariff))
        if any(type(x)!=int or not 0<=x<(1<<32)for x in resets):raise ValueError("reset width")
        self.raw=raw;self.resets=resets;self.h=None
        self.lib=C.CDLL(str(Path(lib).resolve()))
        for name,ret,args in (
            ("midx_prepare",Z,[Z,U,Z,U,Z,U,U,C.c_double,Z,Z]),("midx_free",None,[Z]),
            ("midx_lookup",U,[Z,Z,U]),("midx_info",C.c_int,[Z,U,Z]),
            ("midx_ends",C.c_int,[Z,U,U,Z,U,Z]),("midx_owners",C.c_int,[Z,Z,U]),
            ("midx_scan",C.c_int,[Z,U,U,U,C.c_int,U,U,U,U,Z,U,Z,Z,Z,Z,C.c_double]),
            ("midx_threshold",C.c_int,[Z,Z,U,Z,U,Z,U,C.c_double,Z])):
            f=getattr(self.lib,name);f.restype=ret;f.argtypes=args
        r=(UI*len(resets))(*resets)
        if tariff is not None:
            tariff=tuple(tariff)
            if len(tariff)!=self.N+1 or any(type(x)!=int or not 0<=x<(1<<64)for x in tariff):raise ValueError("nonnegative directed tariff width")
            t=(U*len(tariff))(*tariff);nt=len(tariff)
        else:t=None;nt=0
        rc=C.c_int();st=Stats()
        self.h=self.lib.midx_prepare(C.c_char_p(raw),len(raw),r,len(resets),t,nt,memory,seconds,C.byref(st),C.byref(rc))
        if not self.h:raise Refuse(("marker index",rc.value))
        self.stats={k:getattr(st,k)for k,v in st._fields_}
        self.has_tariff=tariff is not None
    def close(self):
        if self.h:self.lib.midx_free(self.h);self.h=None
    def __del__(self):
        try:self.close()
        except Exception:pass
    def _marker(self,w):
        if not isinstance(w,bytes)or not w:raise ValueError("nonempty marker")
        return w if self.direction=="end"else w[::-1]
    def lookup(self,w):
        p=self._marker(w);v=self.lib.midx_lookup(self.h,C.c_char_p(p),len(p))
        return None if v==(1<<64)-1 else v
    @staticmethod
    def _info(v):
        return MarkerClass(v.state,v.link,v.minlen,v.maxlen,v.representative_end,v.count,v.owner_count,v.weight_lo+(v.weight_hi<<64))
    def info(self,state):
        q=Info();rc=self.lib.midx_info(self.h,state,C.byref(q))
        if rc:raise Refuse("class not a valid byte substring")
        return self._info(q)
    def marker(self,state,length=None):
        q=self.info(state)if type(state)==int else state;l=q.minlen if length is None else length
        if type(l)!=int or not q.minlen<=l<=q.maxlen:raise ValueError("class length")
        w=self.raw[q.representative_end-l:q.representative_end]
        return w if self.direction=="end"else w[::-1]
    def ends(self,state,*,sort=True):
        q=self.info(state)if type(state)==int else state
        a=(UI*q.count)();n=U();rc=self.lib.midx_ends(self.h,q.state,0,a,q.count,C.byref(n))
        if rc or n.value!=q.count:raise Refuse("occurrence export")
        z=tuple(a)if self.direction=="end"else tuple(self.N-e for e in a)
        return tuple(sorted(z))if sort else z
    def owners(self,*,memory):
        """Deepest valid marker class matching each post-byte endpoint;
        start mode maps to original start boundary. Root0 for empty input.
        Separate reset-start contexts are root, not preceding doc end.
        """
        if (self.N+1)*C.sizeof(UI)>memory:raise Refuse("owner output cap")
        out=(UI*(self.N+1))();rc=self.lib.midx_owners(self.h,out,len(out))
        if rc:raise Refuse("owner export")
        z=tuple(out);return z if self.direction=="end"else z[::-1]
    def scan(self,*,output_memory,seconds=-1,min_count=1,screen=False,price=0,other_min_bytes=0,target=0):
        """Stream class summaries. min_count is declared menu restriction;
        only screen=True asserts tariff/min-physical-fee upper exclusion.
        target nonnegative in same integer ticks, strict required gain.
        """
        if type(output_memory)!=int or output_memory<C.sizeof(Info):raise Refuse("class output cap")
        if type(min_count)!=int or not 0<=min_count<(1<<64)or type(price)!=int or not 0<=price<(1<<64)or type(other_min_bytes)!=int or not 0<=other_min_bytes<(1<<64)or type(target)!=int or not 0<=target<(1<<128):raise ValueError("screen fields")
        if screen and not self.has_tariff:raise ValueError("certified endpoint tariffs required")
        end=self.stats["states"];cap=min(end,output_memory//C.sizeof(Info));out=(Info*cap)();start=1;t=perf_counter()
        ledger=dict(menu_filtered=0,bound_excluded=0,visited_states=0,offered=0)
        self.scan_stats=ledger
        while start<end:
            remain=-1 if seconds<0 else seconds-(perf_counter()-t)
            if seconds>=0 and remain<=0:raise Refuse("scan deadline")
            nxt=U();n=U();cf=U();be=U()
            rc=self.lib.midx_scan(self.h,start,end,min_count,int(screen),price,other_min_bytes,target&((1<<64)-1),target>>64,out,cap,C.byref(nxt),C.byref(n),C.byref(cf),C.byref(be),remain)
            if rc:raise Refuse("marker scan incomplete")
            ledger["menu_filtered"]+=cf.value;ledger["bound_excluded"]+=be.value;ledger["visited_states"]+=nxt.value-start;ledger["offered"]+=n.value
            start=nxt.value
            for j in range(n.value):yield self._info(out[j])
        ledger["complete"]=True
    def threshold(self,queries,allowed_max,*,memory,seconds=-1):
        """For fixed external/source-derived cap m(e), match lengthℓ
        eligible iff ℓ<=m(e), query weighted sum/count without occurrences.
        """
        queries=tuple(queries);m=tuple(allowed_max)
        if len(m)!=self.N+1 or any(type(x)!=int or not 0<=x<(1<<32)for x in m):raise ValueError("eligible length")
        if self.direction=="start":m=tuple(reversed(m))
        Q=(Query*len(queries))(*(Query(v,l)for v,l in queries));a=(UI*len(m))(*m);z=(Threshold*len(queries))();s=U()
        rc=self.lib.midx_threshold(self.h,a,len(m),Q,len(queries),z,memory,seconds,C.byref(s))
        if rc:raise Refuse("threshold queries incomplete")
        return tuple((x.count,x.weight_lo+(x.weight_hi<<64))for x in z),s.value
    def eligible_intervals(self,state,allowed_max):
        """Output endpoint-only equivalence intervals within this class
        under fixed length cutoff. Only selected class occurrences exported.
        Does not preserve earlier marker start boundary or length priorities.
        """
        q=self.info(state)if type(state)==int else state;e=self.ends(q);m=tuple(allowed_max)
        if len(m)!=self.N+1 or any(type(x)!=int or x<0 for x in m):raise ValueError("eligible length")
        cuts=sorted({q.minlen,q.maxlen+1}|{m[t]+1 for t in e if q.minlen<=m[t]<q.maxlen})
        return tuple((a,b-1)for a,b in zip(cuts,cuts[1:]))
    def minimum(self,state,*,lo=None,hi=None,pack=None,deadline=None):
        """Minimum physical representative for a declared equivalent
        length interval; default actual literal variable-length field.
        Arbitrary pack callback scanned exactly, no false independent
        claim for costs shared with other marker choices.
        """
        q=self.info(state)if type(state)==int else state
        l=q.minlen if lo is None else lo;h=q.maxlen if hi is None else hi
        if not q.minlen<=l<=h<=q.maxlen:raise ValueError("class interval")
        if pack is None:
            w=self.marker(q,l);return w,field(w)
        best=None
        for i in range(l,h+1):
            deadline_check(deadline);w=self.marker(q,i);z=bytes(pack(w));k=(len(z),z,w)
            if best is None or k<best:best=k
        return best[2],best[1]

def quotient_suffix_rows(index,rows,*,decoder_resets=()):
    """FRA1-style fixed control-state q longest suffix dispatch on full
    observed prefix. Preserve all defaults; absent rows or same-class
    shorter rows never selected here. No global input equality.
    """
    if index.direction!="end":raise ValueError("end-trigger quotient")
    if tuple(decoder_resets)!=index.resets:raise ValueError("decoder history reset semantics must match index")
    out={};selected={};mapping={}
    for (q,w),v in rows.items():
        if not w:out[q,w]=v;continue
        s=index.lookup(w)
        if s is None:mapping[q,w]=None;continue
        k=(q,s);old=selected.get(k)
        if old is None or (-len(w),w)<(-len(old[0]),old[0]):
            if old is not None:mapping[q,old[0]]=None
            selected[k]=(w,v)
        else:mapping[q,w]=None
    for (q,s),(w,v)in selected.items():
        a=index.marker(s);out[q,a]=v;mapping[q,w]=(q,a)
    return out,mapping

def direct_menu(raw,markers,resets=(),*,tariff=None,pack=field,deadline=None):
    """Strong fallback for declared finite marker menu; no arbitrary length
    enumeration or claim completeness over all substrings. Exact end fibers."""
    bank={};n=0
    for w in markers:
        deadline_check(deadline);e=raw_ends(raw,w,resets);z=bytes(pack(w));n+=1
        k=(len(z),z,w);old=bank.get(e)
        if old is None or k<old[0]:bank[e]=(k,w,z,sum(tariff[i]for i in e)if tariff is not None else None)
    return bank,dict(complete=True,offered=n,scope="declared finite menu only")

class CausalMarker:
    """Actual portable marker bytes, online KMP recognition, overlapping
    exclusive-end events. No FIT index or occurrence table in deployment."""
    def __init__(self,w):
        if not isinstance(w,bytes)or not w:raise ValueError("nonempty marker")
        self.w=w;self.pi=[0]*len(w);j=0
        for i in range(1,len(w)):
            while j and w[i]!=w[j]:j=self.pi[j-1]
            if w[i]==w[j]:j+=1
            self.pi[i]=j
        self.reset()
    def reset(self):self.j=0
    def push(self,c):
        if type(c)!=int or not 0<=c<256:raise ValueError("byte")
        j=self.j;w=self.w
        while j and c!=w[j]:j=self.pi[j-1]
        if c==w[j]:j+=1
        if j==len(w):self.j=self.pi[j-1];return True
        self.j=j;return False
