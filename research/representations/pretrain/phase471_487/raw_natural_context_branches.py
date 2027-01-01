"""Exact same-context independent query branches of actual RNS5/RNS6.

One actual observed context STOP cut, one PPM owner freeze, shared
immutable source fragment dictionary/trie, local suffix Counter COW
and append-only physical origin postings. Only actual query writes
enter each branch; no duplicate context replay or target offsets.

Scope: actual published NaturalFull/NaturalBoundaryFull schema,
ordinary Frame (not a new unreviewed OriginFrame or latent codec).
Owner must preserve frozen context parent until branch pool closes.
"""
from copy import copy
from collections import Counter,defaultdict
from collections.abc import Mapping
from fractions import Fraction as F
from raw_substring_donor import Arena,nat,STOP
from raw_fragment_query_reader import Frame,Fragment
from ppm_cow_branch import Pool,KBranch
from phase416_raw_gate_reader import KReader,Online
from phase453_natural_segment_reader import NaturalSegmentOnline
from phase453_natural_full_reader import NaturalFull
from raw_boundary_conditioned_reader import NaturalBoundaryOnline,NaturalBoundaryFull

def ic(n):return 1+(n.bit_length()+63)//64
def kc(k):return 2+(len(k)+7)//8

class LocalCounter(Counter):
    """Actual owner increments only; charge row copy and new entries."""
    def __init__(self,H,C):
        self.H=H;self.ready=False
        super().__init__(C);H.add(2+sum(1+ic(n)for n in self.values()));self.ready=True
    def __setitem__(self,y,n):
        if not self.ready:return super().__setitem__(y,n)
        old=dict.get(self,y);q=(1+ic(n))if old is None else ic(n)-ic(old)
        if q>0:self.H.add(q)
        try:super().__setitem__(y,n)
        except BaseException:
            if q>0:self.H.drop(q)
            raise
        if q<0:self.H.drop(-q)

class Local(Mapping):
    """Actual Online.local reads stay borrowed. Only owner
    setdefault(k,Counter())[y]+=1 acquires a mutable own row."""
    def __init__(self,L,base):
        self.L=L;self.base=base;self.D={};self.H=Arena(L);self.live=True;self.clones=0;self.records=0
    def check(self):
        if not self.live:raise ValueError("actual live local COW rows")
    def __getitem__(self,k):
        self.check();return self.D[k]if k in self.D else self.base[k]
    def __contains__(self,k):self.check();return k in self.D or k in self.base
    def __len__(self):self.check();return len(self.base)+sum(k not in self.base for k in self.D)
    def __iter__(self):
        self.check();yield from self.base
        for k in self.D:
            if k not in self.base:yield k
    def setdefault(self,k,default=None):
        self.check()
        if type(k)is not bytes or type(default)is not Counter or default:raise ValueError("actual Online local postwrite ABI")
        if k not in self.D:
            C=self.base.get(k,default);self.L.charge(1+len(C));self.H.add(kc(k))
            self.D[k]=LocalCounter(self.H,C);self.clones+=1;self.records+=len(C)
        return self.D[k]
    def close(self):self.live=False;self.D.clear();self.H.close()

class Append:
    """Physical occurrence list = borrowed immutable prefix + own
    append suffix. Preserve exact order, duplicate occurrences."""
    def __init__(self,L,H,base):self.L=L;self.H=H;self.base=base;self.tail=[]
    def __len__(self):return len(self.base)+len(self.tail)
    def __iter__(self):yield from self.base;yield from self.tail
    def append(self,x):
        if type(x)is not tuple or len(x)!=2 or any(not nat(i)for i in x):raise ValueError("actual physical raw origin slot")
        self.L.charge();self.H.add(3);self.tail.append(x)

class Posting(Mapping):
    """Actual per-symbol origin occurrence rows. Own only appended
    suffix of symbol row that is touched, never copy full history."""
    def __init__(self,L,H,base):
        self.L=L;self.H=H;self.base=base;self.D={};H.add(2)
    def __getitem__(self,y):return self.D[y]if y in self.D else self.base[y]
    def __contains__(self,y):return y in self.D or y in self.base
    def __len__(self):return len(self.base)+sum(y not in self.base for y in self.D)
    def __iter__(self):
        yield from self.base
        for y in self.D:
            if y not in self.base:yield y
    def setdefault(self,y,default=None):
        if not nat(y)or y>STOP or type(default)is not list or default:raise ValueError("actual origin postwrite symbol ABI")
        if y not in self.D:
            self.H.add(3);self.D[y]=Append(self.L,self.H,self.base.get(y,()))
        return self.D[y]

_MISSING=object()
class Origins(Mapping):
    """Actual NaturalPointerOnline.origin dictionary. Source read
    calls get(k) (no default). Postwrite calls get(k,(0,{})), then
    D.setdefault(y,[]).append and origin[k]=(n+1,D). This is an
    explicit audited owner ABI, not an arbitrary mutable dict proxy."""
    def __init__(self,L,base):
        self.L=L;self.base=base;self.D={};self.H=Arena(L);self.live=True;self.clones=0
    def check(self):
        if not self.live:raise ValueError("actual live origin COW rows")
    def __getitem__(self,k):
        self.check();return self.D[k]if k in self.D else self.base[k]
    def __contains__(self,k):self.check();return k in self.D or k in self.base
    def __len__(self):self.check();return len(self.base)+sum(k not in self.base for k in self.D)
    def __iter__(self):
        self.check();yield from self.base
        for k in self.D:
            if k not in self.base:yield k
    def get(self,k,default=_MISSING):
        self.check()
        if default is _MISSING:return self.D.get(k,self.base.get(k))
        if type(default)is not tuple or len(default)!=2 or default[0]!=0 or type(default[1])is not dict or default[1]:
            raise ValueError("actual origin write-intent default")
        if k not in self.D:
            n,D=self.base[k]if k in self.base else default;self.H.add(kc(k)+ic(n));self.D[k]=(n,Posting(self.L,self.H,D));self.clones+=1
        return self.D[k]
    def __setitem__(self,k,v):
        self.check()
        if k not in self.D or type(v)is not tuple or len(v)!=2:raise ValueError("actual own origin postwrite row")
        n,D=self.D[k];q,E=v
        if q!=n+1 or E is not D:raise ValueError("actual exact one physical origin append")
        if ic(q)>ic(n):self.H.add(ic(q)-ic(n))
        self.D[k]=v
    def close(self):self.live=False;self.D.clear();self.H.close()

class Borrow:
    """Read-only same immutable prior Bank/Plan lease.
    Close drops THIS branch handle only, never the frozen parent."""
    def __init__(self,x):self.x=x;self.live=True
    def check(self):
        if not self.live:raise ValueError("actual live borrowed context resource")
        self.x.check()
    def __getattr__(self,k):
        self.check();return getattr(self.x,k)
    def add(self,*a,**kw):raise ValueError("actual frozen observed prior")
    def close(self):self.live=False

class QueryBranch:
    def __init__(self,owner,model,P,local,origin):
        self.owner=owner;self.model=model;self.P=P;self.local=local;self.origin=origin;self.live=True
    def close(self):
        if not self.live:return
        self.live=False
        self.model.frame.close();self.model.base._close();self.model.base.valid=False
        self.P.close();self.local.close();self.origin.close();self.owner.branches.discard(self)
    def observe(self,y):
        if not self.live:raise ValueError("actual live query branch")
        self.owner.check();return self.model.observe(y)
    def receipt(self):return dict(local_rows=self.local.clones,local_copied_records=self.local.records,origin_rows=self.origin.clones)

class ContextPool:
    """Freeze actual complete observed context, fork independent raw
    queries from exactly that cut. Parent PPM remains frozen; local
    source data and fragment trie remain immutable and borrowed."""
    def __init__(self,F,L=None,*,owner_certified=False):
        if owner_certified is not True or type(F)not in(NaturalFull,NaturalBoundaryFull)or type(F.frame)is not Frame or type(F.base)not in(NaturalSegmentOnline,NaturalBoundaryOnline)or type(F.base.old)is not Online:
            raise ValueError("actual audited natural owner schema")
        B=F.base;O=B.old;R=F.frame;P=F.P
        if not R.live or not B.valid or not O.valid or R.j!=1 or R.offset or P.phase!=1 or P.offset or R.raw or B.raw or O.raw or len(B.prior)!=1 or B.span is not None or B.plan is not None or B.snapshot0 is not None:
            raise ValueError("actual exact context STOP / query START cut")
        if any(O.A)or any(O.C)or O.old_mass!=1 or O.donors or B.start_weight is not None or B.start_extra is not None:
            raise ValueError("actual RNS5/RNS6 inactive direct/response state at query launch")
        if R.F is not None and(R.F.a!=1-R.gates[1] or R.F.C is not None and R.F.C.rev):
            raise ValueError("actual untouched query fragment launch")
        self.F=F;self.L=R.L if L is None else L
        if self.L is not R.L:raise ValueError("actual same resource owner")
        if type(P)is KBranch:self.pp=P.freeze()
        elif type(P)is KReader:self.pp=Pool(P,self.L,owner_certified=True)
        else:raise ValueError("actual supported PPM owner")
        self.branches=set();self.live=True;self.ids=(O.local,B.origin,R.B,R.P);self.cut=(R.fields,R.j,R.offset)
    def check(self):
        if not self.live:raise ValueError("actual immutable context pool")
        self.pp.check();B=self.F.base;O=B.old;R=self.F.frame
        if not R.live or not B.valid or not O.valid or (R.fields,R.j,R.offset)!=self.cut or any(x is not y for x,y in zip(self.ids,(O.local,B.origin,R.B,R.P))):
            raise ValueError("actual unchanged context parent")
    def fork(self):
        self.check();F=self.F;B0=F.base;O0=B0.old;R0=F.frame;L=self.L
        P=self.pp.fork();C=Local(L,O0.local);G=Origins(L,B0.origin);R=None;B=None;Q=None
        try:
            # Exact audited mutable fields copied or intercepted.
            # Immutable decoded code/operations and prior byte
            # spellings are borrowed from frozen actual parent.
            Q=copy(F);B=copy(B0);O=copy(O0);R=copy(R0)
            O.P=P;O.local=C;O.hist=list(O0.hist);O.raw=bytearray();O.C=[Counter(x)for x in O0.C];O.donors=[]
            B.old=O;B.prior=list(B0.prior);B.raw=bytearray();B.origin=G;B.anchors=defaultdict(dict,{k:dict(v)for k,v in B0.anchors.items()})
            B.span=B.plan=B.snapshot0=None
            R.old=B;R.B=Borrow(R0.B);R.P=Borrow(R0.P)if R0.P is not None else None;R.F=None;R.raw=bytearray();R.H=Arena(L)
            if R.P is not None:
                R.F=Fragment(B,R.P,R.gates[R.j],R.floors[R.j],owner_certified=True,verify=R.verify)
            Q.base=B;Q.frame=R
            X=QueryBranch(self,Q,P,C,G);self.branches.add(X);return X
        except BaseException:
            if R is not None and getattr(R,"H",None)is not R0.H:R.close()
            if B is not None and B.span is not None and B.span is not B0.span:B._close()
            P.close();C.close();G.close();raise
    def close(self):
        if not self.live:return
        self.live=False
        while self.branches:next(iter(self.branches)).close()
        self.pp.close()


class FrameBranch:
    def __init__(self,owner,model,P):
        self.owner=owner;self.model=model;self.P=P;self.live=True
    def observe(self,y):
        if not self.live:raise ValueError("actual live fresh frame branch")
        self.owner.check();return self.model.observe(y)
    def close(self):
        if not self.live:return
        self.live=False
        try:self.model.frame.close();self.model.base._close();self.model.base.valid=False
        finally:self.P.close();self.owner.branches.discard(self)

class FramePool:
    """One actual trained frozen full reset checkpoint, reused across
    independent source context groups. Fresh local RNS5/RNS6 state
    constructed over each exact PPM COW branch, never restore the
    large base PPM again. No observed writes shared across groups.
    """
    def __init__(self,F,*,owner_certified=False):
        if owner_certified is not True or type(F)not in(NaturalFull,NaturalBoundaryFull)or type(F.frame)is not Frame or type(F.base)not in(NaturalSegmentOnline,NaturalBoundaryOnline)or type(F.base.old)is not Online:
            raise ValueError("actual audited natural reset owner schema")
        B=F.base;O=B.old;R=F.frame;P=F.P
        if not R.reset_boundary()or not P.reset_boundary()or not B.valid or not O.valid or B.prior or B.raw or B.span is not None or B.plan is not None or B.snapshot0 is not None or B.origin or B.anchors or O.raw or O.local or O.hist or any(O.A)or any(O.C):
            raise ValueError("actual complete trained reset boundary with no local state")
        self.F=F;self.L=R.L
        if type(P)is KBranch:self.pp=P.freeze()
        elif type(P)is KReader:self.pp=Pool(P,self.L,owner_certified=True)
        else:raise ValueError("actual supported PPM reset owner")
        self.branches=set();self.live=True
    def check(self):
        if not self.live:raise ValueError("actual frozen model frame pool")
        self.pp.check()
        if not self.F.frame.reset_boundary()or not self.F.base.valid or not self.F.base.old.valid:
            raise ValueError("actual unchanged reset parent")
    def fork(self):
        self.check();F=self.F;B=F.base;P=self.pp.fork();Q=None
        try:
            A=(P,B.gcp,B.scp,B.hw,B.ptrcp,B.segcp,B.segptrcp,F.qfc)
            if type(F)is NaturalBoundaryFull:
                Q=NaturalBoundaryFull(*A,B.rbccp,self.L,route=B.boundary_route,cursor=B.boundary_cursor,fallback=B.boundary_fallback)
            else:Q=NaturalFull(*A,self.L)
            Z=FrameBranch(self,Q,P);self.branches.add(Z);return Z
        except BaseException:
            if Q is not None:Q.frame.close();Q.base._close()
            P.close();raise
    def close(self):
        if not self.live:return
        self.live=False
        while self.branches:next(iter(self.branches)).close()
        self.pp.close()

