"""Exact shared unexcluded PPM-count suffix experts over actual byte/STOP.
The original old law is unchanged. All unavailable/empty expert rows
return that same old law. Signed differences track actual PPM increments,
including a semantic cap/drop or wrapped total; no silent approximation.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import gcd
from functools import reduce,cached_property
from types import SimpleNamespace
from secrets import randbits
import zlib
from causal_native_package import u,blob,Reader as Code,finish,index
from raw_graph_language import base_jml,STOP
from raw_graph_checkpoint import create_old,inner_old,old_cp
from phase194_joint_local import read_jml
from phase202_input_trained_state import encode as old_encode,decode as old_decode
from role_capture_state import role_state_wire
from jmr_online import PPMConfig,PPM,Refused,categorical,qbytes
from role_capture_local import LocalReader

def integers(T):
    T=tuple(T)
    if any(type(i)is not int or i<0 for i in T):raise ValueError("actual positive ticket integers")
    return T

@dataclass(frozen=True)
class Model:
    old:bytes
    prior:int
    experts:tuple # strictly ascending (suffix length, positive ticket)
    def __post_init__(self):
        if type(self.old)is not bytes:raise ValueError("actual old CP")
        p,_,_=read_jml(base_jml(self.old));C=PPMConfig.read(p)
        A=tuple(self.experts);D=integers(d for d,t in A);T=integers((self.prior,)+(tuple(t for d,t in A)))
        if not A or type(self.experts)is not tuple or len(set(D))!=len(D)or tuple(sorted(D))!=D or D[-1]>C.depth or min(T)<=0 or reduce(gcd,T)!=1:
            raise ValueError("actual primitive strict old/suffix simplex")
    @cached_property
    def jml(self):return base_jml(self.old)
    @cached_property
    def C(self):return PPMConfig.read(read_jml(self.jml)[0])
    @cached_property
    def depths(self):return tuple(d for d,t in self.experts)
    @cached_property
    def total(self):return self.prior+sum(t for d,t in self.experts)
    @classmethod
    def make(cls,old,prior,experts):
        if type(prior)is not int or prior<=0:raise ValueError('actual positive old reserve')
        A=tuple(sorted((d,t)for d,t in experts if t));g=reduce(gcd,integers((prior,)+tuple(t for d,t in A)))
        if not g:raise ValueError("actual positive old reserve")
        return old if not A and prior else cls(old,prior//g,tuple((d,t//g)for d,t in A))
    def wire(self):return b"RSP1"+blob(self.old)+u(self.prior)+u(len(self.experts))+b"".join(u(d)+u(t)for d,t in self.experts)
    @classmethod
    def read(cls,w):
        R=Code(w)
        if R.raw(4)!=b"RSP1":raise ValueError("actual shared suffix CP")
        M=cls(R.blob(),R.uint(),tuple((R.uint(),R.uint())for _ in range(R.uint())))
        finish(R,M.wire());return M

def suffix(w,d):return w[-d:]if d else b""
def node(P,w):
    p=1
    for y in reversed(w):
        p=P.child(p,y)
        if not p:break
    return p

def counts(P,p):
    return dict(P.counts(p,0))if p else {}

def rawcount(P,p,y):
    if p and y<STOP:
        k=P.rec(p)[1]
        while k:
            P.L.check(1,kind="actual shared count arc")
            e,c,v=P.rec(k)
            if v==y:return c
            k=e
    return 0

def zig(v):return 2*v if v>=0 else -2*v-1
def unzig(v):return v//2 if not v&1 else -1-v//2

class Corrections:
    """Actual signed differences keyed by complete raw suffix, plus STOP.
    Dict key length is the expert depth. Stored row sum is exact, not
    owner PPM uint32 total (which can wrap). Nothing is learned twice.
    """
    def __init__(self,M,L):
        self.M=M;self.L=L;self.rows={};self.sums={};self.named=0;self.peak=0;self.edits=0;self._cache=None
    @staticmethod
    def cell(y,v):return 2+len(u(zig(v)))
    @staticmethod
    def row(w):return 2+len(w)
    def forget_wire(self):
        if self._cache is not None:self.named-=len(self._cache);self._cache=None
    def remember_wire(self,z):
        self.forget_wire();self.L.check(0,self.named+len(z),'actual retained correction codec');self._cache=z;self.named+=len(z);self.peak=max(self.peak,self.named)
    def add(self,w,y,k):
        if not k:return
        self.forget_wire()
        if len(w)not in self.M.depths or not 0<=y<=STOP:raise ValueError("actual selected correction key")
        D=self.rows.get(w);v0=0 if D is None else D.get(y,0);v=self.L.integer(v0+k)
        if y==STOP and v<0:raise ArithmeticError("actual nonnegative STOP count")
        s=self.L.integer(self.sums.get(w,0)+k)
        b=self.named+(self.cell(y,v)if v else 0)-(self.cell(y,v0)if v0 else 0)
        if D is None:b+=self.row(w)
        elif not v and len(D)==1:b-=self.row(w)
        self.L.check(1,max(self.named,b)+len(w),"actual shared suffix correction")
        if D is None:D={};self.rows[w]=D
        if v:D[y]=v
        else:del D[y]
        if D:self.sums[w]=s
        else:del self.rows[w];self.sums.pop(w,None)
        self.named=b;self.peak=max(self.peak,b);self.edits+=1
    def raw(self,P,w,y=None,p=None):
        p=node(P,w)if p is None else p;D=self.rows.get(w,{})
        A=counts(P,p);n=sum(A.values())+self.sums.get(w,0)
        if n<0:raise ArithmeticError("actual suffix total")
        if y is not None:
            h=A.get(y,0)+D.get(y,0)
            if not 0<=h<=n:raise ArithmeticError("actual suffix target")
            return h,n
        for z,v in D.items():A[z]=A.get(z,0)+v
        if any(v<0 for v in A.values())or sum(A.values())!=n:raise ArithmeticError("actual suffix row")
        return A,n
    def before(self,P,offset,y):
        """Save only actual prebyte contexts/counts, not history replay.
        For STOP old P does not update. For a byte, owner's actual
        raw-count change may differ from 1 under semantic drops.
        """
        self.L.check(len(self.M.experts),self.named+len(P.h)+32*len(self.M.experts),"actual shared precommit")
        if y==STOP:return tuple((suffix(P.h,d),0,0)for d in self.M.depths if offset>=d)
        H=P.h;A=[]
        for d in self.M.depths:
            if len(H)<d:continue
            w=suffix(H,d);A.append((w,rawcount(P,node(P,w),y),int(offset>=d)))
        return tuple(A)
    def after(self,P,A,y):
        self.forget_wire()
        for w,v0,k in A:
            if y==STOP:self.add(w,y,1)
            else:self.add(w,y,k-(rawcount(P,node(P,w),y)-v0))
    def wire(self,P):
        if self._cache is not None:return self._cache
        return compact(self.literal_wire(P),self.L)
    def literal_wire(self,P):
        # Two exact key representations. Existing PPM context IDs
        # are immutable for this exact old state; absent contexts
        # remain literal keys. Sorting and duplicate support checked.
        ids=[];raw=[]
        for w,D in self.rows.items():
            p=node(P,w);z=u(len(D))+b"".join(u(y)+u(zig(v))for y,v in sorted(D.items()))
            (ids if p else raw).append((p if p else w,z))
        ids.sort();raw.sort();last=0;A=[]
        for p,z in ids:A.append(u(p-last)+z);last=p
        return b"RSD1"+u(len(ids))+b"".join(A)+u(len(raw))+b"".join(blob(w)+z for w,z in raw)
    @classmethod
    def read(cls,M,P,L,z,fields=None):
        if z.startswith(b"RSZ1"):
            R=Code(z);R.raw(4);n=R.uint();L.check(0,len(z)+2*n,"actual bounded lossless state decompression")
            Z=zlib.decompressobj();w=Z.decompress(R.raw(len(z)-R.i),n+1)
            if len(w)!=n or not Z.eof or Z.unused_data or Z.unconsumed_tail or not w.startswith((b"RSD1",b"RSB1")):
                raise ValueError("actual complete compressed semantic state")
            X=cls.read(M,P,L,w,fields);X.remember_wire(z);return X
        if z.startswith(b"RSB1"):
            if fields is None:raise ValueError("actual complete boundary count")
            X=boundary_read(M,P,L,z,fields);X.remember_wire(z);return X
        R=Code(z);X=cls(M,L)
        if R.raw(4)!=b"RSD1":raise ValueError("actual signed shared suffix state")
        # Reverse lookup only demanded IDs, not duplicate full trie.
        I={};p=0
        def row():
            D=tuple((R.uint(),unzig(R.uint()))for _ in range(R.uint()))
            if not D or any(v==0 for y,v in D)or tuple(sorted({y for y,v in D}))!=tuple(y for y,v in D):raise ValueError("actual canonical correction row")
            return D
        for _ in range(R.uint()):
            p+=R.uint()
            if not 1<=p<P.used or p in I:raise ValueError("actual unique context ID")
            I[p]=row()
        A=tuple((R.blob(),row())for _ in range(R.uint()))
        # No full raw training input. Walk immutable old trie once,
        # retaining only depth≤max admitted and actual demanded keys.
        todo=[(1,b"")];rooms=8
        while todo and I:
            L.check(1,X.named+rooms,"actual shared restore traversal")
            p,w=todo.pop();rooms-=8+len(w)
            D=I.pop(p,None)
            if D:
                for y,v in D:X.add(w,y,v)
            if len(w)<M.depths[-1]:
                for y,q in P.children(p):
                    rooms+=9+len(w);L.check(0,X.named+rooms,'actual restore stack extension');todo.append((q,bytes((y,))+w))
        if I:raise ValueError("actual context ID belongs to selected suffix")
        for w,D in A:
            if node(P,w)or w in X.rows:raise ValueError("actual orphan correction key")
            for y,v in D:X.add(w,y,v)
        for w in X.rows:X.raw(P,w) # complete local count nonnegativity
        finish(R,X.literal_wire(P));X.remember_wire(z);return X
    def receipt(self):return dict(rows=len(self.rows),cells=sum(map(len,self.rows.values())),named_payload=self.named,peak_named=self.peak,edits=self.edits)

def compact(z,L):
    # Standard DEFLATE lossless state representation, not a different law.
    # A complete raw codec is always admissible; keep compressed only
    # when actual complete encoded size is smaller. No compression prior.
    L.check(0,2*len(z),"actual state compression proposal")
    q=b"RSZ1"+u(len(z))+zlib.compress(z)
    L.check(0,len(z)+len(q),"actual state codec bytes")
    return min((z,q),key=lambda w:(len(w),w))

def boundary_wire(M,fields,L):
    # For dmax D, first/last D bytes and exact length suffice to
    # reconstruct every cross-boundary correction and every STOP count.
    # No interior bytes are stored when the two windows do not overlap.
    D=M.depths[-1];A=[b"RSB1"];n=4
    for w in fields:
        q=u(len(w))+(w if len(w)<=2*D else w[:D]+suffix(w,D))
        n+=len(q);L.check(1,n,"actual boundary-only continuation proposal");A.append(q)
    return b"".join(A)

def boundary_read(M,P,L,z,fields):
    if P.dropped or P.n>=1<<32:raise ValueError("actual boundary-only codec needs no-drop/no-wrap old state")
    R=Code(z)
    if R.raw(4)!=b"RSB1":raise ValueError("actual boundary state")
    X=Corrections(M,L);D=M.depths[-1];H=b"";N=0
    for _ in range(fields):
        n=R.uint();N+=n
        if n<=2*D:
            w=R.raw(n);a=w[:D];b=suffix(w,D)
        else:a=R.raw(D);b=R.raw(D)
        for i,y in enumerate(a):
            for d in M.depths:
                if i<d<=len(H):X.add(suffix(H,d),y,-1)
            H=suffix(H+bytes((y,)),D)
        if n>=D:H=b
        for d in M.depths:
            if n>=d:X.add(suffix(b,d),STOP,1)
    if R.i!=len(z)or N!=P.n or H!=suffix(P.h,D):raise ValueError("actual complete boundary chronology")
    for w in X.rows:X.raw(P,w)
    return X

def boundary_state(M,P,L,fields,*,owner_certified=False):
    """No-drop and no-count-wrap same-source continuation ONLY.
    Read each actual field's first/last max-depth bytes, not all bytes.
    P must be the verified fresh chronological old PPM final state.
    """
    if owner_certified is not True or P.dropped or P.n>=1<<32 or P.C!=M.C:raise ValueError("actual no-drop/no-wrap matched final PPM")
    X=Corrections(M,L);H=b"";D=M.depths[-1];N=0;m=0
    for w in fields:
        if type(w)is not bytes:raise ValueError("actual field bytes")
        N+=len(w);m+=1
        for i,y in enumerate(w[:D]):
            for d in M.depths:
                if i<d<=len(H):X.add(suffix(H,d),y,-1)
            H=suffix(H+bytes((y,)),D)
        if len(w)>=D:H=suffix(w,D)
        for d in M.depths:
            if len(w)>=d:X.add(suffix(w,d),STOP,1)
    if N!=P.n or H!=suffix(P.h,D):raise ValueError("actual same complete PPM chronology")
    for w in X.rows:X.raw(P,w)
    return X,m

class Reader:
    """Exact selected mixture. Both old shadow state and the signed
    correction state commit once, irrespective of sampled expert.
    Strict old reserve implies a.s. finite STOP under actual JML/ECF.
    """
    def __init__(self,M,L,*,old=None,X=None,extension_bound=False):
        self.M=M;self.L=L;self.old=old;self.X=X if X is not None else Corrections(M,L);self.poison=False
        try:
            if self.old is None:self.old=create_old(M,L);extension_bound=True
            self._old_identity=old_cp(self.old);self.external=self.B.R.external+(0 if extension_bound else len(M.wire())-len(M.old))
            self._check()
        except BaseException:self.close();raise
    @property
    def B(self):return inner_old(self.old)
    @property
    def P(self):return self.B.R.P
    @property
    def phase(self):return self.B.phase
    @property
    def offset(self):return len(self.B.R.prefix)
    def _check(self):
        if self.poison:raise Refused("actual shared suffix fail-stop")
        if self.X.M is not self.M or self.X.L is not self.L or self._old_identity!=self.M.old or self.P.C!=self.M.C or self.B.L is not self.L or not getattr(self.old,"valid",True):raise ValueError("actual shared old identity")
        self.B.R.external=self.external+self.X.named;self.B.R.ready()
    def _rows(self,y=None):
        self._check();H=self.P.h;A=[]
        for d,t in self.M.experts:
            if self.offset<d:A.append((t,None,0));continue
            if len(H)<d:raise ArithmeticError("actual same within-field suffix and global PPM history")
            h,n=self.X.raw(self.P,suffix(H,d),y);A.append((t,h,n))
        return tuple(A)
    def _mix(self,p,y,A):
        L=self.L;v=L.mul(self.M.prior,p)
        for t,h,n in A:v=L.add(v,L.mul(t,p if not n else F(h if type(h)is int else h.get(y,0),n)))
        return L.div(v,self.M.total)
    def probability(self,y):
        index(y,257);A=self._rows(y);return self._mix(self.old.probability(y),y,A)
    def law(self):
        A=self._rows();B=self.old.law();Q=tuple(self._mix(p,y,A)for y,p in enumerate(B))
        if min(Q)<0 or sum(Q)!=1:raise ArithmeticError("actual complete shared suffix law")
        self.L.check(len(Q),self.X.named+sum(16+qbytes(v)for v in Q),"actual shared suffix full law");return Q
    def observe(self,y):
        index(y,257);A=self._rows(y);P=self.P;D=self.X.before(P,self.offset,y);n=P.n
        try:
            self.B.R.external=self.external+self.X.named+sum(32+len(w)for w,v,k in D)+32*len(A)
            self.B.R.ready();p=self.old.observe(y)
            if self.P is not P or P.n!=n+int(y!=STOP):raise ArithmeticError("actual old observer commits once")
            q=self._mix(p,y,A);self.X.after(P,D,y);self._check();return q
        except BaseException:self.poison=True;raise
    def greedy(self):
        Q=self.law();return max(range(257),key=lambda i:(Q[i],-i))
    def step(self,entropy=randbits):
        Q=self.law()
        try:y=categorical(tuple(enumerate(Q)),self.L,entropy);return y,self.observe(y)
        except BaseException:self.poison=True;raise
    def generate(self,horizon,entropy=randbits):
        if type(horizon)is not int or horizon<0:raise ValueError("actual horizon")
        A=bytearray()
        while len(A)<horizon:
            y,q=self.step(entropy)
            if y==STOP:return bytes(A),True
            A.append(y)
        return bytes(A),False
    def snapshot(self):
        self._check()
        if self.offset:raise ValueError("actual committed field boundary")
        n=self.B.R.fields;s=None if isinstance(self.old,LocalReader)else self.old.snapshot()
        return trained_wire(self.M,n,self.P.wire(),role_state_wire(self.B.R.M,self.L),self.X.wire(self.P),s)
    @classmethod
    def restore(cls,w,L):
        R=Code(w)
        if R.raw(4)!=b"RST1":raise ValueError("actual trained shared suffix CP")
        M=Model.read(R.blob());n=R.uint();s=None if M.old==M.jml else R.uint();p,r,x=R.blob(),R.blob(),R.blob()
        finish(R,trained_wire(M,n,p,r,x,s));cp,n0,P,A,RC=old_decode(old_encode(M.jml,p,r,n),L)
        if cp!=M.jml or n0!=n or RC is not LocalReader:raise ValueError("actual shared shadow restore")
        X=Corrections.read(M,P,L,x,n);B=create_old(M,L,committed=A,ppm=P,fields=n,state=s)
        return cls(M,L,old=B,X=X,extension_bound=True)
    def close(self):
        self.poison=True
        if self.old is not None:
            self.B.R.poison=True
            if hasattr(self.old,"valid"):self.old.valid=False
            self.old=None
    def receipt(self):return dict(initial_bytes=len(self.M.wire()),corrections=self.X.receipt(),old=self.old.receipt(),limits=self.L.receipt(),poisoned=self.poison)

def trained_wire(M,n,p,r,x,state=None):
    if type(n)is not int or n<0:raise ValueError("actual completed fields")
    if M.old==M.jml:
        if state is not None:raise ValueError("actual pure local state")
        a=b""
    else:a=u(state)
    return b"RST1"+blob(M.wire())+u(n)+a+blob(p)+blob(r)+blob(x)
