"""Actual immutable LCP term packet, optional native full/dirty CPU.
Integer scalar execution only; exact source colors before any fitting.
Explicit named word capacity and full packet/operation prep receipts.
"""
import ctypes as C
from array import array
from pathlib import Path
from time import perf_counter,monotonic
from math import prod
from bisect import bisect_right
import sys
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from lcp_linked_execution import offsets,work

U=C.c_uint64;J=C.c_uint32;P=C.c_void_p;NIL=(1<<32)-1;U64=(1<<64)-1
class Node(C.Structure):_fields_=[("first",U)]+[(k,J)for k in ("arity","type","sig","pad")]
class Op(C.Structure):_fields_=[(k,U)for k in ("inputFirst","keyFirst","rowFirst","rowCount","coordFirst","outdim")]+[(k,J)for k in ("arity","outtype","kind","default","coordCount","pad")]
class Coord(C.Structure):_fields_=[("stride",U),("radix",U),("arg",J),("literal",J)]
class Packet(C.Structure):_fields_=[q for k,n in (("node","N"),("args","A"),("dims","T"),("op","K"),("inputs","I"),("keys","XN"),("values","V"),("coords","C"),("route","R"))for q in ((k,P),(n,U))]
class Change(C.Structure):_fields_=[("id",J),("value",J)]
class Stats(C.Structure):_fields_=[(k,U)for k in ("complete","reason","visited","operations","changed","work","heap_peak","bank_entries")]+[("seconds",C.c_double)]
assert (C.sizeof(Node),C.sizeof(Op),C.sizeof(Coord),C.sizeof(Packet),C.sizeof(Change),C.sizeof(Stats))==(24,72,24,144,8,72)
def ptr(x):return C.cast(x,P)
def info(x):return {k:getattr(x,k)for k,t in x._fields_}
def words(n):return (n+3)//4
def extent(n,size):
    if type(n)is not int or n<0 or n>U64 or n*size>sys.maxsize:raise Refused("actual native address extent")
    return n*size
def available(D):
    w=min(D.L.work-D.L.used,D.W.cap-D.W.n,U64)
    sec=min(D.L.deadline-monotonic(),D.W.end-perf_counter())
    if w<0 or sec<=0:raise Refused("actual remaining owner work/deadline")
    return w,sec
def result(D,rc,S,kind):
    work(D,int(S.work),kind)
    if rc==1:raise ValueError("actual native LCP packet validation")
    if rc or not S.complete:raise Refused("actual native LCP resource status "+str(info(S)))

class Source:
    """Exact source geometry independent candidate code/routes/axes.
    Python owner term DAG sealed and immutable for this lifetime.
    """
    def __init__(self,S):
        self.S=S;D=S.D;self.H=Arena(D.L);self.N=len(D.terms);self.A=sum(len(t.args)for t in D.terms);self.dirty_ready=False;self.ev=None;self.epoch=0;self.valid=False;t0=perf_counter()
        if not 1<=self.N<=NIL or len(S.routes.sig)>NIL:raise Refused("actual native uint32 term/signature extent")
        try:
            b=extent(self.N,24)+extent(self.A,4);self.H.add(words(b));self.node=(Node*self.N)();self.args=(J*self.A)();p=0
            for j,t in enumerate(D.terms):
                s=S.routes.term[j]
                if not 0<=t.type<NIL or len(t.args)>NIL or (t.op<0)!=(s<0):raise ValueError("actual source term representation")
                self.node[j]=Node(p,len(t.args),t.type,NIL if s<0 else s,0)
                for i in t.args:
                    if not 0<=i<j:raise ValueError("actual causal source term argument")
                    self.args[p]=i;p+=1
            if p!=self.A:raise AssertionError("actual complete source argument extent")
            work(D,self.N+self.A,"actual native term packet preparation");self.bytes=b;self.prep_seconds=perf_counter()-t0;self.valid=True
        except BaseException:self.close();raise
    def check(self):
        if not self.valid or not self.S.valid or not self.S.D.valid or not self.S.D.sealed:raise Refused("actual native source closed")
    def prepare_dirty(self):
        self.check()
        if self.dirty_ready:return
        S=self.S;D=S.D;E=sum(map(len,S.reverse));b=extent(self.N+1,8)+extent(E,4)+extent(self.N,16)
        self.H.add(words(b));t=perf_counter()
        try:
            O=(U*(self.N+1))();C0=(J*E)();B=(J*self.N)(*S.base_colors);M=(U*self.N)();V=(J*self.N)();p=0
            for i,A in enumerate(S.reverse):
                O[i]=p
                for j in A:
                    if not i<j<self.N:raise ValueError("actual reverse DAG incidence")
                    C0[p]=j;p+=1
            O[self.N]=p
            if p!=E:raise AssertionError("actual full reverse CSR")
            work(D,self.N+E,"actual native reverse/epoch packet preparation")
            self.reverse=O;self.cons=C0;self.E=E;self.base=B;self.marks=M;self.values=V;self.bytes+=b;self.dirty_ready=True;self.dirty_prep_seconds=perf_counter()-t
        except BaseException:self.H.drop(words(b));raise
    def prepare_events(self):
        self.check()
        if self.ev is not None:return self.ev
        D=self.S.D;E=D.events
        if E is None or len(E)!=D.n:raise ValueError("actual complete retained source events")
        n=extent(D.n,4);self.H.add(words(n))
        try:
            q=(J*D.n)()
            for j,i in enumerate(E):
                if not 0<=i<self.N:raise ValueError("actual source event term extent")
                q[j]=i
            work(D,D.n,"actual native event packet preparation");self.ev=q;self.bytes+=n;return q
        except BaseException:self.H.drop(words(n));raise
    def close(self):
        self.valid=False
        for k in ("node","args","reverse","cons","base","marks","values","ev"):
            if hasattr(self,k):setattr(self,k,None)
        self.H.close()

class Bank:
    """Only actual source-demanded physical op IDs become compact
    native execution slots. CP pricing/identity still original op IDs.
    Variable-arity overrides use actual lex tuples, not giant flat keys.
    """
    def __init__(self,S,M,R,H):
        self.S=S;self.M=M;self.H=H;D=S.D;t=perf_counter();offsets(M)
        T=len(M.types);used=tuple(sorted(set(R)));K=len(used);I=sum(len(M.ops[i].inputs)for i in used)
        V=sum(len(M.ops[i].rows)for i in used);A=sum(len(M.ops[i].rows)*len(M.ops[i].inputs)for i in used)
        Q=sum(len(M.ops[i].coords)for i in used);R0=len(R)
        if T>NIL or K>NIL or R0>NIL:raise Refused("actual native typed packet width")
        b=extent(T,8)+extent(K,72)+extent(I,4)+extent(V,4)+extent(A,4)+extent(Q,24)+extent(R0,4)+144
        H.add(words(b));self.dims=(U*T)(*(t.dim for t in M.types));self.op=(Op*K)();self.inputs=(J*I)();self.keys=(J*A)();self.values=(J*V)();self.coords=(Coord*Q)();self.route=(J*R0)()
        D0={i:j for j,i in enumerate(used)};ii=aa=vv=qq=0;quote=T+R0;call={}
        for j,i in enumerate(used):
            o=M.ops[i];dims=tuple(M.types[t].dim for t in o.inputs);k=len(dims);n=len(o.rows);c=len(o.coords)
            if k>NIL or c>NIL or not k:raise Refused("actual native operation arity width")
            if o.default is not None and (len(o.default.terms)!=1 or any(len(r.terms)!=1 for _,r in o.rows)):raise Refused("actual native deterministic op only")
            default=0 if o.default is None else o.default.terms[0][0]
            self.op[j]=Op(ii,aa,vv,n,qq,M.types[o.output].dim,k,o.output,int(o.default is None),default,c,0)
            for t0 in o.inputs:self.inputs[ii]=t0;ii+=1
            if o.default is not None:
                for p,r in o.rows:
                    x=[0]*k
                    for a in range(k-1,-1,-1):p,x[a]=divmod(p,dims[a])
                    if p:raise ValueError("actual flattened override extent")
                    for z in x:self.keys[aa]=z;aa+=1
                    self.values[vv]=r.terms[0][0];vv+=1
                call[i]=1+k+(1+k)*n.bit_length();quote+=1+k+n*(1+2*k)
            else:
                T0=tuple(M.types[t]for t in o.inputs);ends=[0]
                for t0 in T0:ends.append(ends[-1]+len(t0.axes))
                for z,d in zip(o.coords,M.types[o.output].axes):
                    if z&1:a=NIL;stride=0;v0=z//2
                    else:
                        p=z//2;a=bisect_right(ends,p)-1;r=p-ends[a]
                        stride=prod(T0[a].axes[r+1:]);v0=0
                    self.coords[qq]=Coord(stride,d,a,v0);qq+=1
                call[i]=1+k+c;quote+=1+k+c
        if (ii,aa,vv,qq)!=(I,A,V,Q):raise AssertionError("actual complete native operation packet")
        roots=len(S.D.terms)
        for j,i in enumerate(R):
            self.route[j]=D0[i];n=len(S.routes.post[j]);roots-=n;quote+=n*call[i]
        if roots<0:raise AssertionError("actual disjoint term signature postings")
        quote+=roots
        self.full_quote=quote;self.bytes=b;self.prep_seconds=perf_counter()-t
        work(D,T+K+I+A+V+Q+R0,"actual native demanded operation packet preparation")
        self.n=(T,K,I,A,V,Q,R0)
    def packet(self,P0):
        T,K,I,A,V,Q,R=self.n;return Packet(ptr(P0.node),P0.N,ptr(P0.args),P0.A,ptr(self.dims),T,ptr(self.op),K,ptr(self.inputs),I,ptr(self.keys),A,ptr(self.values),V,ptr(self.coords),Q,ptr(self.route),R)

class Native:
    def __init__(self,library):
        x=C.CDLL(str(Path(library).resolve()));self.x=x;self.sources={}
        def f(n,A):q=getattr(x,n);q.restype=C.c_int;q.argtypes=A;return q
        self.full=f("lcp_full",[C.POINTER(Packet),J,P,U,U,C.c_double,C.POINTER(Stats)])
        self.edit=f("lcp_dirty",[C.POINTER(Packet),J,P,P,P,U,P,U,P,P,U,P,U,U,U,C.c_double,C.POINTER(Stats)])
        self.gather_fn=f("lcp_gather",[P,U,P,P,U,P,P,U,P,U,C.c_double,C.POINTER(Stats)])
    def source(self,S):
        q=self.sources.get(id(S))
        if q is None:q=Source(S);self.sources[id(S)]=q
        if q.S is not S:raise ValueError("actual native source identity")
        q.check();return q
    def detach(self,S):
        q=self.sources.pop(id(S),None)
        if q is not None:q.close()
    def colors(self,S,M,R):
        D=S.D;P0=self.source(S);H=Arena(D.L);t=perf_counter()
        try:
            B=Bank(S,M,R,H);X=B.packet(P0);H.add(P0.N);Q=(J*P0.N)();w,sec=available(D);st=Stats()
            rc=self.full(C.byref(X),M.prior.terms[0][0],ptr(Q),P0.N,min(w,B.full_quote),sec,C.byref(st));result(D,rc,st,"actual native LCP full execution")
            if st.visited!=P0.N:raise ValueError("actual complete term colors")
            H.add(2*P0.N);C0=array("I");C0.frombytes(bytes(Q))
            if C0.itemsize!=4 or len(C0)!=P0.N:raise ValueError("actual native state ABI")
            return C0,dict(native=info(st),native_source_bytes=P0.bytes,native_source_prep=P0.prep_seconds,native_bank_bytes=B.bytes,native_bank_prep=B.prep_seconds,native_full_quote=B.full_quote,native_total_seconds=perf_counter()-t)
        finally:H.close()
    def delta(self,S,M,R,seeds):
        D=S.D;P0=self.source(S);P0.prepare_dirty();H=Arena(D.L);t=perf_counter()
        try:
            B=Bank(S,M,R,H);X=B.packet(P0);S0=tuple(sorted(seeds));H.add(len(S0));Q=(J*len(S0))(*S0)
            # Physical change vector 2 words and heap 1 word; maximum
            # supported equal cap under current named resource contract.
            cap=min(P0.N,(D.L.cells-D.L.live)//3)
            if len(S0)>cap:raise Refused("actual native initial dirty heap")
            H.add(3*cap);Y=(Change*cap)();P0.epoch+=1
            if P0.epoch>=1<<62:
                work(D,P0.N,"actual native epoch wrap reset");C.memset(ptr(P0.marks),0,8*P0.N);P0.epoch=1
            w,sec=available(D);st=Stats()
            rc=self.edit(C.byref(X),M.prior.terms[0][0],ptr(P0.base),ptr(P0.reverse),ptr(P0.cons),P0.E,ptr(Q),len(S0),ptr(P0.marks),ptr(P0.values),P0.epoch,ptr(Y),cap,cap,min(w,B.full_quote),sec,C.byref(st))
            result(D,rc,st,"actual native LCP linked dirty execution")
            if st.changed>cap or st.visited>P0.N:raise ValueError("actual complete dirty receipt")
            H.add(2*st.changed);V={};last=-1
            for i in range(st.changed):
                q=Y[i]
                if not last<q.id<P0.N or q.value==S.base_colors[q.id]:raise ValueError("actual sorted changed term output")
                V[q.id]=q.value;last=q.id
            return V,dict(native=info(st),native_source_bytes=P0.bytes,native_source_prep=P0.prep_seconds,native_dirty_prep=P0.dirty_prep_seconds,native_bank_bytes=B.bytes,native_bank_prep=B.prep_seconds,native_full_quote=B.full_quote,native_total_seconds=perf_counter()-t)
        finally:H.close()
    def trajectory(self,S,M,colors):
        D=S.D;P0=self.source(S);E=P0.prepare_events();H=Arena(D.L);t=perf_counter();O=offsets(M);T=len(O)
        try:
            H.add(4*T+P0.N+(2 if sys.byteorder=="little"else 3)*D.n);dims=(U*T)(*(z.dim for z in M.types));off=(U*T)(*O)
            if isinstance(colors,array)and colors.typecode=="I"and colors.itemsize==4:C0=(J*P0.N).from_buffer(colors)
            else:C0=(J*P0.N)(*colors)
            Q=(J*D.n)();w,sec=available(D);st=Stats()
            rc=self.gather_fn(ptr(P0.node),P0.N,ptr(dims),ptr(off),T,ptr(C0),ptr(E),D.n,ptr(Q),min(w,D.n+T),sec,C.byref(st));result(D,rc,st,"actual native chronological color gather")
            if st.visited!=D.n:raise ValueError("actual complete chronological trajectory")
            b=bytes(Q)
            if sys.byteorder!="little":q=array("I");q.frombytes(b);q.byteswap();b=q.tobytes()
            return b,dict(native_trajectory=info(st),native_trajectory_seconds=perf_counter()-t)
        finally:H.close()
