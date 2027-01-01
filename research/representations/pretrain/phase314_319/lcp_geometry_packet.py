"""Private immutable actual LCP Geometry packet (LCG1).

Columnar source incidence, no per-term RowStats, no old/raw replay.
Actual typed op/arity from exact neutral source CP, child CSR, public
content IDs and chronological event term IDs. Trusted owner receipt
plus complete file SHA authenticates already validated construction;
arbitrary bytes are not proof of historical reachability.
"""
from collections.abc import Sequence
from array import array
from hashlib import sha256,file_digest
from pathlib import Path
from time import perf_counter
import struct,mmap,os,tempfile,sys,json
from causal_native_package import u,blob,Reader as Code
from latent_rule_provenance import Arena
from joint_latent_parse import Refused
from latent_content_terms import Term,PublicValue

U64=(1<<64)-1
def width(v):
    if type(v)is not int or not 0<=v<=U64:raise Refused("actual geometry integer extent")
    return 1 if v<1<<8 else 2 if v<1<<16 else 4 if v<1<<32 else 8
def fmt(w):return {1:"B",2:"H",4:"I",8:"Q"}[w]
def cells(n):return (n+3)//4
def stamp(s):return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns
def charge(D,n,kind):D.L.charge(n);D.W.charge(n,kind=kind)
def token(v):
    if type(v)is not bytes or len(v)!=32:raise ValueError("actual SHA256 source/old/schedule/target binding token")
    return v
def new_array(w):
    a=array(fmt(w))
    if a.itemsize!=w:raise Refused("actual host integer packet ABI")
    return a

def public_wire(D):
    P=D.public
    if not P or P[0] is not None:raise ValueError("actual missing public root ID0")
    A=[];n=len(D.M.features)
    for p in P[1:]:
        if not isinstance(p,PublicValue)or len(p.features)!=n or type(p.y)is not int or not 0<=p.y<=256:raise ValueError("actual public source value")
        A.append(u(p.y))
        for w in p.features:
            if w is None:A.append(b"\0")
            elif type(w)is bytes:A.append(b"\1"+blob(w))
            else:raise ValueError("actual pure public feature type")
    return b"".join(A)

def header(M,bits,E,N,P,A,O,pb,s,o,k,t):
    return blob(M.wire())+u(bits)+u(E)+u(N)+u(P)+u(A)+u(O)+u(pb)+s+o+k+t

def write(D,path,*,schedule_token,target_token,owner_certified=False):
    """Actual sealed geometry-only source owner. Write once, atomic
    private publication, exact file hash returned for later restore.
    """
    if owner_certified is not True or not D.valid or not D.sealed or D.R or D.events is None or len(D.events)!=D.n or D.expected!=D.n or not D.n:
        raise ValueError("actual complete geometry-only source receipt")
    s,o,k,t=map(token,(D.source_token,D.old_token,schedule_token,target_token));M=D.M;N=len(D.terms);P=len(D.public);E=D.n;A=sum(len(x.args)for x in D.terms)
    if not N or not P:raise ValueError("actual complete typed source geometry")
    W=(width(len(M.ops)),width(A),width(N-1),width(P-1),max(4,width(N-1)))
    sizes=(N*W[0],(N+1)*W[1],A*W[2],(A+N-1)*W[3],E*W[4]);n=sum(sizes)
    H=Arena(D.L);start=perf_counter();tmp=None;p=Path(path)
    if p.exists():raise FileExistsError("actual private geometry output already exists")
    try:
        H.add(cells(n));op,off,args,content,events=(new_array(w)for w in W);off.append(0)
        for j,x in enumerate(D.terms):
            if j==0:
                if x.op!=-1 or x.type!=M.initial or x.args or x.content:raise ValueError("actual typed source root term")
                op.append(0)
            else:
                if not 0<=x.op<len(M.ops):raise ValueError("actual source operation ID")
                q=M.ops[x.op];v=len(q.inputs)
                if x.type!=q.output or len(x.args)!=v or len(x.content)!=v+1 or not 0<x.content[0]<P or any(not 0<=z<P for z in x.content):raise ValueError("actual enriched term signature")
                for z,ty in zip(x.args,q.inputs):
                    if not 0<=z<j or D.terms[z].type!=ty:raise ValueError("actual causal typed term argument")
                if getattr(D,"I",None) and D.I.get(x)!=j:raise ValueError("actual source term hash-cons identity")
                op.append(x.op+1);args.extend(x.args);content.extend(x.content)
            off.append(len(args));charge(D,1+len(x.args)+len(x.content),"actual private geometry encoding")
        if len(args)!=A or len(content)!=A+N-1:raise AssertionError("actual complete source CSR")
        H.add(cells((N+7)//8));B=bytearray((N+7)//8);O=0
        for i in D.events:
            if not 0<=i<N:raise ValueError("actual chronological source term incidence")
            j=i//8;b=1<<(i%8)
            if not B[j]&b:B[j]|=b;O+=1
            events.append(i)
        charge(D,E,"actual private chronological incidence encoding");H.drop(cells(len(B)));del B
        pub=public_wire(D);H.add(cells(len(pub)));z=header(M,D.bits,E,N,P,A,O,len(pub),s,o,k,t);H.add(cells(len(z)+12))
        prefix=b"LCG1"+struct.pack("<Q",len(z))+z;S=sha256()
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+".",suffix=".partial",delete=False)as f:
            tmp=Path(f.name)
            for q in (prefix,pub):f.write(q);S.update(q)
            for q in (op,off,args,content,events):
                if sys.byteorder!="little"and q.itemsize>1:q.byteswap()
                v=memoryview(q).cast("B")
                try:f.write(v);S.update(v)
                finally:v.release()
            f.flush()
        size=len(prefix)+len(pub)+n
        if tmp.stat().st_size!=size:raise ArithmeticError("actual complete geometry packet extent")
        os.link(tmp,p);tmp.unlink();tmp=None;D.packet_sha256=S.hexdigest()
        return dict(path=str(p),sha256=D.packet_sha256,bytes=size,source_token=s.hex(),old_token=o.hex(),schedule_token=k.hex(),target_token=t.hex(),model_sha256=sha256(M.wire()).hexdigest(),bits=D.bits,
                    events=E,terms=N,observed_terms=O,unique_public=P-1,argument_ids=A,widths=W,seconds=perf_counter()-start,
                    scope="private complete actual source geometry, no RowStats or raw training replay")
    finally:
        if tmp is not None and tmp.exists():tmp.unlink()
        H.close()

class Vector(Sequence):
    """Immutable little-endian stored scalar array. tobytes preserves
    exact source ABI even on different native endian."""
    def __init__(self,m,start,n,w):
        self.b=memoryview(m)[start:start+n*w];self.n=n;self.w=w
        self.v=self.b.cast(fmt(w))if sys.byteorder=="little"else None
    def __len__(self):return self.n
    def __getitem__(self,i):
        if isinstance(i,slice):return tuple(self[j]for j in range(*i.indices(self.n)))
        if i<0:i+=self.n
        if not 0<=i<self.n:raise IndexError(i)
        return self.v[i]if self.v is not None else struct.unpack_from("<"+fmt(self.w),self.b,i*self.w)[0]
    def __iter__(self):
        if self.v is not None:yield from self.v
        else:
            for (x,)in struct.iter_unpack("<"+fmt(self.w),self.b):yield x
    def tobytes(self):return self.b.tobytes()
    def close(self):
        if self.v is not None:self.v.release();self.v=None
        self.b.release()

class Terms(Sequence):
    def __init__(self,M,op,off,args,content):self.M=M;self.op=op;self.off=off;self.args=args;self.content=content
    def __len__(self):return len(self.op)
    def __getitem__(self,j):
        if isinstance(j,slice):return tuple(self[i]for i in range(*j.indices(len(self))))
        if j<0:j+=len(self)
        if not 0<=j<len(self):raise IndexError(j)
        p=self.op[j]
        if not j:return Term(self.M.initial,-1,(),())
        o=self.M.ops[p-1];a,b=self.off[j],self.off[j+1];c=a+j-1
        return Term(o.output,p-1,self.args[a:b],self.content[c:c+b-a+1])
    def close(self):
        for q in (self.op,self.off,self.args,self.content):q.close()

class Geometry:
    """Read-only source chart protocol, no mutable construction or
    term stats. Close after all source sessions/consumers."""
    def __init__(self,M,L,W):
        self.M=M;self.L=L;self.W=W;self.H=Arena(L);self.valid=False;self.sealed=False
        self.m=None;self.f=None;self.terms=None;self.events=None;self.public=();self.R={};self.counts={};self.raw=0;self.I={};self.P={};self.stack=[];self.meta=[];self.root=0;self.bins=False
    def summary(self):
        if not self.valid:raise Refused("actual closed private geometry")
        return dict(events=self.n,terms=len(self.terms),observed_terms=self.observed,unique_public=len(self.public)-1)
    def profile(self,*a,**k):raise ValueError("geometry-only source uses exact native head panel")
    def close(self):
        self.valid=self.sealed=False
        if self.terms is not None:self.terms.close();self.terms=None
        if self.events is not None:self.events.close();self.events=None
        self.public=()
        if self.m is not None:self.m.close();self.m=None
        if self.f is not None:self.f.close();self.f=None
        self.H.close()
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

def restore(path,M,L,W,receipt,*,source_token,old_token,schedule_token,target_token,owner_certified=False,validate_all=False):
    """Trusted exact prior publication. Owner holds file immutable through
    all borrowed mmap consumers. Verify complete bytes, CP and
    all source binding tokens. Full structural pass optional; packet
    alone does not prove chronology against unrelated raw."""
    if owner_certified is not True:raise ValueError("actual prior geometry publication receipt required")
    s,o,k,t=map(token,(source_token,old_token,schedule_token,target_token))
    for q,v in (("source_token",s),("old_token",o),("schedule_token",k),("target_token",t)):
        if receipt[q]!=v.hex():raise ValueError("actual geometry source receipt binding")
    D=Geometry(M,L,W);p=Path(path);start=perf_counter()
    try:
        f=p.open("rb");D.f=f;z=stamp(os.fstat(f.fileno()))
        if z[2]!=receipt["bytes"]or file_digest(f,"sha256").hexdigest()!=receipt["sha256"]or stamp(os.fstat(f.fileno()))!=z:raise ValueError("actual immutable geometry file identity")
        D.H.add(cells(z[2]));m=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ);D.m=m
        if len(m)<12 or m[:4]!=b"LCG1":raise ValueError("actual private geometry tag")
        h=struct.unpack_from("<Q",m,4)[0]
        if h>len(m)-12:raise ValueError("actual geometry header extent")
        R=Code(m[12:12+h]);cp=R.blob();bits,E,N,P,A,O,pb=(R.uint()for _ in range(7));b=R.raw(128)
        if R.i!=len(R.z)or cp!=M.wire()or b!=s+o+k+t or not N or not P or not E or bits<2 or O>min(N,E):raise ValueError("actual complete typed geometry header")
        if (E,N,O,P-1,bits)!=(receipt["events"],receipt["terms"],receipt["observed_terms"],receipt["unique_public"],receipt["bits"])or sha256(cp).hexdigest()!=receipt["model_sha256"]:raise ValueError("actual geometry receipt extent")
        widths=(width(len(M.ops)),width(A),width(N-1),width(P-1),max(4,width(N-1)))
        if tuple(receipt["widths"])!=widths or receipt["argument_ids"]!=A:raise ValueError("actual geometry integer layout")
        sizes=(N,(N+1),A,A+N-1,E);end=12+h+pb+sum(n*w for n,w in zip(sizes,widths))
        if end!=len(m):raise ValueError("actual packed geometry payload extent")
        D.H.add(cells(pb)+P);Q=Code(m[12+h:12+h+pb]);F=[None]
        for _ in range(P-1):
            y=Q.uint();U=[]
            if y>256:raise ValueError("actual observed public symbol")
            for j in M.features:
                a=Q.raw(1)[0]
                if a not in (0,1):raise ValueError("actual feature availability encoding")
                U.append(Q.blob()if a else None)
            F.append(PublicValue(tuple(U),y))
        if Q.i!=len(Q.z):raise ValueError("actual complete public payload")
        D.public=tuple(F);a=12+h+pb;V=[]
        try:
            for n,w in zip(sizes,widths):V.append(Vector(m,a,n,w));a+=n*w
            D.terms=Terms(M,*V[:4]);D.events=V[4]
        except BaseException:
            for q in V:q.close()
            D.terms=None;D.events=None;raise
        op,off,args,content,events=V
        if op[0] or off[0]or off[1]or off[N]!=A:raise ValueError("actual source root/CSR")
        D.bits=bits;D.S=1<<bits;D.n=D.expected=E;D.observed=O;D.source_token=s;D.old_token=o;D.schedule_token=k;D.target_token=t
        if validate_all:
            for j in range(1,N):
                a=op[j]
                if not 1<=a<=len(M.ops)or not off[j]<=off[j+1]<=A:raise ValueError("actual typed term row")
                x=D.terms[j];q=M.ops[x.op]
                if len(x.args)!=len(q.inputs)or len(x.content)!=len(x.args)+1 or not 0<x.content[0]<P or any(not 0<=v<P for v in x.content):raise ValueError("actual complete content arguments")
                for i,ty in zip(x.args,q.inputs):
                    if not 0<=i<j or D.terms[i].type!=ty:raise ValueError("actual typed causal argument")
                charge(D,1+len(x.args)+len(x.content),"actual full geometry validation")
            H=Arena(L)
            try:
                H.add(cells((N+7)//8));B=bytearray((N+7)//8);count=0
                for i in events:
                    if not 0<=i<N:raise ValueError("actual source event")
                    a,b=divmod(i,8)
                    if not B[a]>>b&1:B[a]|=1<<b;count+=1
                if count!=O:raise ValueError("actual observed term count")
                charge(D,E,"actual full event validation")
            finally:H.close()
        if stamp(os.fstat(f.fileno()))!=z or stamp(p.stat())!=z:raise ValueError("actual geometry changed during restore")
        charge(D,cells(z[2])+P,"actual private geometry hash/restore")
        D.valid=D.sealed=True;D.restore_seconds=perf_counter()-start;D.packet_sha256=receipt["sha256"];return D
    except BaseException:D.close();raise

def reference_receipt(path,D,geometry_receipt,cp,colors,raw,paid,*,owner_certified=False):
    """Actual already-scored point, not fit/quality claim. Exact tick
    pairs from independently decoded source point, not rounded floats."""
    if owner_certified is not True or not D.valid or not D.sealed or getattr(D,'packet_sha256',None)!=geometry_receipt['sha256'] or len(colors)!=4*D.n or len(raw)!=2 or len(paid)!=2 or any(type(x)is not int for x in (*raw,*paid))or raw[0]>raw[1]or paid[0]>paid[1]:raise ValueError("actual complete exact reference point")
    fee=8*D.S*(len(cp)-len(D.M.old))
    if tuple(paid)!=tuple(x-fee for x in raw):raise ValueError('actual physical reference CP tariff')
    R=dict(geometry_sha256=geometry_receipt["sha256"],source_token=D.source_token.hex(),old_token=D.old_token.hex(),cp_sha256=sha256(cp).hexdigest(),cp_bytes=len(cp),colors_sha256=sha256(colors).hexdigest(),colors_bytes=len(colors),bits=D.bits,events=D.n,raw=list(raw),paid=list(paid),complete=True)
    p=Path(path)
    with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+'.',suffix='.partial',mode='w',delete=False)as f:
        z=Path(f.name);json.dump(R,f,indent=2)
    try:os.link(z,p)
    finally:z.unlink()
    return R

def bind_reference(D,R,geometry_receipt,cp,colors,*,owner_certified=False):
    if owner_certified is not True or not D.valid or not D.sealed or not R["complete"]or getattr(D,'packet_sha256',None)!=geometry_receipt['sha256'] or R["geometry_sha256"]!=geometry_receipt["sha256"]or R["source_token"]!=D.source_token.hex()or R["old_token"]!=D.old_token.hex()or R["bits"]!=D.bits or R["events"]!=D.n or R["cp_bytes"]!=len(cp)or R["cp_sha256"]!=sha256(cp).hexdigest()or R["colors_bytes"]!=len(colors)or R["colors_sha256"]!=sha256(colors).hexdigest()or len(colors)!=4*D.n:raise ValueError("actual same exact prior source reference")
    raw=tuple(R['raw']);paid=tuple(R['paid']);fee=8*D.S*(len(cp)-len(D.M.old))
    if len(raw)!=2 or len(paid)!=2 or any(type(x)is not int for x in (*raw,*paid))or raw[0]>raw[1]or paid!=tuple(x-fee for x in raw):raise ValueError('actual exact reference physical point ticks')
    return dict(cp=cp,raw=raw,paid=paid,complete=True)
