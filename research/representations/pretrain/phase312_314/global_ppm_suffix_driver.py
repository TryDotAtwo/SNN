"""ROOT ONLY: one actual Phase308 target-ledger replay, correction-free
global stored PPM empirical depth experts. No raw/role replay besides
the one real causal old PPM update needed to reconstruct stored counts.
"""
import ctypes as C,time,json,sys,hashlib,os,mmap,tempfile,resource,shutil
from pathlib import Path
from contextlib import ExitStack,contextmanager
from fractions import Fraction as F
from native_positive_prefix import Lib,NativePPM,U,J,P,ptr
from jmr_online import Limits,Refused,PPMConfig
from joint_latent_parse import Refused as SourceRefused
from causal_native_package import Reader as Code
from causal_evidence_checkpoint import Checkpoint
from raw_graph_language import base_jml
from phase194_joint_local import read_jml
from raw_graph_rate_panel import stamp,bind_column,mapped
from shared_ppm_suffix_driver import score
from global_ppm_suffix import Model,Reader,trained_wire

class Column(C.Structure):_fields_=[(k,U)for k in ("active","hit","miss","neutral")]
class Stats(C.Structure):_fields_=[(k,U)for k in ("events","bytes","stops","cols","visits","complete","reason")]+[("seconds",C.c_double)]
assert C.sizeof(Column)==32 and C.sizeof(Stats)==64

def info(s):return {k:getattr(s,k)for k,t in s._fields_}
def digest(p):
    with open(p,"rb")as f:return hashlib.file_digest(f,"sha256").hexdigest()

@contextmanager
def source_map(row,n,deadline):
    p=Path(row["path"])
    if row["bytes"]!=n:raise ValueError("actual full aligned source packet extent")
    with p.open("rb")as f:
        s=stamp(os.fstat(f.fileno()))
        if s[2]!=n or hashlib.file_digest(f,"sha256").hexdigest()!=row["sha256"]or stamp(os.fstat(f.fileno()))!=s or time.perf_counter()>=deadline:raise ValueError("actual immutable source packet identity/deadline")
        with mmap.mmap(f.fileno(),0,access=mmap.ACCESS_COPY)as m:yield m
        if stamp(os.fstat(f.fileno()))!=s or stamp(p.stat())!=s:raise ValueError("actual immutable target ledger changed")

class Output:
    def __init__(self,path,n):
        self.path=Path(path);self.n=n;self.tmp=None;self.f=None;self.m=None;self.published=False
        if self.path.exists():raise FileExistsError("actual private ratio output exists")
        try:
            self.f=tempfile.NamedTemporaryFile(dir=self.path.parent,prefix=self.path.name+".",suffix=".partial",delete=False)
            self.tmp=Path(self.f.name);self.f.truncate(n);self.f.flush();self.m=mmap.mmap(self.f.fileno(),n,access=mmap.ACCESS_WRITE)
        except BaseException:self.close();raise
    def finish(self):
        self.m.flush();self.m.close();self.m=None;self.f.close();self.f=None
        sha=digest(self.tmp);os.link(self.tmp,self.path);self.published=True;self.tmp.unlink();return sha
    def close(self):
        if self.m is not None:self.m.close();self.m=None
        if self.f is not None:self.f.close();self.f=None
        if self.tmp is not None and self.tmp.exists():self.tmp.unlink()
    def discard(self):
        self.close()
        if self.published and self.path.exists():self.path.unlink()

def collect(manifest,oldpath,oldstate,lib,seconds,bytes_cap,out,requested=None):
    start=time.perf_counter();X=json.loads(Path(manifest).read_text());B=Path(oldpath).read_bytes();E=Checkpoint.read(Path(oldstate).read_bytes());b=X["binding"];N=X["events"]
    if sys.byteorder!="little"or b["old_sha256"]!=hashlib.sha256(B).hexdigest()or E.cp!=B or E.mode or E.fields!=b["fields"]or b["events"]!=N or X["old_state"]["ambiguous_old_states"]!=0:
        raise ValueError("actual complete same old/source ledger")
    C0=PPMConfig.read(read_jml(base_jml(B))[0]);D=tuple(range(C0.depth+1))if requested is None else tuple(requested)
    if not D or tuple(sorted(set(D)))!=D or any(type(d)is not int or not 0<=d<=C0.depth for d in D):raise ValueError("actual declared old suffix depths")
    K=len(D);size=32*N*K;parent=Path(out).parent
    if size>shutil.disk_usage(parent).free:raise Refused("actual complete ratio disk capacity")
    q=Code(E.old_ppm);physical=12*q.uint()
    remain=start+seconds-time.perf_counter()
    if remain<=0:raise Refused("actual source preparation wall")
    L=Limits(bytes_cap,2**22,sys.maxsize,remain);L.at(34*N+size+len(E.old_ppm)+len(E.old_role)+len(B)+32*K)
    V=Lib(lib);S=Stats();C1=(Column*K)();D0=(J*K)(*D);O=[];success=False;native_seconds=0
    try:
        with ExitStack()as F0:
            y=F0.enter_context(source_map(X["columns"]["y"],2*N,start+seconds));v=F0.enter_context(source_map(X["columns"]["inverse"],32*N,start+seconds))
            P0=F0.enter_context(NativePPM(V,C0,L,physical_bytes=physical))
            for d in D:O.append(Output(f"{out}.depth{d}.private.bin",32*N))
            f=V.x.gs_replay;f.restype=C.c_int;f.argtypes=[P,P,P,U,P,U,P,P,U,C.c_double,C.POINTER(Stats)]
            A=[C.c_char.from_buffer(z.m)for z in O];a=(P*K)(*(C.addressof(z)for z in A));Y=C.c_char.from_buffer(y);I=C.c_char.from_buffer(v)
            # Actual maximum raw count row support 256, one pass.
            # Old PPM context path/transaction visits separately traced.
            work=N*(1+K*257);remain=start+seconds-time.perf_counter()
            try:
                t=time.perf_counter();rc=f(P0.ptr,C.byref(Y),C.byref(I),N,ptr(D0),K,ptr(a),ptr(C1),work,remain,C.byref(S));native_seconds=time.perf_counter()-t
            finally:del Y,I,A
            if rc or not S.complete or S.events!=N or S.bytes!=b["bytes"]or S.stops!=b["fields"]or S.cols!=K:raise Refused("actual explicit incomplete native replay "+str(info(S)))
            old=P0.receipt();pp=P0.wire()
            if pp!=E.old_ppm:raise ArithmeticError("actual independently identical final old PPM state")
        rows=[]
        for j,(d,z)in enumerate(zip(D,O)):
            h=info(C1[j])
            if h["hit"]+h["miss"]!=h["active"]or h["active"]>N:raise ArithmeticError("actual full column chronology")
            sha=z.finish();rows.append(dict(path=str(z.path),records=N,bytes=32*N,sha256=sha,group=[j],phases=3,depth=d,**h))
        R=dict(scope="actual complete global stored empirical byte-only PPM experts + old reserve; STOP0 when active, empty row old; DISTINCT law from local RSP1",complete=True,
               binding=b,source_manifest_sha256=digest(Path(manifest)),old_state_sha256=hashlib.sha256(E.wire()).hexdigest(),
               events=N,depths=list(D),features=[dict(tag=0,args=[d],namespace=j)for j,d in enumerate(D)],
               columns=rows,old_ppm=old,native=info(S),native_seconds=native_seconds,packet_bytes=size,
               seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        p=Path(out+".columns.private.json")
        with tempfile.NamedTemporaryFile(dir=p.parent,prefix=p.name+".",suffix=".partial",mode="w",delete=False)as f:
            q=Path(f.name);json.dump(R,f,indent=2)
        try:os.link(q,p)
        finally:q.unlink()
        success=True;return R
    finally:
        for z in O:
            if success:z.close()
            else:z.discard()

def finalize(manifest,fit,oldstate,jointlib,seconds,bytes_cap,out):
    start=time.perf_counter();X=json.loads(Path(manifest).read_text());V=json.loads(Path(fit).read_text());E=Checkpoint.read(Path(oldstate).read_bytes());B=E.cp
    if not X["complete"]or X["binding"]["old_sha256"]!=hashlib.sha256(B).hexdigest()or X["old_state_sha256"]!=hashlib.sha256(E.wire()).hexdigest()or V["events"]!=X["events"]:raise ValueError("actual same complete source and frozen old state")
    J=V["selected_group_indices"];W=V["weights"];N=X["events"]
    if len(W)!=len(J)+1 or len(set(J))!=len(J):raise ValueError("actual complete fixed point support")
    Z=tuple(sorted((X["columns"][j]["depth"],t,j)for j,t in zip(J,W[1:])if t));M=Model.make(B,W[0],tuple((d,t)for d,t,j in Z))
    if isinstance(M,bytes):return dict(complete=True,scope="candidate numerical point collapses exact old law, zero extra code/state",paid_initial_bits=[0,0],paid_trained_bits=[0,0])
    cp=M.wire();M=Model.read(cp);state=trained_wire(M,E.fields,E.old_ppm,E.old_role,E.state)
    rows=tuple(bind_column(X["columns"][j],start+seconds)for d,t,j in Z)
    with ExitStack()as S:
        maps=tuple(S.enter_context(mapped(r))for r in rows);q,r=score(maps,M,jointlib,N,24,start+seconds-time.perf_counter())
    raw=[v/(1<<24)for v in q]
    if raw[0]>V["raw_point_bits"][1]or raw[1]<V["raw_point_bits"][0]:raise ArithmeticError("actual same exact physical point")
    remain=start+seconds-time.perf_counter();outer=len(state)+len(E.old_ppm)+len(E.old_role)+len(cp)
    if remain<=0 or outer>=bytes_cap:raise Refused("actual full portable verification resources")
    L=Limits(bytes_cap-outer,2**22,sys.maxsize,remain);R=Reader.restore(state,L)
    try:
        if R.snapshot()!=state:raise ArithmeticError("actual zero-extra-state portable roundtrip")
        # Actual restored state, no next data or hidden sampled event.
        # Independently construct full proper row from same old stored
        # counts and verify decoder's actual 257-output law.
        P0=R.P;D=P0.path();old=R.old.law();Q=[M.prior*p for p in old]
        for d,t in M.experts:
            U0=dict(P0.counts(D[d],0))if d<len(D)else {};n=sum(U0.values())
            Q=[q+t*(F(U0.get(y,0),n)if n else b0)for y,(q,b0)in enumerate(zip(Q,old))]
        Q=tuple(q/M.total for q in Q)
        if Q!=R.law()or min(Q)<0 or sum(Q)!=1 or Q[256]<=0 or R.snapshot()!=state:raise ArithmeticError("actual decoded complete raw byte/STOP law")
        receipt=R.receipt()
    finally:R.close()
    for path,data in ((out+".initial.private.bin",cp),(out+".trained.private.bin",state)):
        with open(path,"xb")as f:f.write(data)
    f0=8*(len(cp)-len(B));f1=8*(len(state)-len(E.wire()))
    R0=dict(scope="actual decoded fixed global empirical byte-depth mixture, exact same TRAIN target score; zero extra mutable state; heldout not evaluated",
       complete=True,binding=X["binding"],weights=[M.prior,*[t for d,t in M.experts]],depths=M.depths,events=N,
       raw_bits=raw,initial_bytes=len(cp),old_initial_bytes=len(B),initial_extra_bits=f0,paid_initial_bits=[x-f0 for x in raw],
       trained_bytes=len(state),old_trained_bytes=len(E.wire()),trained_extra_bits=f1,paid_trained_bits=[x-f1 for x in raw],
       initial_sha256=hashlib.sha256(cp).hexdigest(),trained_sha256=hashlib.sha256(state).hexdigest(),
       full_restored_row_parity=True,restore=receipt,score=r,source_seconds=X["seconds"],fit_seconds=V["seconds"],
       finalize_seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+".json").write_text(json.dumps(R0,indent=2));return R0

if __name__=="__main__":
    a=sys.argv[1:]
    if not a:raise SystemExit("collect|finalize")
    if a[0]=="collect"and len(a)in(8,9):
        fn=lambda:collect(*a[1:5],float(a[5]),int(a[6]),a[7],None if len(a)==8 else tuple(map(int,a[8].split(","))))
        out=a[7]
    elif a[0]=="finalize"and len(a)==8:
        fn=lambda:finalize(*a[1:5],float(a[5]),int(a[6]),a[7]);out=a[7]
    else:raise SystemExit("collect target-ledger old-cp old-ECI lib seconds bytes-cap output-prefix [depths-csv]; finalize columns-manifest fit old-ECI joint-lib seconds bytes-cap output-prefix")
    try:R=fn()
    except (Refused,SourceRefused) as e:
        R=dict(complete=False,scope="explicit resource refusal, no complete source/state claim",reason=str(e));Path(out+".json").write_text(json.dumps(R,indent=2))
    print(json.dumps(R,indent=2))
