"""ROOT ONLY actual same-law native shared suffix verification.
No role/grammar replay, no new rate fitting. Compare every selected
source ratio to independently acquired Phase304 complete columns,
replay the exact native PPM once, and verify final old continuation.
"""
import ctypes as C,json,sys,time,hashlib,resource,struct
from pathlib import Path
from contextlib import ExitStack
from native_positive_prefix import Lib,NativePPM,U,J,P,ptr,info
from jmr_online import Limits,PPMConfig,PPM,Refused
from causal_native_package import Reader as Code
from causal_evidence_checkpoint import Checkpoint
from raw_graph_language import STOP
from raw_graph_old_mass import masses
from raw_graph_rate_panel import bind_column,mapped,ratio_box,signed
from natural_raw_graph_admission_driver import source
from shared_ppm_suffix import Model,Reader,boundary_state,boundary_wire,compact,trained_wire
from phase305_graph_joint_rate import Out,Receipt

class Pair(C.Structure):_fields_=[("h",U),("n",U)]
class Stats(C.Structure):_fields_=[(k,U)for k in ("fields","bytes","events","rows","cells","named","peak","visits","complete","poison")]
assert C.sizeof(Pair)==16 and C.sizeof(Stats)==80

class SharedNative:
    def __init__(self,M,L,lib,old,*,cap,work):
        self.M=M;self.L=L;self.old=old;self.ptr=None;self.cap=cap
        if not isinstance(old,NativePPM)or old.lib is not lib or old.C!=M.C or old.receipt()["n"] or old.receipt()["dropped"]:raise ValueError("actual fresh native shared PPM")
        def f(n,res,A):
            q=getattr(lib.x,n);q.restype=res;q.argtypes=A;return q
        self.open=f("ss_open",P,[P,U,U,U,C.POINTER(C.c_int)])
        self.close_fn=f("ss_close",None,[P]);self.info=f("ss_info",C.c_int,[P,C.POINTER(Stats)])
        self.feed_fn=f("ss_field",C.c_int,[P,P,P,U,P,U,C.c_double])
        self.L.check(0,old.named+old.scratch+cap+4*len(M.depths),"actual combined old/native suffix capacity")
        D=(J*len(M.depths))(*M.depths);e=C.c_int()
        self.ptr=self.open(ptr(D),len(D),cap,work,C.byref(e))
        if not self.ptr:lib.check(e.value or 1)
    def receipt(self):
        Q=Stats();self.old.lib.check(self.info(self.ptr,C.byref(Q)));return info(Q)
    def feed(self,w):
        if type(w)is not bytes:raise ValueError("actual raw observed field")
        n=(len(w)+1)*len(self.M.depths);r=self.receipt()
        self.L.check(0,self.old.named+self.old.scratch+self.cap+16*n+len(w),"actual native field count output")
        out=(Pair*n)();remain=self.L.end-time.perf_counter()
        if remain<=0:raise Refused("actual native remaining wall")
        self.old.lib.check(self.feed_fn(self.ptr,self.old.ptr,C.c_char_p(w),len(w),ptr(out),n,remain))
        q=self.receipt()
        if not q["complete"]or q["fields"]!=r["fields"]+1 or q["events"]!=r["events"]+len(w)+1:raise ValueError("actual complete native field receipt")
        return out
    def close(self):
        if self.ptr:self.close_fn(self.ptr);self.ptr=None
    def __enter__(self):return self
    def __exit__(self,*a):self.close()

def depth(M,row):
    if row["phases"]!=3:raise ValueError("actual all-phase suffix control")
    D=row["group"]
    if not D:return 0
    if len(D)!=1:raise ValueError("actual single suffix feature")
    f=M["features"][D[0]]
    if f["tag"]!=0 or len(f["args"])!=1:raise ValueError("actual native suffix feature")
    return f["args"][0]

def score(maps,M,jointlib,N,bits,remain):
    A=[C.c_char.from_buffer(m)for m in maps];K=len(A);P=Out();T=Receipt()
    try:
        f=C.CDLL(str(Path(jointlib).resolve())).raw_graph_joint_point
        f.argtypes=[C.POINTER(C.c_void_p),C.POINTER(U),U,U,C.c_uint,U,C.c_double,C.POINTER(Out),C.POINTER(Receipt)]
        f.restype=C.c_int;a=(C.c_void_p*K)(*(C.addressof(z)for z in A));w=(U*(K+1))(M.prior,*(t for d,t in M.experts))
        quote=N*((K+1)*12+4*bits+8);rc=f(a,w,N,K,bits,quote,remain,C.byref(P),C.byref(T))
        if rc or not T.complete or T.records!=N or T.columns!=K:raise Refused("actual complete independent priced point refusal")
        return (signed(P.raw_lo),signed(P.raw_hi)),info(T)
    finally:del A

def main(manifest,fit,oldcp,oldstate,lib,jointlib,seconds,bytes_cap,correction_cap,work,out):
    start=time.perf_counter();A,pbi,rli,binding=source();B=Path(oldcp).read_bytes();binding.update(old_sha256=hashlib.sha256(B).hexdigest(),old_bytes=len(B))
    F=json.loads(Path(fit).read_text());C0=json.loads(Path(manifest).read_text());E=Checkpoint.read(Path(oldstate).read_bytes())
    if C0["binding"]!=binding or not C0["complete"]or C0["reset"]!=0 or E.cp!=B or E.mode or E.fields!=binding["fields"]or F["control"]!="suffix"or F["events"]!=binding["events"]:raise ValueError("actual same complete owner source, old and fitted suffix receipt")
    J=F["selected_group_indices"];W=F["weights"];N=binding["events"]
    if len(W)!=len(J)+1 or len(set(J))!=len(J):raise ValueError("actual complete fixed point tickets")
    R0=tuple(C0["columns"][i]for i in J);D=tuple(depth(C0,r)for r in R0)
    I=tuple(sorted((d,t,r)for d,t,r in zip(D,W[1:],R0)if t));M=Model.make(B,W[0],tuple((d,t)for d,t,r in I))
    cp=M.wire();M=Model.read(cp) # independently decoded physical law
    if M.depths!=tuple(d for d,t,r in I):raise ValueError("actual decoded point support")
    T=tuple(bind_column(r,start+seconds)for d,t,r in I);bits=24
    if any(r["records"]!=N for r in T):raise ValueError("actual selected source packet extent")
    # Old physical allocation from actual already verified final old
    # state's used extent (not an arbitrary future semantic capacity).
    K=Code(E.old_ppm);physical=12*K.uint()
    last=seconds-(time.perf_counter()-start)
    if last<=0:raise Refused("actual source preparation wall")
    L=Limits(bytes_cap,2**22,sys.maxsize,last);outer=len(pbi)+len(rli)+len(E.old_ppm)+len(E.old_role)+sum(len(w)for ab in A for w in ab)+32*N*len(T);L.at(outer)
    V=Lib(lib);q=0;fields=0;native_seconds=compare_seconds=0;stats={}
    with ExitStack() as S:
        P0=S.enter_context(NativePPM(V,M.C,L,physical_bytes=physical))
        X=S.enter_context(SharedNative(M,L,V,P0,cap=correction_cap,work=work))
        maps=tuple(S.enter_context(mapped(r))for r in T);old_iter=iter(masses(A,B,pbi,rli,owner_certified=True,stats=stats))
        for i,ab in enumerate(A):
            for j,w in enumerate(ab):
                t=time.perf_counter();H=X.feed(w);native_seconds+=time.perf_counter()-t;t=time.perf_counter();a=next(old_iter)
                if a[:2]!=(i,j)or len(a[2])!=len(w)+1:raise ValueError("actual same paired old mass chronology")
                for k,p in enumerate(a[2]):
                    for l,m in enumerate(maps):
                        v=H[k*len(maps)+l]
                        if ratio_box(p,int(v.h),int(v.n))!=struct.unpack_from("<QqQq",m,32*q):
                            raise ArithmeticError("actual independent suffix count ratio mismatch at event "+str(q)+" depth "+str(M.depths[l]))
                    q+=1
                fields+=1;compare_seconds+=time.perf_counter()-t;L.check(0)
        if next(old_iter,None)is not None or q!=N or fields!=E.fields:raise ValueError("actual complete decoded source parity")
        native_receipt=X.receipt();ppm_receipt=P0.receipt();p=P0.wire()
        if p!=E.old_ppm or ppm_receipt["dropped"] or ppm_receipt["n"]!=binding["bytes"] or native_receipt["events"]!=N:raise ArithmeticError("actual exact independently matched final old PPM")
        t=time.perf_counter();point,score_receipt=score(maps,M,jointlib,N,bits,start+seconds-time.perf_counter());score_seconds=time.perf_counter()-t
    raw=tuple(x/(1<<bits)for x in point)
    if raw[0]>F["raw_point_bits"][1]or raw[1]<F["raw_point_bits"][0]:raise ArithmeticError("actual same complete physical source score")
    t=time.perf_counter();outer-=32*N*len(T);L.at(outer+len(p));P=PPM.read(M.C,L,p);L.at(outer+len(p)+P.named)
    X,n=boundary_state(M,P,L,(w for ab in A for w in ab),owner_certified=True)
    if n!=fields or len(X.rows)!=native_receipt["rows"]or sum(map(len,X.rows.values()))!=native_receipt["cells"]:raise ArithmeticError("actual independent correction state geometry")
    lit=X.literal_wire(P);agg=compact(lit,L);boundary=boundary_wire(M,(w for ab in A for w in ab),L);bzip=compact(boundary,L)
    x=min((agg,bzip),key=lambda z:(len(z),z));code_sizes=dict(aggregate_raw=len(lit),aggregate_selected=len(agg),boundary_raw=len(boundary),boundary_selected=len(bzip))
    state=trained_wire(M,n,p,E.old_role,x,E.state);corr_receipt=X.receipt();actual_rows=X.rows
    # Keep only the actual comparison state/row dictionary through restore.
    # Explicit additional caller packet reservation, not an RSS claim.
    del A,pbi,rli,old_iter,P,X,lit,agg,boundary,bzip
    remain=start+seconds-time.perf_counter();reserve=len(state)+len(p)+len(E.old_ppm)+len(E.old_role)+corr_receipt['named_payload']
    if remain<=0 or reserve>=bytes_cap:raise Refused('actual full checkpoint verification resources')
    L2=Limits(bytes_cap-reserve,2**22,sys.maxsize,remain)
    # Complete trained continuation with actual same old observer state,
    # exact independent correction support; no raw replay on restore.
    Q=Reader.restore(state,L2)
    try:
        if Q.snapshot()!=state:raise ArithmeticError("actual portable trained suffix roundtrip")
        if Q.X.wire(Q.P)!=x or Q.X.rows!=actual_rows:raise ArithmeticError("actual same shared correction state")
        receipt=Q.receipt()
    finally:Q.close()
    state_seconds=time.perf_counter()-t
    for path,data in ((out+".initial.private.bin",cp),(out+".trained.private.bin",state)):
        with open(path,"xb")as z:z.write(data)
    init_fee=8*(len(cp)-len(B));state_fee=8*(len(state)-len(E.wire()))
    R=dict(scope="actual complete independently decoded shared suffix same-law source point, all selected R32 ratios match old direct tables, no new fit or heldout; final state incremental tariff separately",
      complete=True,binding=binding,weights=[M.prior,*[v for d,v in M.experts]],depths=M.depths,events=N,
      raw_bits=raw,initial_bytes=len(cp),old_initial_bytes=len(B),initial_extra_bits=init_fee,
      paid_initial_bits=[v-init_fee for v in raw],trained_bytes=len(state),old_trained_bytes=len(E.wire()),
      correction_bytes=len(x),correction_code_sizes=code_sizes,trained_extra_bits=state_fee,paid_trained_bits=[v-state_fee for v in raw],
      trained_sha256=hashlib.sha256(state).hexdigest(),initial_sha256=hashlib.sha256(cp).hexdigest(),
      native= native_receipt,old_ppm=ppm_receipt,correction=corr_receipt,restored=receipt,score=score_receipt,
      native_seconds=native_seconds,comparison_seconds=compare_seconds,score_seconds=score_seconds,state_seconds=state_seconds,
      seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+".json").write_text(json.dumps(R,indent=2));return R

if __name__=="__main__":
    if len(sys.argv)!=12:raise SystemExit("manifest fit old-cp old-ECI lib-suffix lib-joint seconds bytes-cap correction-cap work output-prefix")
    try:R0=main(*sys.argv[1:7],float(sys.argv[7]),*map(int,sys.argv[8:11]),sys.argv[11])
    except Refused as e:
        R0=dict(complete=False,scope='explicit resource refusal, no complete source/portable state claim',reason=str(e));Path(sys.argv[11]+'.json').write_text(json.dumps(R0,indent=2))
    print(json.dumps(R0,indent=2))
