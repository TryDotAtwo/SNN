"""Frozen prospective WikiText-2 raw-v1 validation only.

Root-operated freeze -> pinned validation acquisition -> same existing
serializer -> exact whole-document hash exclusion -> grouped causal
evaluation. No TEST, fitting, tuning, raw publication, or gold prompts.
DGR and its static ICP1 overlay share one native old traversal; FNG
separate cheap actual native score (literal row unavailable from current DGR ABI);
BRM1 numerical actual frozen recurrent memory. All same target positions.
"""
from time import monotonic,perf_counter
START=monotonic()
import argparse,hashlib,json,math,os,resource,struct,subprocess,sys,time
from pathlib import Path
from fractions import Fraction as F
from dataclasses import dataclass
from raw_lm_assay import (Refused,sha,shafile,load,atomic_json,integer,number,digest,source_sha,
    remaining,as_cap,rss,framing,local_closure,native_closure,runtime_identity,geometry,diff,subtract_gain,Product,compare,multiply)
TAG="WT2V1"
REPO="Salesforce/wikitext"
REV="b08601e04326c79dfdd32d625aee71d232d685c3"
SPLIT_PATH="wikitext-2-raw-v1/validation-00000-of-00001.parquet"
URL=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{SPLIT_PATH}"
C=512 # frozen before validation by Phase123 existing prereg/source context contract
ONE=(1<<63,-63);ZERO=(0,0);R32=struct.Struct("<QqQq")
KEYS=("full","late_full","late_suffix")

def offset_sha(O):return sha(b"".join(struct.pack("<Q",x)for x in O))
def file_record(p):
    p=str(Path(p).resolve());return dict(path=p,sha256=shafile(p))
def check_file(r):
    if shafile(r["path"])!=r["sha256"]:raise ValueError("actual frozen file changed: "+str(r["path"]))
    return r["path"]
def new_path(p):
    p=Path(p)
    if p.exists():raise ValueError("never overwrite frozen/validation outputs: "+str(p))
    return p
def validate_meta(m,split):
    if m.get("repo")!=REPO or m.get("revision")!=REV or m.get("split")!=split:raise ValueError("actual pinned official split metadata")
    h=source_sha(m);N=integer(m["bytes"],1);O=framing(m,N)
    if any(a==b for a,b in zip(O,O[1:])):raise ValueError("actual nonempty heading-defined documents")
    H=tuple(digest(x)for x in m["document_sha256"])
    if len(H)!=len(O)-1:raise ValueError("actual document SHA extent")
    return h,O,H

def report_source(r,expected):
    # Actual existing report variants, never inferred absence=equality.
    S=r.get("source")
    if isinstance(S,dict):
        h=S.get("sha256");N=S.get("bytes");D=S.get("docs");o=S.get("offsets_sha256",S.get("offsets_sha256_le64"))
    else:h=r.get("source_sha");N=r.get("source_bytes");D=r.get("docs");o=None
    if (h,N,D)!=(expected["sha256"],expected["bytes"],expected["docs"]):raise ValueError("actual source mismatch")
    if o is not None and o!=expected["offsets_sha256"]:raise ValueError("actual source framing mismatch")
    return o is not None
def cp_match(cp,r,key="cp_sha256",size="cp_bytes"):
    if sha(cp)!=digest(r[key])or len(cp)!=r[size]:raise ValueError("actual portable CP/report identity")
def checkpoint(cp,origin,path=None):
    return dict(origin=origin,path=None if path is None else str(Path(path).resolve()),sha256=sha(cp),bytes=len(cp))
def actual_models(icp,brm=None):
    from dgr_innovation_source_driver import Control
    from dgr_innovation_readout import powers
    from phase109_direct_provider import direct_read
    from phase102_causal_provider import provider_read
    M=Control.read(icp)
    if M.order!=0 or M.wire()!=icp:raise ValueError("actual static frozen ICP1")
    w=powers(M.rate,dict(zip(M.O,dict(M.rows).get(0,(0,)*len(M.O)))),None)
    dgr=M.base
    if not dgr.startswith((b"DGR1",b"DPR1")):raise ValueError("actual embedded identity provider")
    writer=direct_read(dgr)[0]if dgr.startswith(b"DGR1")else dgr
    fng=provider_read(writer)[0]
    if not fng.startswith((b"FNG1",b"FNG2")):raise ValueError("actual embedded frozen lexical base")
    D=dict(icp=icp,dgr=dgr,fng=fng)
    if brm is not None:D["brm"]=brm
    return D,w

def freeze(a):
    out=new_path(a.out);cap=as_cap(a.as_limit);sec=number(a.seconds_per_group);hard=number(a.hard_seconds_per_group)
    if hard<sec:raise ValueError("actual hard watchdog below group deadline")
    meta=load(a.train_meta);h,O,H=validate_meta(meta,"train")
    source=dict(sha256=h,bytes=O[-1],docs=len(O)-1,offsets_sha256=offset_sha(O),document_sha256=H,
                metadata=file_record(a.train_meta))
    tr={k:load(v)for k,v in (("icp",a.icp_report),("dgr",a.dgr_report),("fng",a.fng_report),
        ("brm",a.brm_report),("brm_score",a.brm_score))}
    framing_binds={k:report_source(r,source)for k,r in tr.items()}
    I=Path(a.icp).read_bytes();G=Path(a.brm).read_bytes()
    cp_match(I,tr["icp"]);cp_match(G,tr["brm"]);cp_match(G,tr["brm_score"])
    t=tr["icp"];v=t["selected"];q=v["independent_replay"]
    if t.get("accepted")is not True or not v["paid_lo"]>0 or not q["paid_lo"]>0 or q["bytes"]!=len(I)or q["events"]!=source["bytes"]:raise ValueError("actual accepted decoded ICP source score required")
    from byte_recurrent_lm import header
    d,k,theta,lam=header(G);g=tr["brm"];s=tr["brm_score"]
    if g["roundtrip"]!="verified actual selected CP"or g["actual_full_source_epochs"]<1 or tuple(g["source_doc_hashes"])!=H or s["status"]!="complete"or s["model_targets"]!=source["bytes"]or s["docs_completed"]!=source["docs"]:raise ValueError("actual complete recurrent source CP/score")
    if k or theta or lam:raise ValueError("actual prior no-cache BRM source contract changed")
    rt_brm=dict(threads=integer(s["threads"],1),block=integer(s["block"],1),workspace_bytes=0,
                width=d,cache_capacity=k,source_epochs=g["actual_full_source_epochs"])
    if rt_brm["block"]!=g["source_protocol"]["eval_block"]or rt_brm["threads"]!=g["source_protocol"]["threads"]:raise ValueError("actual BRM source evaluation geometry")
    D,w=actual_models(I,G)
    cp_match(D["dgr"],tr["dgr"]);cp_match(D["fng"],tr["fng"],"base_sha","base_bytes")
    if tr["fng"]["native"]["events"]!=source["bytes"]or tr["fng"]["native"]["docs"]!=source["docs"]:raise ValueError("actual complete lexical source receipt")
    if sha(D["dgr"])!=t["old_cp_sha256"]or sha(D["fng"])!=tr["dgr"]["base_sha"]:raise ValueError("actual nested model relations")
    models={"icp":checkpoint(I,"actual source accepted",a.icp),"dgr":checkpoint(D["dgr"],"embedded exact old of ICP1"),
        "fng":checkpoint(D["fng"],"embedded exact old literal of DGR"),"brm":checkpoint(G,"actual source gradient CP",a.brm)}
    bits=integer(t["bits"],2)
    if bits>55:raise ValueError("actual existing exact log precision")
    reports={k:file_record(p)for k,p in (("icp",a.icp_report),("dgr",a.dgr_report),("fng",a.fng_report),
        ("brm",a.brm_report),("brm_score",a.brm_score))}
    if a.fng_fit_report:reports["fng_fit"]=file_record(a.fng_fit_report)
    if a.fng_calibration_report:reports["fng_calibration"]=file_record(a.fng_calibration_report)
    runtime,external,numerical=runtime_identity(True)
    # Same existing pinned serializer, executed only after freeze.
    serializer=file_record(a.serializer);root=Path(__file__).resolve().parent
    files=local_closure([__file__,serializer["path"]],root,a.decoder_file or ())
    libs={k:file_record(v)for k,v in (("selected",a.selected_lib),("fng",a.fng_lib))}
    roots=sorted(set([v["path"]for v in libs.values()]+numerical));native=native_closure(roots)
    import importlib.metadata
    pyarrow_version=importlib.metadata.version("pyarrow")
    M=dict(schema=TAG,frozen_unix=time.time(),source=source,source_report_framing_explicit=framing_binds,
        report_files=reports,models=models,relations=dict(icp_embeds_exact_dgr=True,dgr_embeds_exact_fng=True,sqa_excluded_source_partial_no_accepted_cp=True),
        dataset=dict(repo=REPO,revision=REV,split="validation",member=SPLIT_PATH,requested_url=URL,
            serializer=serializer,pyarrow_version=pyarrow_version,duplicate_policy="whole heading-doc SHA: exclude all train matches and later exact validation digest repeats; preserve first official order; no near-duplicate claim"),
        context=dict(bytes=C,evidence=file_record(a.prereg),scope="late target after 2C, warm C bytes from s-C, score next C; not rolling C"),
        resources=dict(as_limit=cap,seconds_per_group=sec,hard_seconds_per_group=hard,tick_bits=bits),
        libraries=libs,brm_runtime=rt_brm,runtime=runtime,runtime_python_sha256=shafile(runtime["python"]),
        decoder_files=[file_record(p)for p in sorted(set(files+external))],native_roots=roots,native_files=[file_record(p)for p in native],
        runner_sha256=shafile(__file__),groups=["old","fng","brm"],
        source_cost_receipts=dict(dgr_seconds=tr["dgr"].get("seconds"),icp_seconds=tr["icp"].get("full_seconds_before_finalization"),
            brm_all_in_seconds=tr["brm"].get("all_in_seconds"),fng_source_score_seconds=tr["fng"].get("seconds"),
            scope="separate actual reported stages; shared FNG fitting/calibration in linked reports, not summed twice"),
        scope="frozen prospective validation only; every byte, same heading resets, physical full CP fee once; no tuning/test; gradient numerical")
    M["freeze_cost"]=dict(seconds=monotonic()-START,peak_rss_kib=rss())
    atomic_json(out,M);print(json.dumps(dict(freeze_sha256=shafile(out),models={k:v["bytes"]for k,v in models.items()},groups=M["groups"])),flush=True)

def frozen(path,verify_runtime=False):
    m=load(path)
    if m.get("schema")!=TAG or m["runner_sha256"]!=shafile(__file__)or m["dataset"]["repo"]!=REPO or m["dataset"]["revision"]!=REV or m["dataset"]["member"]!=SPLIT_PATH or m["context"]["bytes"]!=C:raise ValueError("actual frozen WT2 validation contract")
    if verify_runtime:
        check_file(m["source"]["metadata"]);check_file(m["context"]["evidence"])
        for r in m["report_files"].values():check_file(r)
        for r in m["models"].values():
            if r["path"] is not None:check_file(dict(path=r["path"],sha256=r["sha256"]))
        q,_,_=runtime_identity(True)
        if q!=m["runtime"]or shafile(q["python"])!=m["runtime_python_sha256"]or native_closure(m["native_roots"])!=[p["path"]for p in m["native_files"]]:raise ValueError("actual frozen runtime changed")
        for r in m["decoder_files"]+m["native_files"]:check_file(r)
        check_file(m["dataset"]["serializer"])
    return m

def fetch(a):
    """Root executes this ONLY after actual complete pre-source freeze.
    Hard-coded pinned validation member; never TEST or other split."""
    M=frozen(a.freeze);cap=as_cap(M["resources"]["as_limit"]);end=START+number(a.seconds)
    for q in M['models'].values():
        if q['path'] is not None:check_file(dict(path=q['path'],sha256=q['sha256']))
    out=new_path(a.parquet);receipt=new_path(a.receipt);tmp=new_path(str(out)+".part")
    import urllib.request,io
    H=hashlib.sha256();N=0;t=monotonic();wall_start=time.time()
    try:
        req=urllib.request.Request(URL,headers={"User-Agent":"WT2V1-prospective-validation"})
        with urllib.request.urlopen(req,timeout=remaining(end))as r,open(tmp,"xb")as f:
            while True:
                remaining(end);z=r.read(io.DEFAULT_BUFFER_SIZE) # actual runtime IO block
                if not z:break
                if os.fstatvfs(f.fileno()).f_bavail*os.fstatvfs(f.fileno()).f_frsize<len(z):raise Refused("actual validation local disk headroom")
                f.write(z);H.update(z);N+=len(z)
            f.flush();os.fsync(f.fileno())
        remaining(end);os.replace(tmp,out)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    q=dict(schema=TAG,freeze_sha256=shafile(a.freeze),requested_url=URL,repo=REPO,revision=REV,member=SPLIT_PATH,
        parquet_sha256=H.hexdigest(),parquet_bytes=N,complete=True,started_unix=wall_start,completed_unix=time.time(),seconds=monotonic()-t,peak_rss_kib=rss(),
        scope="actual root pinned validation retrieval after frozen file; no TEST")
    atomic_json(receipt,q);print(json.dumps(q),flush=True)

def admit(a):
    """Filter actual root serialized validation by exact hash policies.
    Train raw never read, source document digests already frozen."""
    M=frozen(a.freeze);cap=as_cap(M["resources"]["as_limit"]);h0=shafile(a.freeze);t=monotonic()
    check_file(M['source']['metadata']);check_file(M['dataset']['serializer'])
    import importlib.metadata
    if importlib.metadata.version('pyarrow')!=M['dataset']['pyarrow_version']:raise ValueError('actual frozen serializer runtime changed')
    raw=Path(a.raw).read_bytes();m=load(a.metadata);h,O,H=validate_meta(m,"validation");r=load(a.retrieval)
    if m.get("freeze_sha256",m.get("model_freeze_sha"))!=h0 or m.get("model_freeze_sha",h0)!=h0:raise ValueError("actual serializer freeze binding")
    if r.get("complete")is not True or not M["frozen_unix"]<=r.get("started_unix",0)<=r.get("completed_unix",0)or r.get("freeze_sha256")!=h0 or r.get("requested_url")!=URL or r.get("revision")!=REV or r.get("member")!=SPLIT_PATH or r.get("parquet_sha256")!=m.get("parquet_sha256")or r.get("parquet_bytes")!=m.get("parquet_bytes"):raise ValueError("actual pinned acquisition/serializer binding")
    if shafile(a.parquet)!=r["parquet_sha256"]or Path(a.parquet).stat().st_size!=r["parquet_bytes"]:raise ValueError("actual retrieved validation member identity")
    if len(raw)!=O[-1]or sha(raw)!=h or tuple(sha(memoryview(raw)[x:y])for x,y in zip(O,O[1:]))!=H:raise ValueError("actual raw/document SHA identity")
    train=set(M["source"]["document_sha256"]);seen=set();keep=[];counts={"train_duplicate_docs":0,"train_duplicate_bytes":0,"validation_repeat_docs":0,"validation_repeat_bytes":0}
    for j,(x,y,q)in enumerate(zip(O,O[1:],H)):
        if q in train:counts["train_duplicate_docs"]+=1;counts["train_duplicate_bytes"]+=y-x
        elif q in seen:counts["validation_repeat_docs"]+=1;counts["validation_repeat_bytes"]+=y-x
        else:seen.add(q);keep.append(j)
    if not keep:raise Refused("no independent nonduplicate complete validation document")
    out=new_path(str(a.out)+".raw");meta=new_path(str(a.out)+"_meta.json");B=bytearray();P=[0]
    for j in keep:B.extend(memoryview(raw)[O[j]:O[j+1]]);P.append(len(B))
    D=dict(schema=TAG,repo=REPO,revision=REV,split="validation",freeze_sha256=h0,raw_original_sha256=h,
        original_bytes=len(raw),original_docs=len(O)-1,bytes=len(B),docs=len(P)-1,offsets=P,sha256=sha(B),document_sha256=[H[j]for j in keep],
        original_document_ordinals=keep,retrieval=file_record(a.retrieval),serializer_metadata=file_record(a.metadata),**counts,
        scope="hash exclusion before all model scores, exact same heading-defined original document bytes/order; no semantic near-duplicate claim")
    # Local research artifacts only. No output data body in reports.
    tmp=new_path(str(out)+".part")
    with open(tmp,"xb")as f:f.write(B);f.flush();os.fsync(f.fileno())
    os.replace(tmp,out);D["admission_seconds"]=monotonic()-t;D["admission_peak_rss_kib"]=rss()
    atomic_json(meta,D);print(json.dumps({k:D[k]for k in ("original_bytes","original_docs","bytes","docs","sha256","train_duplicate_docs","train_duplicate_bytes","validation_repeat_docs","validation_repeat_bytes","admission_seconds","admission_peak_rss_kib")}),flush=True)

def admitted(M,freeze_path,raw_path,meta_path):
    m=load(meta_path);raw=Path(raw_path).read_bytes();h,O,H=validate_meta(m,"validation")
    root=shafile(freeze_path);train=set(M["source"]["document_sha256"])
    if m.get("schema")!=TAG or m.get("freeze_sha256")!=root or sha(raw)!=h or len(raw)!=O[-1]or len(set(H))!=len(H)or train.intersection(H):raise ValueError("actual admitted disjoint validation identity")
    if tuple(sha(memoryview(raw)[x:y])for x,y in zip(O,O[1:]))!=H:raise ValueError("actual admitted doc hash extent")
    J=tuple(m["original_document_ordinals"])
    if len(J)!=len(H)or any(type(x)is not int or not 0<=x<m["original_docs"]for x in J)or tuple(sorted(set(J)))!=J:raise ValueError("actual retained document ordinals")
    # Independently reconstruct complete deterministic admission from
    # frozen original serializer metadata, no second original body read.
    z=load(check_file(m["serializer_metadata"]));h0,Q,U=validate_meta(z,"validation")
    r=load(check_file(m["retrieval"]))
    if z.get("freeze_sha256",z.get("model_freeze_sha"))!=root or r.get("freeze_sha256")!=root or r.get("requested_url")!=URL or r.get("complete")is not True or r.get("parquet_sha256")!=z.get("parquet_sha256"):raise ValueError("actual admitted original provenance")
    expected=[];seen=set();tn=tb=vn=vb=0
    for j,(a,b,x)in enumerate(zip(Q,Q[1:],U)):
        if x in train:tn+=1;tb+=b-a
        elif x in seen:vn+=1;vb+=b-a
        else:seen.add(x);expected.append(j)
    if tuple(expected)!=J or tuple(U[j]for j in J)!=H or tuple(Q[j+1]-Q[j]for j in J)!=tuple(b-a for a,b in zip(O,O[1:])):raise ValueError("actual full deterministic hash exclusion")
    if (m["train_duplicate_docs"],m["train_duplicate_bytes"],m["validation_repeat_docs"],m["validation_repeat_bytes"])!=(tn,tb,vn,vb)or (m["original_docs"],m["original_bytes"],m["raw_original_sha256"])!=(len(U),Q[-1],h0):raise ValueError("actual hash exclusion accounting")
    if m["original_docs"]!=len(H)+tn+vn or m["original_bytes"]!=len(raw)+tb+vb:raise ValueError("actual hash exclusion extent")
    return raw,O,J,m

def model_bytes(M):
    I=Path(M["models"]["icp"]["path"]).read_bytes();G=Path(M["models"]["brm"]["path"]).read_bytes()
    D,w=actual_models(I,G)
    if set(D)!=set(M["models"])or any(sha(cp)!=M["models"][k]["sha256"]or len(cp)!=M["models"][k]["bytes"]for k,cp in D.items()):raise ValueError("actual frozen nested checkpoints changed")
    return D,w

@dataclass(frozen=True)
class View:
    doc:int
    raw_start:int
    score_start:int
    raw_end:int
    late_start:int
    mode:str
    begin:int
    start:int
    end:int
    late:int

def view_packet(raw,O,end):
    """All full docs and fixed warm suffix views, packed once.
    Source/reset geometry externally supplied only; no score selection."""
    B=bytearray();P=[0];V=[]
    def add(j,a,s,b,L,mode):
        remaining(end);k=len(B);B.extend(memoryview(raw)[a:b]);z=len(B);P.append(z)
        V.append(View(j,a,s,b,L,mode,k,k+s-a,z,k+L-a))
    for j,(a,b)in enumerate(zip(O,O[1:])):add(j,a,a,b,min(b,a+2*C),"full")
    for j,(a,b)in enumerate(zip(O,O[1:])):
        for s in range(a+2*C,b,C):add(j,s-C,s,min(b,s+C),s,"suffix")
    G=geometry(O,C)
    if len(B)!=G["requested_view_bytes"]or sum(q.start-q.begin for q in V)!=G["warm_bytes"]:raise AssertionError("actual view geometry")
    return bytes(B),tuple(P),tuple(V),G

# Positive general R32 interval operations; no giant Fraction shifts
# per byte. Bounds may be wider than optimal simplex but always proper.
def norm(m,e,up=False):
    if not m:return ZERO
    b=m.bit_length();d=b-64
    if d<0:return m<<-d,e+d
    q=m>>d
    if up and m!=(q<<d):q+=1
    if q.bit_length()>64:q>>=1;d+=1
    return q,e+d
def endpoint_q(x,up=False):
    x=F(x)
    if x<0:raise ValueError("actual nonnegative rational")
    if not x:return ZERO
    n,d=x.numerator,x.denominator;k=n.bit_length()-d.bit_length()
    if (n<d<<k if k>=0 else n<<-k<d):k-=1
    s=63-k;a,b=(n<<s,d)if s>=0 else(n,d<<-s);q,r=divmod(a,b)
    if up and r:q+=1
    return norm(q,-s,up)
def qpair(x):return endpoint_q(x),endpoint_q(x,True)
def add_s(a,b,up=False):
    m,e=a;n,f=b
    if not m:return b
    if not n:return a
    if e<f:m,n,e,f=n,m,f,e
    d=e-f;q=0 if d>=64 else n>>d
    if up and (d>=64 or n!=(q<<d)):q+=1
    return norm(m+q,e,up)
def sub_s(a,b,up=False):
    if compare(a,b)<=0:return ZERO
    m,e=a;n,f=b
    if not n:return a
    d=e-f
    if d<0:raise ArithmeticError("actual normalized subtraction")
    q=0 if d>=64 else n>>d
    if not up and (d>=64 or n!=(q<<d)):q+=1
    return norm(m-q,e,up)
def div_s(a,b,up=False):
    m,e=a;n,f=b
    if not n:raise Refused("actual positive interval divisor")
    if not m:return ZERO
    q,r=divmod(m<<64,n)
    if up and r:q+=1
    return norm(q,e-f-64,up)
def add_r(a,b):return add_s(a[0],b[0]),add_s(a[1],b[1],True)
def mul_r(a,b):return multiply(a[0],b[0],False),multiply(a[1],b[1],True)
def div_r(a,b):return div_s(a[0],b[1]),div_s(a[1],b[0],True)
def complement(a):return sub_s(ONE,a[1]),sub_s(ONE,a[0],True)
def proper(p,positive=False):
    for m,e in p:
        if type(m)is not int or type(e)is not int or m<0 or m>=1<<64 or m and m<1<<63 or not m and e:raise ValueError("actual normalized R32 endpoint")
    l,h=p
    if compare(l,h)>0 or compare(l,ONE)>0:raise ArithmeticError("actual directed proper interval")
    if positive and not l[0]:raise Refused("actual positive target lower unresolved")
    return l,ONE if compare(h,ONE)>0 else h
def unpack(v,i):
    a,e,b,f=R32.unpack_from(v,32*i);return((a,e),(b,f))

class Correction:
    def __init__(self,w):
        self.order=tuple(sorted(w));self.w={k:qpair(v)for k,v in w.items()}
        W=tuple(map(F,w.values()))+(F(1),)
        if min(W)<=0:raise ValueError("actual positive static odds")
        self.lo=qpair(min(W))[0];self.hi=qpair(max(W))[1]
    def target(self,c,p,rows):
        p=proper(p,True)
        if not self.order:return p
        if len(rows)!=len(self.order):raise ValueError("actual same pre-byte selected targets")
        mass=z=(ZERO,ZERO)
        for k,v in zip(self.order,rows):
            v=proper(v);mass=add_r(mass,v);z=add_r(z,mul_r(self.w[k],v))
        if len(self.order)<256:z=add_r(z,complement(mass))
        l,h=z
        if compare(l,self.lo)<0:l=self.lo
        if compare(h,self.hi)>0:h=self.hi
        if compare(l,h)>0 or not l[0]:raise Refused("actual static normalizer unresolved")
        return proper(div_r(mul_r(p,self.w.get(c,(ONE,ONE))),(l,h)),True)

class ExactLedger:
    def __init__(self,names,O,bits):
        self.O=O;self.bits=bits
        self.D={k:[{q:Product()for q in KEYS}for _ in O[:-1]]for k in names}
    def add(self,name,V,i,p):
        z=self.D[name][V.doc]
        if V.mode=="suffix":z["late_suffix"].add(p)
        else:
            z["full"].add(p)
            if i>=V.late:z["late_full"].add(p)
    def finish(self):
        out={}
        for name,A in self.D.items():
            rows=[];tot={q:[0,0,0]for q in KEYS}
            for j,z in enumerate(A):
                n=self.O[j+1]-self.O[j];late=max(0,n-2*C);row={}
                for q,k in z.items():
                    if k.n!=(n if q=="full"else late):raise ArithmeticError("actual per-doc target count")
                    a=k.nll(self.bits);l,h=a["nll_ticks"];row[q]=dict(targets=k.n,nll_ticks=[l,h],tick_bits=self.bits,law_status="directed")
                    t=tot[q];t[0]+=k.n;t[1]+=l;t[2]=None if h is None or t[2]is None else t[2]+h
                rows.append(row)
            out[name]=dict(scores={q:dict(targets=n,nll_ticks=[l,h],tick_bits=self.bits,law_status="directed",
                nll_bits_display=[l/(1<<self.bits),None if h is None else h/(1<<self.bits)])for q,(n,l,h)in tot.items()},documents=rows)
        return out

def shared_old(D,w,raw,O,Vraw,VO,V,G,M,end,named):
    from dgr_selected_ledger import Schedule,Query,export
    T=perf_counter();Q=Correction(w);K=len(Q.order);masks=tuple(1<<c for c in Q.order)if K else (0,)
    A=ExactLedger(("dgr","icp"),O,M["resources"]["tick_bits"])
    # Every score range sorted, disjoint. Full targets all bytes; warm
    # only suffix observed by old model, not queried/emitted or scored.
    ranges=tuple((v.start,v.end,0)for v in V if v.start<v.end)
    S=Schedule(Vraw,VO,[Query(masks=masks)],ranges,named,remaining(end),physical_limit=M["resources"]["as_limit"])
    if S.plan_masks(0)!=masks or S.events!=G["full_targets"]+G["late_targets"]or S.queries!=len(masks)*S.events:raise ArithmeticError("actual common selected schedule geometry")
    pos=j=0;at=None;error=None;consume_seconds=0.
    def enter():
        nonlocal at,j
        while j<len(V):
            z=V[j]
            if z.start<z.end:at=z.start;return
            j+=1
        at=None
    enter()
    def sink(e0,en,q0,qn,P,T):
        nonlocal pos,j,at,error,consume_seconds
        t=perf_counter()
        try:
            q=len(masks)
            if e0!=pos or q0!=q*e0 or qn!=q*en or len(P)!=32*qn or len(T)!=32*en:raise ValueError("actual native selected ordinal")
            for k in range(en):
                if at is None:raise ArithmeticError("actual selected target exhausted")
                remaining(end);v=V[j];c=Vraw[at];p=proper(unpack(T,k),True)
                h=Q.target(c,p,tuple(unpack(P,k*q+i)for i in range(K)))
                A.add("dgr",v,at,p);A.add("icp",v,at,h)
                at+=1;pos+=1
                if at==v.end:j+=1;enter()
            return True
        except BaseException as e:error=e;raise
        finally:consume_seconds+=perf_counter()-t
    # Largest useful chunk cap from actual query extent; installed
    # exporter auto-admits actual smaller capacity from real headroom.
    stream_bytes=32*(S.queries+S.events)
    r=export(M["libraries"]["selected"]["path"],D["dgr"],Vraw,VO,S,named,remaining(end),full_targets=False,selected_targets=True,
        physical_limit=M["resources"]["as_limit"],sink=sink,stream_bytes=stream_bytes,cache_bytes=0)
    try:
        if not r.complete or r.events_done!=S.events or r.queries_done!=S.queries or r.selected_rows!=S.events or r.target_rows!=len(Vraw)or pos!=S.events or at is not None:raise Refused(("actual common old validation partial",str(error),r.receipt))
        out=A.finish();tele=dict(route="native shared DGR target+selected static ICP",
            old=r.receipt,consumer_seconds=consume_seconds,complete_scored_positions=pos,actual_observed_view_bytes=len(Vraw),
            full_seconds=perf_counter()-T)
        return out,tele
    finally:r.close()

def score_fng(D,raw,O,Vraw,VO,V,G,M,end,named):
    from frozen_context_native import NativeFrozen
    T=perf_counter();bits=M["resources"]["tick_bits"];A=ExactLedger(("fng",),O,bits)
    B=NativeFrozen(M["libraries"]["fng"]["path"],D["fng"],named,remaining(end));R=None;session=None
    try:
        # Actual buffer geometry. Direct streaming same law fallback
        # BEFORE whole packed traversal if target packet cannot fit.
        ext=len(Vraw)+8*len(VO)+32*len(Vraw);use=B.plan()["named"]+ext<=named
        if use:
            from dgr_target_ledger import _head,Unresolved
            try:_head(resource.getrlimit(resource.RLIMIT_AS)[0],None,8*len(VO)+32*len(Vraw))
            except Unresolved:use=False
        if use:
            R=B.score(Vraw,remaining(end),bits,offsets=VO,memory=named,targets=True)
            if R.stats["events"]!=len(Vraw)or R.stats["docs"]!=len(VO)-1 or R.targets is None:raise Refused("actual native FNG complete target packet")
            for v in V:
                for i in range(v.start,v.end):remaining(end);A.add("fng",v,i,proper(R.targets[i].pair(),True))
            tele=dict(route="native packed FNG targets",native=R.stats,target_packet_bytes=32*len(Vraw),prepare=B.preparation)
        else:
            session=B.session()
            for v in V:
                session.reset()
                for i in range(v.begin,v.end):
                    remaining(end);p=session.observe(Vraw[i])
                    if i>=v.start:A.add("fng",v,i,proper(p,True))
            tele=dict(route="native FNG streaming fallback before packed traversal",native=session.stats(),target_packet_bytes=0,prepare=B.preparation)
        return A.finish(),dict(tele,full_seconds=perf_counter()-T,actual_observed_view_bytes=len(Vraw))
    finally:
        if R is not None:R.close()
        if session is not None:session.close()
        B.close()

def score_brm(D,raw,O,M,end):
    import torch
    from byte_recurrent_lm import Reader,encode
    T=perf_counter();rt=M["brm_runtime"];torch.set_num_threads(rt["threads"]);torch.set_num_interop_threads(1)
    R=Reader(D["brm"],rt["block"],rt["workspace_bytes"],end)
    if encode(R.M)!=D["brm"]:raise ValueError("actual recurrent CP roundtrip")
    n=len(O)-1;D0=[{k:[]for k in KEYS}for _ in range(n)];counts=[{k:0 for k in KEYS}for _ in range(n)]
    processed=warm=0
    def view(j,a,s,b,L,mode):
        nonlocal processed,warm
        at=s
        for i,v in R.view(raw,a,s,b):
            if i!=at or i+len(v)>b or any(not math.isfinite(x)or x<0 for x in v):raise ArithmeticError("actual finite causal recurrent target")
            at+=len(v)
            def add(k,x):
                D0[j][k].append(math.fsum(x));counts[j][k]+=len(x)
            if mode=="suffix":add("late_suffix",v)
            else:add("full",v);add("late_full",v[max(0,L-i):])
        if at!=b:raise Refused("actual recurrent view incomplete")
        processed+=b-a;warm+=s-a
    for j,(a,b)in enumerate(zip(O,O[1:])):view(j,a,a,b,min(b,a+2*C),"full")
    for j,(a,b)in enumerate(zip(O,O[1:])):
        for s in range(a+2*C,b,C):view(j,s-C,s,min(b,s+C),s,"suffix")
    G=geometry(O,C)
    if processed!=G["requested_view_bytes"]or warm!=G["warm_bytes"]or R.stat["model_inputs"]!=processed:raise ArithmeticError("actual BRM view/replay extent")
    rows=[]
    for j,z in enumerate(D0):
        length=O[j+1]-O[j];late=max(0,length-2*C)
        if tuple(counts[j][k]for k in KEYS)!=(length,late,late):raise ArithmeticError("actual recurrent per-doc extent")
        rows.append({k:dict(targets=counts[j][k],nll_bits_display=math.fsum(z[k]),law_status="FP_not_certified")for k in KEYS})
    out={"brm":dict(documents=rows,scores={k:dict(targets=sum(r[k]["targets"]for r in rows),nll_bits_display=math.fsum(r[k]["nll_bits_display"]for r in rows),law_status="FP_not_certified")for k in KEYS})}
    return out,dict(route="actual frozen BRM numerical causal recurrent replay",reader_stats=dict(R.stat),threads=rt["threads"],block=rt["block"],width=rt["width"],
        full_seconds=perf_counter()-T,actual_observed_view_bytes=processed)

def summarize_scores(arms,M,G):
    for name,A in arms.items():
        cp=M["models"][name]["bytes"];S=A["scores"]
        if tuple(S[k]["targets"]for k in KEYS)!=(G["full_targets"],G["late_targets"],G["late_targets"]):raise ArithmeticError("actual complete matched metric extent")
        for k,z in S.items():
            n=z["targets"];p=z["nll_bits_display"]
            z["bpb"]=None if not n else [None if v is None else v/n for v in p]if isinstance(p,list)else p/n
        x=S["full"];fee=8*cp
        if x["law_status"]=="directed":
            b=x["tick_bits"];l,h=x["nll_ticks"];l+=fee<<b;h=None if h is None else h+(fee<<b)
            x["paid_ticks"]=[l,h];p=[l/(1<<b),None if h is None else h/(1<<b)]
        else:p=x["nll_bits_display"]+fee
        x["paid_bits_display"]=p;x["paid_bpb"]=[None if v is None else v/G["full_targets"]for v in p]if isinstance(p,list)else p/G["full_targets"]
        A["cp_bytes"]=cp;A["cp_sha256"]=M["models"][name]["sha256"]
        A["delta_remote"]=diff(S["late_suffix"],S["late_full"])if G["late_targets"]else{"status":"no_late_targets"}
    return arms

def worker(a):
    M=frozen(a.freeze);R=dict(schema=TAG,group=a.group,complete=False,status="incomplete");t=START;end=t+M["resources"]["seconds_per_group"]
    try:
        cap=as_cap(M["resources"]["as_limit"]);remaining(end);raw,O,J,meta=admitted(M,a.freeze,a.raw,a.metadata)
        D,w=model_bytes(M);G=geometry(O,C)
        if not G["full_targets"]:raise Refused("actual no validation targets")
        R.update(actual_AS_limit=cap,freeze_sha256=shafile(a.freeze),validation_sha256=sha(raw),geometry=G,
            admitted_original_document_ordinals=J,input_seconds=monotonic()-t)
        if a.group not in M["groups"]:raise ValueError("actual preregistered group")
        base_named=len(raw)+sum(map(len,{id(cp):cp for cp in D.values()}.values()))
        named=cap-base_named
        if named<=0:raise Refused("actual raw/CP resident named cap")
        q=perf_counter()
        if a.group in ("old","fng"):
            from dgr_target_ledger import _head
            # Expanded tape and bytearray/bytes overlap explicitly
            # admitted before construction, actual hard AS authoritative.
            extra=2*G["requested_view_bytes"]
            if extra>named:raise Refused("actual common view packing cap")
            _head(cap,None,extra)
            Vraw,VO,V,G0=view_packet(raw,O,end)
            if G0!=G:raise ArithmeticError("actual geometry mismatch")
            R["view_packet_bytes"]=len(Vraw);R["view_packet_seconds"]=perf_counter()-q
            if a.group=="old":A,tele=shared_old(D,w,raw,O,Vraw,VO,V,G,M,end,named)
            else:A,tele=score_fng(D,raw,O,Vraw,VO,V,G,M,end,named)
        else:
            R["view_packet_bytes"]=0;A,tele=score_brm(D,raw,O,M,end)
        remaining(end);A=summarize_scores(A,M,G)
        R.update(arms=A,backend=tele,evaluation_seconds=perf_counter()-q,complete=True,
            status="FP_complete"if a.group=="brm"else"directed_complete")
    except (Refused,MemoryError,TimeoutError)as e:R.update(status="resource_refusal",error=type(e).__name__+": "+str(e))
    except Exception as e:
        name=type(e).__name__;R.update(status="resource_refusal"if name in ("Refused","Unresolved")else"error",error=name+": "+str(e))
    finally:
        u=resource.getrusage(resource.RUSAGE_SELF)
        R.update(total_seconds_before_report=monotonic()-t,peak_rss_kib=rss(),user_seconds=u.ru_utime,system_seconds=u.ru_stime,
            deadline_overrun_seconds=max(0.,monotonic()-end))
        atomic_json(a.out,R)

def paid_gain(base,model,G):
    A=base["scores"];B=model["scores"];p=diff(A["full"],B["full"]);fee=8*(base["cp_bytes"]-model["cp_bytes"])
    out=dict(raw_gain=p)
    if p["status"]=="directed":
        b=p["tick_bits"];l,h=p["ticks"];out["paid_gain"]=dict(status="directed",tick_bits=b,ticks=[l+(fee<<b),h+(fee<<b)],
            bits_display=[l/(1<<b)+fee,h/(1<<b)+fee])
    elif p.get("bits_display")is not None:out["paid_gain"]=dict(status="FP_or_mixed_not_certified",bits_display=p["bits_display"]+fee)
    if G["late_targets"]:
        f=diff(A["late_full"],B["late_full"]);s=diff(A["late_suffix"],B["late_suffix"])
        out.update(late_full_gain=f,late_suffix_gain=s,Gamma=subtract_gain(f,s))
    else:out["Gamma"]={"status":"no_late_targets"}
    return out

def evaluate(a):
    out=new_path(a.out);M=frozen(a.freeze);cap=as_cap(M["resources"]["as_limit"]);t=monotonic()
    # Verify entire actual frozen runtime once before isolated workers.
    # No repeated library hashing in every recursive worker.
    frozen(a.freeze,True);raw,O,J,meta=admitted(M,a.freeze,a.raw,a.metadata);G=geometry(O,C)
    validation_sha=sha(raw);del raw
    R=dict(schema=TAG,freeze_sha256=shafile(a.freeze),validation_sha256=validation_sha,geometry=G,
        split="official pinned validation only; no TEST",admission={k:meta[k]for k in ("original_bytes","original_docs","bytes","docs",
            "train_duplicate_docs","train_duplicate_bytes","validation_repeat_docs","validation_repeat_bytes","admission_seconds","admission_peak_rss_kib")},
        shared_verification_seconds=monotonic()-t,groups={},arms={},comparisons={},complete=False,
        source_cost_receipts=M["source_cost_receipts"],scope=M["scope"],coordinator_actual_AS_limit=cap)
    for group in M["groups"]:
        dst=str(out)+"."+group+".json";new_path(dst);q=monotonic()
        cmd=[sys.executable,__file__,"_worker","--freeze",str(a.freeze),"--raw",str(a.raw),"--metadata",str(a.metadata),"--group",group,"--out",dst]
        try:
            z=subprocess.run(cmd,timeout=M["resources"]["hard_seconds_per_group"],check=False);status="worker_exit_"+str(z.returncode)
        except subprocess.TimeoutExpired:status="hard_deadline"
        v=load(dst)if Path(dst).is_file()else{"status":status,"complete":False}
        v["outer_seconds"]=monotonic()-q;v["worker_exit"]=status
        if v.get("complete"):
            if status!="worker_exit_0"or v["freeze_sha256"]!=R["freeze_sha256"]or v["validation_sha256"]!=validation_sha or v["geometry"]!=G or tuple(v["admitted_original_document_ordinals"])!=J:raise ValueError("actual complete worker panel identity")
            names={"old":{"dgr","icp"},"fng":{"fng"},"brm":{"brm"}}[group]
            if set(v["arms"])!=names:raise ValueError("actual worker group arms")
            for k,A in v["arms"].items():
                if k in R["arms"]or A["cp_sha256"]!=M["models"][k]["sha256"]or A["cp_bytes"]!=M["models"][k]["bytes"]:raise ValueError("actual frozen unique worker CP")
                R["arms"][k]=A
        # Keep one copy of per-document records in top-level arms;
        # group raw receipt remains aggregate cost/refusal telemetry.
        R["groups"][group]={k:x for k,x in v.items()if k!="arms"};atomic_json(out,R)
    A=R["arms"]
    for base,model in (("fng","dgr"),("dgr","icp"),("fng","icp"),("fng","brm"),("dgr","brm"),("icp","brm")):
        if base in A and model in A:R["comparisons"][model+"_vs_"+base]=paid_gain(A[base],A[model],G)
    R["complete"]=set(A)==set(M["models"])and all(v.get("complete")for v in R["groups"].values())
    R["all_exact_old_comparison_complete"]=all(k in A for k in ("icp","dgr","fng"))
    R["gradient_complete"]="brm"in A;R["joint_learned_state_arm_admitted"]=False
    R["scope"]="actual same-panel raw language likelihood; ICP static editor, not learned long-state operation; BRM numerical; suffix resets remove older prefix and reset origin; no reasoning/free-generation/GPU claim"
    R["total_outer_seconds"]=monotonic()-t;R["coordinator_peak_rss_kib"]=rss()
    atomic_json(out,R);print(json.dumps(dict(complete=R["complete"],models={k:v["scores"]["full"]["bpb"]for k,v in A.items()},
        total_outer_seconds=R["total_outer_seconds"])),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);S=p.add_subparsers(dest="command",required=True)
    f=S.add_parser("freeze")
    for k in ("train-meta","icp","icp-report","dgr-report","fng-report","brm","brm-report","brm-score","serializer","prereg","selected-lib","fng-lib","out"):f.add_argument("--"+k,required=True)
    f.add_argument("--fng-fit-report");f.add_argument("--fng-calibration-report");f.add_argument("--decoder-file",action="append")
    f.add_argument("--as-limit",type=int,required=True);f.add_argument("--seconds-per-group",type=float,required=True);f.add_argument("--hard-seconds-per-group",type=float,required=True)
    q=S.add_parser("fetch")
    for k in ("freeze","parquet","receipt"):q.add_argument("--"+k,required=True)
    q.add_argument("--seconds",type=float,required=True)
    q=S.add_parser("admit")
    for k in ("freeze","parquet","retrieval","raw","metadata","out"):q.add_argument("--"+k,required=True)
    for name in ("evaluate","_worker"):
        q=S.add_parser(name)
        for k in ("freeze","raw","metadata","out"):q.add_argument("--"+k,required=True)
        if name=="_worker":q.add_argument("--group",choices=("old","fng","brm"),required=True)
    a=p.parse_args()
    if a.command=="freeze":freeze(a)
    elif a.command=="fetch":fetch(a)
    elif a.command=="admit":admit(a)
    elif a.command=="evaluate":evaluate(a)
    else:worker(a)
if __name__=="__main__":main()
