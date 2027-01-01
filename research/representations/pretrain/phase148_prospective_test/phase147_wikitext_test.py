"""Prospective one-use pinned official WikiText-2 TEST freeze/fetch/admit.

Full-only primary geometry, every byte with original heading resets,
no tuning or scoring here. Freeze before retrieval. Exclude exact whole
docs from TRAIN AND ALL previously fetched official VALIDATION docs,
then repeated TEST digests in order. No near-duplicate claim.

CLI: freeze --spec <json> --out <new private freeze.json>; then
fetch --freeze <freeze.json>; then admit --freeze <freeze.json>.
The frozen evaluator imports frozen(), admitted(), model_bytes().
"""
from time import monotonic,time
START=monotonic()
from pathlib import Path
import argparse,hashlib,io,json,os,sys,resource,re
import importlib.metadata,importlib.util
from raw_lm_assay import (Refused,sha,shafile,load,atomic_json,integer,number,digest,field,
    remaining,as_cap,rss,local_closure,native_closure,runtime_identity)
from phase130_wikitext_validation import (validate_meta,report_source,offset_sha,file_record,
    check_file,new_path,checkpoint)
from phase147_test_serialize import serialize_test,REPO,REV
TAG="WT2T1"
MEMBER="wikitext-2-raw-v1/test-00000-of-00001.parquet"
URL=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{MEMBER}"
VAL_MEMBER="wikitext-2-raw-v1/validation-00000-of-00001.parquet"
VAL_URL=f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{VAL_MEMBER}"
PATH_KEYS=("parquet","retrieval","original_metadata","admitted_raw","admitted_metadata","score")

def canonical_arms(r,locals,include_fng=False):
    from remote_odds_model import RemoteOdds
    from broad_public_odds_pair import PairLeafModel
    from role_old_law import old_definition
    M=RemoteOdds.read(r);B=PairLeafModel.read(M.old)
    if M.wire()!=r or B.wire()!=M.old or M.mask!=B.mask or M.base.cp!=B.base.cp or M.warmup!=2 or M.write_start!=1:raise ValueError("actual canonical nested strict remote CP")
    D=old_definition(B.old)
    if D.kind!="dgr" or D.base_cp!=M.base.cp:raise ValueError("actual embedded same learned DGR/FNG")
    A={"rop":r,"bop":M.old,"dgr":B.old}
    if include_fng:A["fng"]=D.base_cp
    for name,x in locals.items():
        if x is None:x=M.old
        elif x.startswith(b"BOP1"):
            Q=PairLeafModel.read(x)
            if Q.wire()!=x or Q.old!=M.old or Q.mask!=M.mask or Q.base.cp!=M.base.cp or Q.warmup!=M.warmup:raise ValueError("actual matched local BOP checkpoint")
            used=tuple(a!=(1,1)for a in Q.compiled_pairs())
            if name=="local_matched" and any(u and v is None for u,v in zip(used,M.R)):raise ValueError("actual same selected remote leaf scope")
        elif x.startswith(b"ROP1"):
            Q=RemoteOdds.read(x)
            if Q.wire()!=x or Q.old!=M.old or Q.mask!=M.mask or Q.base.cp!=M.base.cp or Q.warmup!=M.warmup:raise ValueError("actual matched dense local checkpoint")
            for a,v in zip(Q.R,M.R):
                if a is not None and (len(set(a.rates[:3]))!=1 or len(set(a.rates[3:]))!=1 or name=="local_matched" and v is None):raise ValueError("actual local law must not read remote value or missing status")
        else:raise ValueError("actual supported matched local law")
        A[name]=x
    return A

def prior_documents(S,source):
    """Bind the *entire official validation acquisition*, not merely
    post-exclusion retained validation documents or earlier scores."""
    paths={k:file_record(S[k])for k in ("validation_freeze","validation_retrieval","validation_original_metadata","validation_admitted_metadata")}
    F=load(paths["validation_freeze"]["path"]);fh=paths["validation_freeze"]["sha256"]
    R=load(paths["validation_retrieval"]["path"]);V=load(paths["validation_original_metadata"]["path"]);A=load(paths["validation_admitted_metadata"]["path"])
    h,O,H=validate_meta(V,"validation")
    if F.get("schema")!="WT2V1" or any(F["source"][k]!=source[k]for k in ("sha256","bytes","docs","offsets_sha256")) or tuple(F["source"]["document_sha256"])!=tuple(source["document_sha256"]):
        raise ValueError("actual prior validation frozen source")
    if F["dataset"]["requested_url"]!=VAL_URL or F["dataset"]["member"]!=VAL_MEMBER or R.get("complete")is not True or R.get("freeze_sha256")!=fh or R.get("requested_url")!=VAL_URL or R.get("revision")!=REV or R.get("member")!=VAL_MEMBER:
        raise ValueError("actual entire prior official validation retrieval")
    if not F["frozen_unix"]<=R["started_unix"]<=R["completed_unix"] or V.get("freeze_sha256")!=fh or R.get("parquet_sha256")!=V.get("parquet_sha256")or R.get("parquet_bytes")!=V.get("parquet_bytes")or V.get("heading_defined_docs")!=len(H):
        raise ValueError("actual prior validation serializer binding")
    if A.get("schema")!="WT2V1"or A.get("split")!="validation"or A.get("freeze_sha256")!=fh or A.get("raw_original_sha256")!=h or A.get("original_docs")!=len(H)or A.get("original_bytes")!=O[-1]or A.get("serializer_metadata",{}).get("sha256")!=paths["validation_original_metadata"]["sha256"]or A.get("retrieval",{}).get("sha256")!=paths["validation_retrieval"]["sha256"]:
        raise ValueError("actual prior admitted metadata binds full validation")
    return dict(sha256=h,bytes=O[-1],docs=len(H),offsets_sha256=offset_sha(O),document_sha256=H,files=paths)

def package_identity():
    """Bind actual numpy/pyarrow runtime without requiring Torch.
    Explicit evaluator native libraries are separately frozen."""
    runtime,external,numerical=runtime_identity(False);runtime["packages"]={}
    roots=[]
    for name in ("numpy","pyarrow"):
        spec=importlib.util.find_spec(name)
        if spec is None or not spec.origin:raise ValueError("actual serializer/evaluation runtime absent")
        p=Path(spec.origin).resolve();dist=importlib.metadata.distribution(name);rec=dist.read_text("RECORD")
        runtime["packages"][name]=dict(version=dist.version,origin=str(p),record_sha256=None if rec is None else sha(rec.encode()))
        external.append(str(p))
        if name=="numpy":so=tuple(p.parent.glob("**/_multiarray_umath*.so"))
        else:so=tuple(p.parent.glob("lib*.so"))
        if not so:raise ValueError("actual package native core absent")
        roots.extend(str(q.resolve())for q in so)
    return runtime,external,roots

def freeze(spec,out):
    S=load(spec);out=new_path(out);cap=as_cap(S["as_limit"]);sec=number(S["evaluation_seconds"]);hard=number(S["hard_seconds"])
    if hard<sec:raise ValueError("actual hard evaluation deadline below soft")
    bits=integer(S["tick_bits"],2)
    if bits>55:raise ValueError("actual directed native ticks")
    tr=file_record(S["train_metadata"]);h,O,H=validate_meta(load(tr["path"]),"train")
    source=dict(sha256=h,bytes=O[-1],docs=len(H),offsets_sha256=offset_sha(O),document_sha256=H,metadata=tr)
    V=prior_documents(S,source)
    paths={k:str(Path(S["paths"][k]).resolve())for k in PATH_KEYS}
    if set(S["paths"])!=set(PATH_KEYS)or len(set(paths.values())|{str(out.resolve())})!=len(PATH_KEYS)+1:raise ValueError("actual unique frozen output paths")
    for p in paths.values():new_path(p);new_path(p+".part")
    p=str(Path(S["rop_cp"]).resolve());r=Path(p).read_bytes()
    rr=file_record(S["rop_report"]);R=load(rr["path"])
    if not report_source(R,source):raise ValueError("actual ROP full source must bind framing")
    Z=R["result"];z=Z["result"];T=Z["native"]
    if Z.get("complete")is not True or T.get("complete")!=1 or Z["bits"]!=bits or R["bits"]!=bits or T["requested"]!=O[-1]or T["visited"]!=O[-1]or T["docs"]!=len(H)or R["cp_sha256"]!=sha(r)or z["cp_sha256"]!=sha(r)or R["cp_bytes"]!=len(r)or z["cp_bytes"]!=len(r)or not 0<z["paid_lo"]<=z["paid_hi"]:
        raise ValueError("actual independently decoded complete strict TRAIN winner required")
    # Freeze independently decoded complete TRAIN local controls.
    # Compare their certified actual paid lower against physical OFF.
    # This is strongest actually measured offered local checkpoint,
    # not an exclusion of arbitrary local predictors.
    lf=file_record(S["local_score_report"]);L=load(lf["path"])
    if not report_source(L,source):raise ValueError("actual local full source must bind framing")
    if L["remote_cp_sha256"]!=sha(r)or L["old_dgr_sha256"]!=R["old_dgr_sha256"]or L["bits"]!=bits or set(L["result"])!={"global","matched"}:raise ValueError("actual same independently scored local controls")
    local_reports=[lf]+[file_record(x)for x in S.get("local_proposal_reports",[])]
    best={};names={0:"local_global",1:"local_matched"}
    for m,k in ((0,"global"),(1,"matched")):
        q=L["result"][k];y=q["result"];T=q["native"];x=str(Path(S["local_"+k+"_cp"]).resolve());b=Path(x).read_bytes()
        if q.get("complete")is not True or T.get("complete")!=1 or q["bits"]!=bits or T["requested"]!=O[-1]or T["visited"]!=O[-1]or T["docs"]!=len(H)or y["cp_sha256"]!=sha(b)or y["cp_bytes"]!=len(b)or y["old_cp_sha256"]!=z["old_cp_sha256"]or y["old_cp_bytes"]!=z["old_cp_bytes"]or y["fee"]!=8*(len(b)-z["old_cp_bytes"])*(1<<bits)or y["paid_lo"]!=y["raw_lo"]-y["fee"]or y["paid_hi"]!=y["raw_hi"]-y["fee"]or y["paid_lo"]>y["paid_hi"]:
            raise ValueError("actual complete independent matched local score")
        canonical_arms(r,{names[m]:b})
        best[m]=(y["paid_lo"],x,b)if y["paid_lo"]>0 else(0,None,None)
    A=canonical_arms(r,{names[m]:best[m][2]for m in best},bool(S.get("include_fng",False)))
    if sha(A["bop"])!=z["old_cp_sha256"]or len(A["bop"])!=z["old_cp_bytes"]or sha(A["dgr"])!=R["old_dgr_sha256"]or z["fee"]!=8*(len(r)-len(A["bop"]))*(1<<bits)or z["paid_lo"]!=z["raw_lo"]-z["fee"]or z["paid_hi"]!=z["raw_hi"]-z["fee"]:raise ValueError("actual nested source score/fee identity")
    reports={"rop":rr,"bop":file_record(S["bop_report"]),"dgr":file_record(S["dgr_report"])}
    framing_binds={"rop":True,"local":True}
    for k in ("bop","dgr"):
        q=load(reports[k]["path"]);framing_binds[k]=report_source(q,source)
        if q["cp_sha256"]!=sha(A[k])or q["cp_bytes"]!=len(A[k]):raise ValueError("actual prior source accepted checkpoint")
    models={k:checkpoint(b,"embedded exact old"if k in ("bop","dgr","fng")else"actual complete TRAIN accepted"if k=="rop"else"frozen local OFF/control",
                p if k=="rop" else (best[0][1]if k=="local_global"else best[1][1]if k=="local_matched"else None))for k,b in A.items()}
    # A local with no strict positive paid lower is explicit BOP
    # alias, not a new zero-coded checkpoint or global exclusion.
    if models["local_global"]["path"] is None and A["local_global"]!=A["bop"] or models["local_matched"]["path"] is None and A["local_matched"]!=A["bop"]:raise AssertionError("actual local OFF alias")
    ev=file_record(S["evaluator"]);ser=file_record(Path(__file__).with_name("phase147_test_serialize.py"));runner=file_record(__file__)
    runtime,ext,roots=package_identity();libs={k:file_record(v)for k,v in S["libraries"].items()}
    if not libs:raise ValueError("actual preregistered native evaluator libraries")
    native_roots=sorted(set(roots+[v["path"]for v in libs.values()]))
    files=local_closure([runner["path"],ser["path"],ev["path"]],Path(__file__).resolve().parent,S.get("extra_files",()))
    M=dict(schema=TAG,frozen_unix=time(),spec=file_record(spec),source=source,previous_validation=V,
        dataset=dict(repo=REPO,revision=REV,member=MEMBER,requested_url=URL,split="test",serializer=ser,
            duplicate_policy="exact whole heading-doc SHA exclusion against all TRAIN and entire fetched official VALIDATION; later TEST repeats; official first order"),
        models=models,reports=reports,local_reports=local_reports,source_report_framing_explicit=framing_binds,local_reference_sha256=sha(r),
        local_selection={names[m]:dict(train_paid_lower_ticks=best[m][0],off=best[m][1]is None)for m in best},
        evaluation=dict(geometry="full-only",warm_bytes=0,primary="directed ROP vs embedded BOP full raw and paid gain; same admitted full document targets",
            comparison_arms=list(A),fee="full physical CP bytes once; incremental paired fee exact",no_tuning=True,
            evaluator=ev,scope="one prospective official TEST frozen source models; not reasoning quality or finite-suffix memory assay"),
        resources=dict(as_limit=cap,evaluation_seconds=sec,hard_seconds=hard,fetch_seconds=number(S["fetch_seconds"]),admit_seconds=number(S["admit_seconds"]),tick_bits=bits),
        paths=paths,runner=runner,libraries=libs,runtime=runtime,runtime_python_sha256=shafile(runtime["python"]),
        decoder_files=[file_record(v)for v in sorted(set(files+ext))],native_roots=native_roots,
        native_files=[file_record(v)for v in native_closure(native_roots)])
    M["freeze_cost"]=dict(seconds=monotonic()-START,peak_rss_kib=rss())
    atomic_json(out,M)
    print(json.dumps(dict(freeze_sha256=shafile(out),model_bytes={k:v["bytes"]for k,v in models.items()},local_selection=M["local_selection"],geometry="full-only")),flush=True)
    return M

def frozen(path,verify_runtime=False):
    M=load(path)
    if M.get("schema")!=TAG or M["runner"]["sha256"]!=shafile(__file__)or M["dataset"]["repo"]!=REPO or M["dataset"]["revision"]!=REV or M["dataset"]["member"]!=MEMBER or M["dataset"]["requested_url"]!=URL or M["evaluation"]["geometry"]!="full-only":raise ValueError("actual frozen prospective TEST contract")
    if verify_runtime:
        check_file(M["spec"]);check_file(M["source"]["metadata"]);check_file(M["dataset"]["serializer"]);check_file(M["evaluation"]["evaluator"])
        for q in list(M["reports"].values())+M["local_reports"]+list(M["previous_validation"]["files"].values())+M["decoder_files"]+M["native_files"]:check_file(q)
        for x in M["models"].values():
            if x["path"] is not None:check_file(dict(path=x["path"],sha256=x["sha256"]))
        R,_,_=package_identity()
        if R!=M["runtime"]or shafile(R["python"])!=M["runtime_python_sha256"]or native_closure(M["native_roots"])!=[x["path"]for x in M["native_files"]]:raise ValueError("actual frozen runtime changed")
    return M

def model_bytes(M):
    A=M["models"];r=Path(A["rop"]["path"]).read_bytes()
    L={k:None if A[k]["path"]is None else Path(A[k]["path"]).read_bytes()for k in ("local_global","local_matched")}
    D=canonical_arms(r,L,"fng"in A)
    if set(D)!=set(A)or any(sha(b)!=A[k]["sha256"]or len(b)!=A[k]["bytes"]for k,b in D.items()):raise ValueError("actual frozen canonical nested model identity")
    return D

def fetch(path):
    import urllib.request
    M=frozen(path);as_cap(M["resources"]["as_limit"]);t=START;end=t+M["resources"]["fetch_seconds"];M=frozen(path,True);remaining(end)
    P=M["paths"];out=new_path(P["parquet"]);receipt=new_path(P["retrieval"]);tmp=new_path(str(out)+".part")
    for k in ("original_metadata","admitted_raw","admitted_metadata","score"):new_path(P[k])
    H=hashlib.sha256();N=0;wall_start=time()
    try:
        req=urllib.request.Request(URL,headers={"User-Agent":"WT2T1-prospective-frozen-test"})
        with urllib.request.urlopen(req,timeout=remaining(end))as r,open(tmp,"xb")as f:
            while True:
                remaining(end);b=r.read(io.DEFAULT_BUFFER_SIZE)
                if not b:break
                stat=os.fstatvfs(f.fileno())
                if stat.f_bavail*stat.f_frsize<len(b):raise Refused("actual TEST disk headroom")
                if f.write(b)!=len(b):raise OSError("actual short parquet write")
                H.update(b);N+=len(b)
            f.flush();os.fsync(f.fileno())
        remaining(end);os.replace(tmp,out)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    R=dict(schema=TAG,complete=True,freeze_sha256=shafile(path),repo=REPO,revision=REV,member=MEMBER,requested_url=URL,
        parquet_sha256=H.hexdigest(),parquet_bytes=N,started_unix=wall_start,completed_unix=time(),seconds=monotonic()-t,peak_rss_kib=rss())
    atomic_json(receipt,R);print(json.dumps(R),flush=True)

def admission_plan(M,O,H):
    train=set(M["source"]["document_sha256"]);valid=set(M["previous_validation"]["document_sha256"]);seen=set();keep=[]
    C={k:0 for k in ("train_duplicate_docs","train_duplicate_bytes","validation_duplicate_docs","validation_duplicate_bytes","test_repeat_docs","test_repeat_bytes")}
    for j,(a,b,h)in enumerate(zip(O,O[1:],H)):
        k="train_duplicate"if h in train else"validation_duplicate"if h in valid else"test_repeat"if h in seen else None
        if k is not None:C[k+"_docs"]+=1;C[k+"_bytes"]+=b-a
        else:seen.add(h);keep.append(j)
    return tuple(keep),C

def retrieval(M,path):
    R=load(M["paths"]["retrieval"])
    if R.get("schema")!=TAG or R.get("complete")is not True or R.get("freeze_sha256")!=shafile(path)or R.get("repo")!=REPO or R.get("revision")!=REV or R.get("member")!=MEMBER or R.get("requested_url")!=URL or not M["frozen_unix"]<=R["started_unix"]<=R["completed_unix"]:raise ValueError("actual post-freeze pinned TEST acquisition")
    digest(R["parquet_sha256"]);integer(R["parquet_bytes"],1)
    return R

def admit(path):
    M=frozen(path);as_cap(M["resources"]["as_limit"]);t=START;end=t+M["resources"]["admit_seconds"];M=frozen(path,True);remaining(end);P=M["paths"]
    r=retrieval(M,path);root=shafile(path)
    meta0=new_path(P["original_metadata"]);out=new_path(P["admitted_raw"]);meta=new_path(P["admitted_metadata"]);tmp=new_path(str(out)+".part");new_path(P["score"])
    raw,V=serialize_test(P["parquet"],root,r["parquet_sha256"],r["parquet_bytes"]);h,O,H=validate_meta(V,"test")
    keep,C=admission_plan(M,O,H)
    if not keep:raise Refused("actual no independent nonduplicate TEST documents")
    Q=[0];B=bytearray()
    for j in keep:
        remaining(end);B.extend(memoryview(raw)[O[j]:O[j+1]]);Q.append(len(B))
    if len(raw)!=O[-1]or sha(raw)!=h or sum(C[k]for k in C if k.endswith("_bytes"))+len(B)!=len(raw):raise ValueError("actual deterministic admission extent")
    remaining(end);atomic_json(meta0,V)
    # Private raw only. Metadata contains digest/ordinal inventory,
    # not corpus. Reports display aggregate counts, never identities.
    try:
        fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        with os.fdopen(fd,"wb")as f:
            if f.write(B)!=len(B):raise OSError("actual short admitted TEST write")
            f.flush();os.fsync(f.fileno())
        os.replace(tmp,out)
    except BaseException:
        if tmp.exists():tmp.unlink()
        raise
    D=dict(schema=TAG,repo=REPO,revision=REV,split="test",freeze_sha256=root,raw_original_sha256=h,
        original_docs=len(H),original_bytes=len(raw),bytes=len(B),docs=len(Q)-1,sha256=sha(B),offsets=Q,
        document_sha256=[H[j]for j in keep],original_document_ordinals=keep,
        retrieval=file_record(P["retrieval"]),serializer_metadata=file_record(meta0),**C,
        scope="exact whole-doc hash exclusion before all model scores; train and entire prior validation; no near-duplicate claim",
        admission_seconds=monotonic()-t,admission_peak_rss_kib=rss())
    atomic_json(meta,D)
    print(json.dumps({k:v for k,v in D.items()if k not in ("offsets","document_sha256","original_document_ordinals","retrieval","serializer_metadata")}),flush=True)

def admitted(M,path):
    """Independent deterministic admission reconstruction from frozen
    original metadata, no duplicate raw traversal by evaluator."""
    P=M["paths"];new_path(P["score"]);R=retrieval(M,path);root=shafile(path)
    D=load(P["admitted_metadata"]);raw=Path(P["admitted_raw"]).read_bytes();h,O,H=validate_meta(D,"test")
    V=load(check_file(D["serializer_metadata"]));h0,Q,U=validate_meta(V,"test")
    if D.get("schema")!=TAG or D.get("freeze_sha256")!=root or V.get("freeze_sha256")!=root or D["serializer_metadata"]["path"]!=P["original_metadata"]or D["retrieval"]!=file_record(P["retrieval"])or R["parquet_sha256"]!=V["parquet_sha256"]or R["parquet_bytes"]!=V["parquet_bytes"]:raise ValueError("actual admitted TEST retrieval/frame identity")
    J,C=admission_plan(M,Q,U)
    if tuple(D["original_document_ordinals"])!=J or tuple(U[j]for j in J)!=H or tuple(Q[j+1]-Q[j]for j in J)!=tuple(b-a for a,b in zip(O,O[1:]))or any(D[k]!=v for k,v in C.items())or D["original_docs"]!=len(U)or D["original_bytes"]!=Q[-1]or D["raw_original_sha256"]!=h0:raise ValueError("actual complete deterministic TEST admission")
    if len(raw)!=O[-1]or sha(raw)!=h or tuple(sha(memoryview(raw)[a:b])for a,b in zip(O,O[1:]))!=H or len(H)+sum(C[k]for k in C if k.endswith("_docs"))!=len(U)or len(raw)+sum(C[k]for k in C if k.endswith("_bytes"))!=Q[-1]:raise ValueError("actual admitted same target positions")
    return raw,O,J,D

def main():
    p=argparse.ArgumentParser();q=p.add_subparsers(dest="command",required=True)
    f=q.add_parser("freeze");f.add_argument("--spec",required=True);f.add_argument("--out",required=True)
    for name in ("fetch","admit"):x=q.add_parser(name);x.add_argument("--freeze",required=True)
    a=p.parse_args()
    if a.command=="freeze":freeze(a.spec,a.out)
    elif a.command=="fetch":fetch(a.freeze)
    else:admit(a.freeze)
if __name__=="__main__":main()

