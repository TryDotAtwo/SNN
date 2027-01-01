"""Actual natural TRAIN raw graph direct-control admission. ROOT ONLY.

No TEST, no new old observer/PPM/grammar traversal. Source input and old
target packets already authorized and independently verified. All
arguments are actual resource/offer choices; source incomplete groups
remain unresolved. Strict proposal needs decoded independent replay.
"""
import sys,json,base64,hashlib,time,resource
from pathlib import Path
from fractions import Fraction as F
from joint_latent_parse import Limits,Refused
from raw_graph_language import base_jml
from raw_graph_admission import primitive_features,Group,run,gate_choice,restrict
from raw_graph_old_mass import masses
from phase194_joint_local import read_jml

def source():
    m=json.loads(Path("phase183_wikitext_source.json").read_text());f=Path("phase183_wikitext_inputs.private.jsonl");z=f.read_bytes()
    A=tuple(tuple(base64.b64decode(q[k],validate=True)for k in ("source","query"))for q in map(json.loads,z.splitlines()))
    H=hashlib.sha256()
    for ab in A:
        for w in ab:H.update(w)
    N=sum(len(w)for ab in A for w in ab)
    if H.hexdigest()!=m["sha256"] or N!=m["bytes"] or len(A)*2!=m["fields"]:
        raise ValueError("actual same natural TRAIN source framing/hash")
    pbi=Path("phase183_wikitext_ppm_byte.private.bin").read_bytes();rli=Path("phase192_natural_local_ratio.private.bin").read_bytes()
    return A,pbi,rli,dict(source_jsonl_sha256=hashlib.sha256(z).hexdigest(),raw_sha256=H.hexdigest(),
        pbi_sha256=hashlib.sha256(pbi).hexdigest(),rli_sha256=hashlib.sha256(rli).hexdigest(),bytes=N,fields=len(A)*2,events=N+len(A)*2)

def main(old_path,seconds,records,reset,config,out):
    start=time.perf_counter();M=json.loads(Path(config).read_text())if config!="-"else {}
    A,pbi,rli,binding=source();old=Path(old_path).read_bytes();base=Path("phase192_natural_local_local.private.bin").read_bytes()
    if base_jml(old)!=base:raise ValueError("actual same strongest natural JML shadows")
    bits=M.get("bits",24)
    if type(bits)is not int or bits<2:raise ValueError("actual requested score ticks")
    # Root supplies actual physical named record budget and reset.
    B,F0=primitive_features(old,records=records)
    if "groups" in M:
        G=tuple(Group(tuple(q["features"]),q.get("phases",3))for q in M["groups"])
    else:
        # All actual primitive feature controls, empty-context law once.
        # No claim these exhaust useful conjunctions/operations.
        G=(Group(()),)+tuple(Group((i,))for i,f in enumerate(F0)if not(f.tag==0 and f.args==(0,)))
    # Named visit UPPER for THIS primitive feature/direct table route:
    # each group event 1+arity plus one moment and two count increments;
    # shared clock primitive reads, one delimiter scan/byte, total
    # completed-segment body bytes <=N and segments <=events. Old fixed
    # finite state supports at most K, 3 possible tags/event. Not wall.
    _,_,J=read_jml(base);C0,_=restrict(F0,Group(tuple(sorted({i for g in G for i in g.features}))))
    keep=max((f.args[0]+1 for f in C0 if f.tag in (1,2,3,4)),default=0);body=any(f.tag in (1,2,3)for f in C0);split=bool(keep or any(f.tag==6 for f in C0))
    ds=tuple(J.G.tok.words[i]for q in (J.G.source_delims,J.G.query_delims)for i in q)if split else ()
    dmax=max(map(len,ds),default=0);rmax=max(dmax,max((f.args[0]for f in C0 if f.tag==0),default=0))
    arity=max((len(t.namespaces)for t in J.G.templates),default=0)
    # Clock-only conservative named retention bound: recent+one body
    # buffer+keep old and one newly completed segment (raw and disjoint
    # captures each <=body cap). Combined table capacity is enforced
    # independently and may defer individual offers. No arbitrary share.
    fixed=rmax+dmax+(keep+1)*(6+arity)if body else rmax+(keep+1)*6 if keep else rmax
    slope=1+2*(keep+1)if body else 0
    if fixed>records:raise Refused("actual causal clock named capacity")
    observed=max((len(w)for ab in A for w in ab),default=0)
    sem=min(observed,max(0,(records-fixed)//slope))if body else 0
    cap=M.get("segment_limit",sem)
    if type(cap)is not int or cap<0 or fixed+slope*cap>records:raise Refused("actual declared segment semantic capacity")
    D=max((sum(1+len(J.G.tok.words[i])for i in q)for q in (J.G.source_delims,J.G.query_delims)),default=0)if split else 0
    K=0
    if old!=base:
        from causal_evidence_training import FixedModel
        K=len(FixedModel.read(old).machine.group)
    N=binding["bytes"];E=binding["events"]
    quote=len(F0)+E*(len(C0)+sum(4+len(g.features)for g in G)+(3 if not K else 2+4*K))+N*(2+D+len(J.G.templates))+2*E
    capwork=M.get("work",quote)
    if type(capwork)is not int or capwork<0:raise ValueError("actual named work budget")
    remain=seconds-(time.perf_counter()-start)
    if remain<=0:raise RuntimeError("actual preparation exhausted wall")
    L=Limits(min(quote,capwork),records,remain,bits=M.get("integer_bits"));L.charge(len(F0))
    prep=time.perf_counter();stats={}
    Q=run(old,B,F0,G,A,masses(A,old,pbi,rli,owner_certified=True,stats=stats,L=L),L,bits,
        reset=reset,segment_limit=cap,owner_certified=True,refinement_upper=bool(M.get("refinement_upper",False)))
    scan=time.perf_counter();rows=[];scale=1<<bits
    for i,(g,q)in enumerate(zip(G,Q["groups"])):
        r=dict({k:v for k,v in q.items()if k not in ("moments","group")},group=list(g.features),phases=g.phases)
        if q["complete"]:
            if q["moments"].events!=binding["events"]:raise AssertionError("actual full score extent")
            def admit(n):
                L.take(n);L.release(n)
            try:
                L.charge(0);rawU=q["moments"].upper_all(bits)
                c=gate_choice(old,B,F0,g,q,bits,reset=reset,segment_limit=cap,admit=admit);L.charge(0)
                r.update(decision_complete=True,raw_all_gate_upper_bits=rawU/scale,
                    physical_paid_upper_bits=rawU/scale-q["minimum_fee_bits"],paid_lower_bits=c.lower/scale,
                    paid_upper_bits=c.upper/scale,status=c.status,proposals=c.proposals)
                if c.cp is not None:
                    z=Path(out+f".group{i}.proposal.private.bin");z.write_bytes(c.cp);r.update(proposal_bytes=len(c.cp),proposal_sha256=hashlib.sha256(c.cp).hexdigest())
            except Refused as e:r.update(decision_complete=False,reason=str(e))
        rows.append(r)
    result=dict(scope="same complete natural TRAIN strongest stopped old law, direct append typed context offers; no heldout or final trained graph score",
        binding=dict(binding,old_sha256=hashlib.sha256(old).hexdigest(),old_bytes=len(old)),complete=Q["complete"],source_complete=Q["source_complete"],
        events=Q["events"],fields=Q["fields"],reason=Q["reason"],reset=reset,segment_limit=cap,
        clock_only_named_upper=fixed+slope*cap,observed_field_upper=observed,source_union_features=len(C0),named_work_upper=quote,named_work_cap=min(quote,capwork),features=[dict(namespace=f.namespace,tag=f.tag,args=f.args)for f in F0],groups=rows,old_state_enclosure=stats,limits=Q["limits"],
        prep_seconds=prep-start,scan_seconds=scan-prep,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+".json").write_text(json.dumps(result,indent=2));return result

if __name__=="__main__":
    if len(sys.argv)!=7:raise SystemExit("old-cp seconds records reset config-json-or-- output-prefix")
    print(json.dumps(main(sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6]),indent=2))

