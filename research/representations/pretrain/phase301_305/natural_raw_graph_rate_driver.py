"""Same natural TRAIN Phase301 actual 13-column raw graph rate panel.

ROOT ONLY. One exact source count-table replay using existing same
PBI/RLI packets; retain all aligned ratio columns for later joint
structural decision, no old observer replay. One directed point per
group by default, further physical width proposals only if requested.
"""
import sys,json,hashlib,time,resource
from pathlib import Path
from fractions import Fraction as F
from joint_latent_parse import Limits,Refused
from natural_raw_graph_admission_driver import source
from raw_graph_admission import primitive_features,Group,physical
from raw_graph_old_mass import masses
from raw_graph_rate_panel import collect,Native,fit
from raw_graph_language import minimum_bytes

def main(prior_path,old_path,lib,seconds,records,tape_cap,out,point_cap=1):
    start=time.monotonic();prior_raw=Path(prior_path).read_bytes();P=json.loads(prior_raw)
    if not P["complete"]or not P["source_complete"]or any(not q["complete"]for q in P["groups"]):raise ValueError("actual complete previous source phase")
    A,pbi,rli,binding=source();old=Path(old_path).read_bytes();binding.update(old_sha256=hashlib.sha256(old).hexdigest(),old_bytes=len(old))
    if binding!=P["binding"]:raise ValueError("actual same source/old ledger identities")
    N=binding["events"];reset=P["reset"];cap=P["segment_limit"];bits=24
    # The previous source report exact point ticks used this requested
    # precision; no new gate search scale. Actual prior config can
    # explicitly record a different precision in later use.
    bits=P.get("bits",bits)
    B,F0=primitive_features(old,records=records);G=tuple(Group(tuple(q["group"]),q["phases"])for q in P["groups"])
    fs=[dict(namespace=f.namespace,tag=f.tag,args=f.args)for f in F0]
    if json.loads(json.dumps(fs))!=P["features"]:raise ValueError("actual same primitive feature bank")
    for g,q in zip(G,P["groups"]):
        M=physical(old,B,F0,g,F(1,2),reset=reset,segment_limit=cap)
        if minimum_bytes(M)!=q["minimum_cp_bytes"]:raise ValueError("actual same physical offer price")
    left=seconds-(time.monotonic()-start)
    if left<=0:raise Refused("actual preparation exhausted wall")
    L=Limits(P["named_work_cap"],records,left);L.charge(len(F0));stats={}
    try:
        Q=collect(old,B,F0,G,A,masses(A,old,pbi,rli,owner_certified=True,stats=stats,L=L),L,
            reset=reset,segment_limit=cap,N=N,output_prefix=out,tape_bytes=tape_cap,owner_certified=True,
            prior_hits=tuple(q["hit_support"]for q in P["groups"]))
    except Refused as e:Q=dict(complete=False,events=0,fields=0,reason=str(e),limits=L.receipt())
    if not Q["complete"]:
        R=dict(scope="actual resource-partial source ratio collection, no complete column or rate bound",
            binding=binding,complete_source=False,collection=Q,seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        Path(out+".json").write_text(json.dumps(R,indent=2));return R
    for x,q in zip(Q["columns"],P["groups"]):
        if any(x[k]!=q[k]for k in ("retained_contexts","distinct_final_edges","RGI1_edge_payload_lower_bytes")):
            raise ValueError("actual same previous graph state geometry")
    manifest=dict(Q,binding=binding,previous_report_sha256=hashlib.sha256(prior_raw).hexdigest(),
        old_context_state_enclosure=stats,reset=reset,segment_limit=cap,features=fs,
        format="column-major aligned little-endian R32 ratio boxes; all raw byte/STOP events, inactive and true neutral1, misses0",
        scope="actual same complete natural TRAIN direct graph head trajectories, gate-independent, no heldout")
    z=Path(out+".columns.private.json")
    if z.exists():raise FileExistsError("actual complete packet manifest already exists")
    z.write_text(json.dumps(manifest,indent=2))
    scan=time.monotonic();native=None if lib=="-"else Native(lib);rows=[];S=1<<bits;deadline=start+seconds
    for i,(g,col)in enumerate(zip(G,Q["columns"])):
        r=fit(col,old,B,F0,g,bits,reset=reset,segment_limit=cap,native=native,deadline=deadline,
            limb_cap=tape_cap,point_cap=point_cap)
        best=r.pop("best")
        if best is not None:
            cp,point,paid,fee=best;p=Path(out+f".group{i}.proposal.private.bin")
            if p.exists():raise FileExistsError("actual private proposal file already exists")
            p.write_bytes(cp);r.update(proposal_bytes=len(cp),proposal_sha256=hashlib.sha256(cp).hexdigest(),proposal_rate=str(point.rate),proposal_paid_ticks=paid)
        U=r["paid_upper_ticks"]
        r.update(group=list(g.features),phases=g.phases,RGI1_edge_payload_lower_bytes=col["RGI1_edge_payload_lower_bytes"],
            paid_initial_upper_bits=None if U is None else U/S,
            paid_with_RGI1_edge_payload_upper_bits=None if U is None else U/S-8*col["RGI1_edge_payload_lower_bytes"],
            paid_lower_bits=r["paid_lower_ticks"]/S)
        rows.append(r)
    R=dict(scope="actual complete aligned source rate panel, concavity/curvature all-rate U, finite priced points only; state lower ONLY actual RGI1 edge codec, no final trained state score",
        binding=binding,columns_manifest=str(z),complete_source=True,complete_all_rate_bounds=all(q["raw_all_rate_upper_ticks"]is not None for q in rows),
        bits=bits,point_cap=point_cap,groups=rows,source_seconds=Q["seconds"],prep_and_columns_seconds=scan-start,
        score_seconds=time.monotonic()-scan,seconds=time.monotonic()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path(out+".json").write_text(json.dumps(R,indent=2));return R

if __name__=="__main__":
    if len(sys.argv)not in(8,9):raise SystemExit("prior-json old-cp library-or-- seconds records tape-byte-cap output-prefix [point-cap]")
    print(json.dumps(main(sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7],int(sys.argv[8])if len(sys.argv)==9 else 1),indent=2))

