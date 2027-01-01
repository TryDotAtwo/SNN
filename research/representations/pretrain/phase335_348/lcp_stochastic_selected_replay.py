"""Root-only exact replay of the ALREADY selected Phase335 support birth.

No exposure, no new rate/map/row fitting, no raw/heldout read. Reuse
the actual prior complete source finite proof CP and accepted native
anchor. One immutable actual physical route. Cheap complete decoded
deterministic endpoint first; correlated interior exact reset-FX score.
All CP prices relative to original actual CP596. Previously proven
finite lower retained if optional exact replay refuses.
"""
import json,sys,time,resource
from pathlib import Path
from hashlib import sha256
from array import array
from fractions import Fraction as F
from joint_latent_parse import Limits,Arithmetic,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from latent_rule_provenance import Arena
from latent_stack_content import Model
from latent_stack_language import Tickets
from latent_key_partition import Packet
from lsp_support_birth import Edit,Direction
from lsp_support_materialize import materialize
from sparse_relative_heads import PackedSource,decoded_color_score
from latent_content_terms import deterministic
from sparse_relative_heads_native import Native
from lcp_stochastic_source_driver import absolute_ticks,check
import lcp_reset_trace as RS

REFUSALS=(Refused,WorkRefused,MemoryError)

def deterministic_model(M):
    return len(M.prior.terms)==1 and all(o.default is None or len(o.default.terms)==1 and all(len(r.terms)==1 for j,r in o.rows)for o in M.ops)

def endpoint_score(T,M,Q,A,bits):
    """Native exact complete deterministic head replay on the verified
    physical route. If endpoint not deterministic or optional native
    path refuses, exact same decoded reset-FX point fallback."""
    L=A.L;T.check(M);n=Q.N;S=1<<bits;native_refusal=None;H=Arena(L)
    if deterministic_model(M):
        try:
            O=[];v=0
            for t in M.types:O.append(v);v+=t.dim
            if v>2**32:raise Refused("actual packed deterministic colors width")
            H.add(n);C=array("I");check(C.itemsize==4 and sys.byteorder=="little","actual packed color ABI")
            types=[M.initial];states=[M.prior.terms[0][0]];resets=iter(T.ends);end=next(resets)
            for i in range(n):
                C.append(O[types[-1]]+states[-1]);L.charge();a,b=T.offsets[i:i+2]
                for j in T.ops[a:b]:
                    o=M.ops[j];k=len(o.inputs);check(tuple(types[-k:])==o.inputs,"actual decoded physical input types");z=deterministic(M,j,tuple(states[-k:]));L.charge(1+k)
                    if o.mode:types.append(o.output);states.append(z)
                    else:types[-k:]=[o.output];states[-k:]=[z]
                if i+1==end:
                    types=[M.initial];states=[M.prior.terms[0][0]];end=next(resets,None)
            check(len(C)==n and end is None and types==[M.initial],"actual complete deterministic physical trajectory")
            H.add(n);p=C.tobytes();del C;H.drop(n)
            q=decoded_color_score(Q,M,p,owner_certified=True,native=Native("./libsparse_relative_heads_native.so"))
            check(q["complete"] and q["events"]==n and q["cp"]==M.wire(),"actual complete independently decoded native endpoint")
            return tuple(q["raw"]),dict(mode="deterministic native exact point on actual routed source",events=n,colors_sha256=sha256(p).hexdigest(),named=L.receipt())
        except REFUSALS+(OSError,)as err:native_refusal=str(err)
        finally:H.close()
    else:H.close()
    r=RS.score(T,M,A,owner_certified=True);return absolute_ticks(r.segments,A,bits),dict(mode=r.mode,receipt=r.receipt,optional_native_refusal=native_refusal)

def bind_source(L,W,bits):
    Jp=Path("phase314_global_target_ledger.private.json");Jb=Jp.read_bytes();J=json.loads(Jb);K=json.loads(Path("phase306_natural_key_geometry.json").read_text());R0=json.loads(Path("phase326_affine_runtime.json").read_text());F0=json.loads(Path("phase335_stochastic_support.json").read_text())
    N=J["events"];s=bytes.fromhex(J["binding"]["source_jsonl_sha256"]);o=bytes.fromhex(J["binding"]["old_sha256"])
    check(R0["complete"] and R0["actual_term_color_parity"]and R0["events"]==N and R0["fields"]==J["binding"]["fields"],"actual accepted native anchor receipt")
    check(all(J["binding"][k]==K["binding"][k]for k in("source_jsonl_sha256","raw_sha256","events")),"actual same complete source/target schedule")
    a=next(q for q in K["offers"]if q["id"]==0);c=Path("phase306_natural_key_geometry.0.cp.private.bin").read_bytes();p=Path("phase306_natural_key_geometry.0.schedule.private.bin").read_bytes()
    check(sha256(c).hexdigest()==a["cp_sha256"]and sha256(p).hexdigest()==a["packet_sha256"],"actual structural receipt");P=Packet.read(p,s,c,expected_events=N)
    base=Path("phase325_affine_joint_fit.proposal.private.bin").read_bytes();check(sha256(base).hexdigest()==R0["cp_sha256"]and len(base)==596==R0["cp_bytes"],"actual original accepted CP596")
    M=Model.read(base);check(M.wire()==base and sha256(M.old).digest()==o,"actual canonical strong old law")
    B=dict(source_token=s.hex(),old_token=o.hex(),schedule_token=sha256(p).hexdigest(),target_token=sha256(Jb).hexdigest(),events=N,fields=R0["fields"],reference=R0["cp_sha256"])
    P0=F0["probe"];Z=P0["single"];I=Z["interior"];e=P0["selected"]["edit"]
    check(F0["complete_trace"]and F0["binding"]==B and P0["complete_exposure"]and P0["scale_bits"]==bits==24 and P0["original_sha256"]==sha256(base).hexdigest(),"actual already complete whole-source Phase335 exposure/mark receipt")
    check(Z["native_anchor_interval_overlap"]and Z["segments"]==R0["resets"]and e==dict(op=3,kind="input",row=1,output=0),"actual fixed prior chosen row; no reselection")
    w=Path("phase335_stochastic_support.single.interior.private.bin").read_bytes();h="05dcec82a9c323f7faeb67f250e1663bfbea3b222ac05c10cab4fc4881c6e080"
    check(len(w)==607==I["cp_bytes"]and sha256(w).hexdigest()==h==I["cp_sha256"]and I["rate"]=="1/4"and I["fee_bits"]==88 and I["finite_raw_lower_ticks"]==17113333291 and I["finite_paid_lower_ticks"]==15636938283,"actual prior finite proof and immutable CP607")
    q=Edit(e["op"],e["kind"],e["row"],Tickets(((e["output"],1),)));D=Direction(M,(q,),owner_certified=True)
    Y=Model.read(w);C=materialize(M,D,FractionQuarter,L);check(C.wire==w and Y.wire()==w and C.model.structural()==M.structural(),"actual decoded selected row support/physical CP")
    V=materialize(M,D,1,L)
    # Use independently verified earlier complete anchor absolute
    # intervals, intersect their directed bounds (same actual source).
    n0=tuple(int(FractionValue(x)*(1<<bits))for x in R0["actual_raw"]);m0=tuple(int(x)for x in Z["anchor_raw_ticks"])
    check(all(FractionValue(v,1<<bits)==FractionValue(x)for v,x in zip(n0,R0["actual_raw"])),"actual native anchor fixed ticks")
    anchor=max(n0[0],m0[0]),min(n0[1],m0[1]);check(anchor[0]<=anchor[1],"actual same source anchor intervals overlap")
    def read(row):
        x=Path(row["path"]).read_bytes();check(len(x)==row["bytes"]and sha256(x).hexdigest()==row["sha256"],"actual immutable directed old target column");return x
    Q=PackedSource(read(J["columns"]["y"]),read(J["columns"]["inverse"]),N,bits,L,W,s,o,owner_certified=True)
    return M,Y,V,Q,c,P,B,anchor,I,R0

FractionQuarter=F(1,4)
FractionValue=F

def report(raw,anchor,body,base,bits,extra,finite=None):
    S=1<<bits;fee=8*(len(body)-len(base));lo=raw[0]-anchor[1];hi=raw[1]-anchor[0]
    if finite is not None:lo=max(lo,finite)
    check(lo<=hi,"actual complete decoded source point agrees with previous finite proof")
    return dict(absolute_raw_ticks=raw,raw_delta_ticks=(lo,hi),paid_delta_ticks=(lo-fee*S,hi-fee*S),cp_bytes=len(body),cp_sha256=sha256(body).hexdigest(),fee_bits=fee,scale_bits=bits,receipt=extra)

def main(seconds,cells,work,precision,limbs,bits,out):
    start=time.perf_counter();L=Limits(work,cells,seconds,limbs);W=Work(work,cells,seconds);A=Arithmetic(L,precision);T=None
    M,Y,V,Q,c,P,B,anchor,I,R0=bind_source(L,W,bits);base=M.wire();w=Y.wire()
    R=dict(scope="fixed already selected CP607 exact source point and deterministic endpoint; no new exposure or fitting or heldout",binding=B,anchor_raw_ticks=anchor,prior_finite_proof=dict(I),complete_route=False,interior=None,endpoint=None)
    def atomic(name,data):
        p=Path(name);q=Path(name+".tmp");q.write_bytes(data);q.replace(p)
    def checkpoint():
        R.update(limits=L.receipt(),extra_native_work=W.n,seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        atomic(out+".json",json.dumps(R,indent=2,default=str).encode())
    try:
        T=RS.Tape(M,L,c,P,Q,owner_certified=True,old_law_rebound=True)
        check(T.fields==R0["fields"]and len(T.ends)==R0["resets"]and len(T.ops)==R0["operations"],"actual complete same physical source chronology")
        R["complete_route"]=True;R["route"]=T.quote();R["route_seconds"]=time.perf_counter()-start
        # Endpoint first: a cheap exact control can already distinguish
        # the certified interior lower if the expensive replay refuses.
        try:
            raw,info=endpoint_score(T,V.model,Q,A,bits);R["endpoint"]=report(raw,anchor,V.wire,base,bits,info)
            atomic(out+".endpoint.private.bin",V.wire);checkpoint()
        except REFUSALS as err:R["endpoint_refusal"]=str(err);checkpoint()
        try:
            q=RS.score(T,Y,A,owner_certified=True);raw=absolute_ticks(q.segments,A,bits)
            R["interior"]=report(raw,anchor,w,base,bits,q.receipt,I["finite_raw_lower_ticks"]);checkpoint()
        except REFUSALS as err:R["interior_refusal"]=str(err)
        lower=I["finite_paid_lower_ticks"]if R["interior"]is None else R["interior"]["paid_delta_ticks"][0]
        R["beats_original"]=lower>0
        R["beats_selected_deterministic_endpoint"]=None if R["endpoint"]is None else lower>R["endpoint"]["paid_delta_ticks"][1]
    except REFUSALS as err:R["refusal"]=str(err)
    finally:
        if T is not None:T.close()
        checkpoint()
    return R

if __name__=="__main__":
    if len(sys.argv)!=8:raise SystemExit("seconds cells work precision limbs ticks_bits out")
    print(json.dumps(main(float(sys.argv[1]),*map(int,sys.argv[2:7]),sys.argv[7]),indent=2,default=str))

