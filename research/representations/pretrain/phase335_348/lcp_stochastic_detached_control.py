"""Root-only same-parameter detached posterior control for accepted CP607.

Only the decoded LSP full/neutral observer mode byte changes. Same exact
strong old RSG law, public typed routes, prior, heads, conditional operation
tickets, source extent and costs. No refit, new support, heldout, or exposure.
Same true reset factors, proper neutral-dynamics marginal; observed likelihood
does not update latent state. Exact directed control vs actual full CP607.
"""
import json,sys,time,resource
from hashlib import sha256
from pathlib import Path
from joint_latent_parse import Limits,Arithmetic,Refused
from predictive_state_operations import Work,Refused as WorkRefused
from latent_rule_provenance import Arena
import latent_stack_language as LSP
from latent_stack_keyed import Model as Keyed
from latent_stack_content import Model as Content
from lcp_stochastic_source_driver import check,absolute_ticks
from lcp_stochastic_selected_replay import bind_source
from shared_template_span_reader import Model as STM
import lcp_reset_trace as RS

REFUSALS=(Refused,WorkRefused,MemoryError)

def with_mode(M,mode):
    """Actual physical proper LCP mode, no parameter or public route change."""
    if type(mode)is not int or mode not in(0,1):raise ValueError("actual full/detached control mode")
    B=M.base.base;X=LSP.Model(B.old,B.bank,B.features,B.reset,B.segment_limit,B.types,B.initial,B.prior,B.heads,B.ops,B.programs,B.rules,mode)
    Y=Content(Keyed(X,M.base.policy),M.code,M.inherit,M.routers);w=Y.wire();Z=Content.read(w)
    check(Z.wire()==w and Z.mode==mode,"actual independently decoded portable observer mode")
    return Z

def detached(T,M,F,A,*,owner_certified=False):
    """Same exact LSP.Engine mode1 recurrence on already verified
    public physical schedule. Neutral state receives no likelihood
    update; per-event target ratios multiply within true resets.
    No latent independence or mean-of-ratios approximation.
    """
    if owner_certified is not True or M.mode!=1 or F.mode!=0 or with_mode(M,0).wire()!=F.wire()or A.L is not T.L:raise ValueError("actual matched same-CP detached observer")
    T.check(F);L=A.L;H=Arena(L);S=LSP.State(M,A);z=A.one;Q=[];calls=0;peak=0;depth=0;n=0
    try:
        ends=iter(T.ends);end=next(ends)
        for i in range(T.events):
            L.charge();y,b=T.Q.row(i);a,d=T.offsets[i:i+2];P=tuple(T.ops[a:d]);calls+=len(P)
            z=A.mul(z,S.ratio(y,b,mode=1));S.advance(y,b,P,neutral=True)
            peak=max(peak,S.stats["peak_state_cells"]);depth=max(depth,len(S.frames));n+=1
            if i+1==end:
                H.add(3);Q.append((z,1));S.close();S=LSP.State(M,A);z=A.one;end=next(ends,None)
        if n!=T.events or end is not None or calls!=len(T.ops)or len(Q)!=len(T.ends)or S.types!=(M.initial,)or z!=A.one:raise ValueError("actual complete true reset detached source extent")
        return tuple(Q),dict(events=n,segments=len(Q),physical_calls=calls,peak_neutral_state_cells=peak,peak_post_event_depth=depth,named=L.receipt())
    finally:S.close();H.close()

def main(seconds,cells,work,precision,limbs,bits,out):
    start=time.perf_counter();L=Limits(work,cells,seconds,limbs);W=Work(work,cells,seconds);A=Arithmetic(L,precision);T=None
    B,F,V,Q,c,P,s,anchor,I,R0=bind_source(L,W,bits);z=F.wire();D=with_mode(F,1);w=D.wire();check(len(z)==len(w)==607 and with_mode(D,0).wire()==z,"actual same physical CP tariff and only mode changes")
    R340=json.loads(Path("phase340_stochastic_selected_replay.json").read_text());full=R340["interior"]
    check(R340["complete_route"]and R340["binding"]==s and full is not None and full["cp_sha256"]==sha256(z).hexdigest()and full["scale_bits"]==bits and R340["anchor_raw_ticks"]==list(anchor),"actual already verified matched full CP607 source point")
    oldfee=8*(len(z)-len(F.old));relfee=8*(len(z)-len(B.wire()));K=1<<bits;p=tuple(full["absolute_raw_ticks"])
    # Existing distinct stronger direct STM source law, NOT a
    # combined model or matched-detachment control. Same exact RSG.
    S0=json.loads(Path("phase338_shared_template_portable.json").read_text());sc=Path("phase338_shared_template_portable.initial.private.bin").read_bytes();SM=STM.read(sc)
    check(SM.old==F.old and len(sc)==269==S0["initial_bytes"] and S0["old_initial_bytes"]==len(F.old) and S0["complete_prefix_stop_parity"],"actual verified separate same-RSG direct STM reference")
    R=dict(scope="actual matched CP607 mode1 detached neutral vs mode0 correlated; same kernels/heads/prior/old/public route, no refit",binding=s,complete=False,full_cp_sha256=sha256(z).hexdigest(),detached_cp_sha256=sha256(w).hexdigest(),initial_bytes=len(w),old_initial_bytes=len(F.old),incremental_old_fee_bits=oldfee,incremental_CP596_fee_bits=relfee,scale_bits=bits,anchor_raw_ticks=anchor,full_absolute_raw_ticks=p,full_paid_vs_RSG_ticks=(p[0]-K*oldfee,p[1]-K*oldfee),reference_STM=dict(scope="owner complete same-RSG separate direct law, not matched latent control",cp_bytes=len(sc),cp_sha256=sha256(sc).hexdigest(),raw_bits=S0["raw_bits"],paid_initial_bits=S0["paid_initial"],paid_trained_bits=S0["paid_trained"],trained_extra_bytes=S0["trained_bytes"]-S0["old_trained_bytes"]))
    try:
        T=RS.Tape(B,L,c,P,Q,owner_certified=True,old_law_rebound=True)
        check(T.fields==R0["fields"]and len(T.ends)==R0["resets"]and len(T.ops)==R0["operations"]and T.receipt["route_sha256"]==R340["route"]["route_sha256"],"actual same previous complete routed physical invocation tape")
        # Tape original B and full F differ only numeric ops; use its
        # structural certificate and verify F->mode1->mode0 exactly.
        T.check(F);R["route"]=T.quote();R["route_seconds"]=time.perf_counter()-start
        q,info=detached(T,D,F,A,owner_certified=True);raw=absolute_ticks(q,A,bits)
        R.update(complete=True,detached_absolute_raw_ticks=raw,detached_paid_vs_RSG_ticks=(raw[0]-K*oldfee,raw[1]-K*oldfee),detached_paid_delta_vs_CP596_ticks=(raw[0]-anchor[1]-K*relfee,raw[1]-anchor[0]-K*relfee),full_minus_detached_ticks=(p[0]-raw[1],p[1]-raw[0]),detached_receipt=info)
        q0=Path(out+".detached.private.bin");q1=Path(str(q0)+".tmp");q1.write_bytes(w);q1.replace(q0)
    except REFUSALS as err:R["refusal"]=str(err)
    finally:
        if T is not None:T.close()
        R.update(limits=L.receipt(),seconds=time.perf_counter()-start,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    q0=Path(out+".json");q1=Path(str(q0)+".tmp");q1.write_text(json.dumps(R,indent=2,default=str));q1.replace(q0);return R

if __name__=="__main__":
    if len(sys.argv)!=8:raise SystemExit("seconds cells work precision limbs ticks_bits out")
    print(json.dumps(main(float(sys.argv[1]),*map(int,sys.argv[2:7]),sys.argv[7]),indent=2,default=str))

