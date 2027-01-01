"""Root-only actual full stochastic CP607 portable reset snapshot.

Use the already verified SAME complete RGT0 old state and actual complete
Phase340 source point. At true reset the latent posterior and public key
and content metadata are initial, even after stochastic operation histories.
No raw replay/no refit/no heldout. Exact public full-reader restore and the
same minimal model-selected byte+two STOP continuation as Phase327.
Actual initial/full trained tariffs vs RSG1/RGT0; STM separate same-old law.
"""
import json,time,sys,resource
from pathlib import Path
from hashlib import sha256
from latent_stack_checkpoint import Checkpoint,restore,snapshot
from global_ppm_suffix import Reader as GlobalReader
from latent_stack_content import Model
from shared_template_span_reader import Model as STM
from jmr_online import Limits as OldLimits
from joint_latent_parse import Limits,Refused
from lcp_stochastic_source_driver import check

def main(seconds,old_cap,limbs,work,latent_cells,out):
    t=time.perf_counter();A=json.loads(Path("phase340_stochastic_selected_replay.json").read_text());S=A["interior"];R0=json.loads(Path("phase326_affine_runtime.json").read_text());check(A["complete_route"] and S is not None and S["scale_bits"]==24,"actual complete selected stochastic source score")
    z=Path("phase335_stochastic_support.single.interior.private.bin").read_bytes();M=Model.read(z)
    check(M.wire()==z and M.mode==0 and len(z)==607 and sha256(z).hexdigest()=="05dcec82a9c323f7faeb67f250e1663bfbea3b222ac05c10cab4fc4881c6e080"==S["cp_sha256"],"actual frozen selected full CP607")
    b=Path("phase312_global_suffix.trained.private.bin").read_bytes();J=json.loads(Path("phase312_global_suffix.json").read_text());check(sha256(b).hexdigest()==J["trained_sha256"] and sha256(M.old).hexdigest()==A["binding"]["old_token"],"actual same complete old TRAIN checkpoint")
    O=lambda:OldLimits(old_cap,limbs,work,seconds);L=lambda:Limits(work,latent_cells,seconds,limbs)
    X=Checkpoint.from_old(z,b,owner_certified=True,L=O());w=X.wire()
    check(X.size==len(w) and X.old_size()==len(b) and X.fields==R0["fields"]==A["binding"]["fields"] and X.fields%M.reset==0,"actual complete reset-only portable stochastic state")
    R=G=None;n=0;new_state_seen=False
    try:
        R=restore(w,O(),L());G=GlobalReader.restore(b,O())
        check(snapshot(R).wire()==w and R.old.law()==G.law(),"actual reset snapshot/old reader exact law parity")
        Q=R.law();check(min(Q)>0 and sum(Q)==1,"actual proper full stochastic initial law")
        for mode in ("model_byte","stop","stop"):
            Q=R.law();check(min(Q)>0 and sum(Q)==1 and R.old.law()==G.law(),"actual proper full current row and unchanged old")
            y=max(range(256),key=lambda i:(Q[i],-i))if mode=="model_byte"else 256
            p=R.probability(y);q=G.probability(y)
            check(p==Q[y] and R.old.probability(y)==q and R.observe(y)==p and G.observe(y)==q,"actual exact full causal model observation and old parity");n+=1
            new_state_seen|=any(len(f.marginal)>1 for f in R.E.state.frames)
        Z=snapshot(R);g=G.snapshot();check(Z.wire()==Checkpoint.from_old(z,g,owner_certified=True,L=O()).wire(),"actual reset portable stochastic state after continuation")
        Q=R.law();B=G.law();R.close();R=None;R=restore(Z.wire(),O(),L())
        check(snapshot(R).wire()==Z.wire() and R.law()==Q and R.old.law()==B,"actual exact restored continuation law")
        p=Path(out+".trained.private.bin");q=p.with_suffix(p.suffix+".tmp");q.write_bytes(w);q.replace(p)
        # Price actual complete outer LCT0/RGT0 bytes, not merely
        # initial kernel payload. Same-RSG STM source law separate.
        K=1<<S["scale_bits"];raw=tuple(S["absolute_raw_ticks"]);di=len(z)-len(M.old);dt=X.incremental_bytes()
        P338=json.loads(Path("phase338_shared_template_portable.json").read_text());sc=Path("phase338_shared_template_portable.initial.private.bin").read_bytes();SM=STM.read(sc)
        check(SM.old==M.old and P338["initial_bytes"]==len(sc)==269 and P338["old_trained_bytes"]==len(b) and P338["complete_prefix_stop_parity"],"actual same-RSG separate stronger direct STM reference")
        A0=dict(scope="actual full stochastic CP607 LCT0 at true complete TRAIN reset; exact restore/continuation, no heldout; STM separate same-RSG direct law",complete=True,cp_sha256=sha256(z).hexdigest(),initial_bytes=len(z),old_initial_bytes=len(M.old),trained_bytes=len(w),old_trained_bytes=len(b),initial_extra_bytes=di,trained_extra_bytes=dt,absolute_raw_ticks=raw,paid_initial_ticks=(raw[0]-8*di*K,raw[1]-8*di*K),paid_trained_ticks=(raw[0]-8*dt*K,raw[1]-8*dt*K),scale_bits=S["scale_bits"],old_state_parity=True,full_restored_row_parity=True,extra_mutable_latent_state_at_reset=0,continuation_events=n,continuation_multi_support_seen=bool(new_state_seen),trained_sha256=sha256(w).hexdigest(),reference_STM=dict(cp_bytes=len(sc),initial_extra_bytes=P338["initial_bytes"]-P338["old_initial_bytes"],trained_extra_bytes=P338["trained_bytes"]-P338["old_trained_bytes"],raw_bits=P338["raw_bits"],paid_initial_bits=P338["paid_initial"],paid_trained_bits=P338["paid_trained"]),seconds=time.perf_counter()-t,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        p=Path(out+".json");q=p.with_suffix(p.suffix+".tmp");q.write_text(json.dumps(A0,indent=2));q.replace(p);return A0
    finally:
        if R is not None:R.close()
        if G is not None:G.close()

if __name__=="__main__":
    if len(sys.argv)!=7:raise SystemExit("seconds old_bytes_cap rational_limbs work latent_cells out")
    print(json.dumps(main(float(sys.argv[1]),*map(int,sys.argv[2:6]),sys.argv[6]),indent=2))

