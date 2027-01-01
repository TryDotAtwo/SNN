"""Root-only actual Phase326 full correlated stochastic support birth.

No raw source loader, no heldout, no old-model replay. Owner-bound y/inverse
columns and earlier selected LKS1 are the actual complete TRAIN chronology.
The generic probe uses all admitted physical op input-row absent outcomes.
Ranking is local robust derivative, not a global exclusion of other edits.
Rates: simplest interior ticket, all dyadic backtracking points through a
certified data-derived finite-step scale, when positive derivative exists.
One highest finite lower/physical-code interior point, plus the corresponding
deterministic endpoint control, get actual independently decoded circuit
scores. Optional source-unused downstream edit is a distinct coupled offer.
Numerical route/refusal and actual CP/ticks reported, no physical timing claim.
"""
import json,sys,time,resource
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from joint_latent_parse import Limits,Arithmetic,Refused
from predictive_state_operations import Work,ticks,Refused as WorkRefused
from sparse_relative_heads import PackedSource
from latent_stack_content import Model
from latent_key_partition import Packet
from latent_content_schedule import Trace
import latent_stack_effect_circuit as FX
from latent_rule_provenance import Arena
from lsp_row_exposure import expose
from lsp_support_birth import Direction,marks,finite_lower,direction_log_derivative,_rational
from lsp_support_materialize import materialize
from lsp_insertion_shadow import expose_shadow
from lsp_paired_birth import neutral_stage
from bayesian_marked_forest import guard

REFUSALS=(Refused,WorkRefused,MemoryError)

def check(x,why):
    if not x:raise ValueError(why)

def choose(offers,L):
    """Complete actual offer stream; max certified lower, then upper,
    canonical smallest physical selector/destination. Not a subset mask."""
    best=None;key=None;n=pos=possible=0
    for e,z,absent in offers:
        L.charge();n+=1;pos+=z[0]>0;possible+=z[1]>0
        k=(z[0],z[1],-e.op,-e.row,-e.q.terms[0][0])
        if key is None or k>key:key=k;best=(e,z)
    return best,dict(offers=n,positive_lower=pos,positive_upper=possible)

def edit_info(e):
    return dict(op=e.op,kind=e.kind,row=e.row,output=e.q.terms[0][0])

def fracstr(x):
    # Exact interval audit without exposing source symbols.
    q=F(x)
    try:return str(q)
    except ValueError:return hex(q.numerator)+"/"+hex(q.denominator)

def ratio_ticks(Z,R,A,bits):
    """Both whole complete source root sequences in actual same order."""
    L=A.L;l=h=0
    for (a,c),(b,d) in zip(Z,R,strict=True):
        check(c==d and min(a[0],b[0])>0,"actual same complete positive root extent")
        q=A.div(b,a);L.charge()
        l+=c*ticks(_rational(q[0],L),bits)[0]
        h+=c*ticks(_rational(q[1],L),bits)[1]
    return l,h

def absolute_ticks(R,A,bits):
    l=h=0;L=A.L
    for p,c in R:
        L.charge()
        l+=c*ticks(_rational(p[0],L),bits)[0];h+=c*ticks(_rational(p[1],L),bits)[1]
    return l,h

def down_dyadic(x,L):
    """Largest reciprocal power of two <= actual positive x<=1/2."""
    check(0<x<=F(1,2),"actual positive finite scale")
    j=max(1,x.denominator.bit_length()-x.numerator.bit_length())
    L.charge()
    if L.bits is not None and j+2>L.bits:raise Refused("dyadic rate limb cap")
    q=F(1,1<<j)
    if q>x:q/=2
    elif 2*q<=x:q*=2
    guard(L,q);return q

def scale(X,A):
    """Guaranteed local scale. For each root r(e)>=1+e*d-e²*c
    with d=S_lo/Z_hi - T_hi/Z_lo, c>=U/Z (or (n-1)*s_lo).
    log(1+x)>=x-x² for x>=-1/2. Then for e<=1/(2K),
    sum ln ratios >= e*D-e²*C. D>0 gives explicit positive step.
    The finite positive proof, actual CP and exact point remain
    authoritative; this is not a whole-rate optimization theorem.
    """
    L=A.L;D=C=K=F(0)
    for r in X.roots:
        if not r.n:continue
        s=_rational(A.div(r.S,r.Z)[0],L)
        t=_rational(A.div(r.T,r.Z)[1],L)
        c=(r.n-1)*s if r.U is None else _rational(A.div(r.U,r.Z)[1],L)
        d=s-t;k=abs(d)+c
        D+=r.count*d;C+=r.count*(c+k*k);K=max(K,k)
        guard(L,D,C,K);L.charge()
    if D<=0:return None
    if not C or not K:raise ArithmeticError("positive finite derivative has positive curvature cap")
    return down_dyadic(min(F(1,2),1/(2*K),D/(2*C)),L)

def rates(X,A):
    """No arbitrary grid width: shortest interior ticket first,
    then dyadic backtrack to explicit positive scale if it exists.
    If derivative is not positive, offer simplest finite stochastic
    point (local derivative cannot exclude it)."""
    stop=scale(X,A);e=F(1,2)
    while True:
        A.L.charge();yield e
        if stop is None or e<=stop:return
        e/=2

def bound_offer(T,M,D,A,bits,original,cache,R,anchor_expected):
    """Retain best complete finite proof before any optional point pass."""
    L=A.L
    try:X=marks(T,M,D,A,mixed=True,cache=cache)
    except REFUSALS as err:
        R["optional_mixed_mark_refusal"]=str(err);X=marks(T,M,D,A,mixed=False,cache=cache)
    Z=tuple((r.Z,r.count)for r in X.roots)
    check(sum(c for p,c in Z)==sum(T.roots.values()),"complete actual reset-factor marks")
    d=direction_log_derivative(X,A);R["derivative_ln"]=[fracstr(x)for x in d]
    R["anchor_raw_ticks"]=absolute_ticks(Z,A,bits)
    if anchor_expected is not None:
        u,v=map(F,anchor_expected);q,r=(F(t,1<<bits)for t in R["anchor_raw_ticks"])
        check(q<=v and u<=r,"actual prior accepted native directed raw score parity")
        R["native_anchor_interval_overlap"]=True
    R["marks_receipt"]=X.receipt
    R["segments"]=sum(c for p,c in Z);R["max_structural_uses"]=max(r.n for r in X.roots)
    H=Arena(L);best=None;S=1<<bits;points=0;reason=None
    try:
        # Retain actual complete root mark/result records; limb/AS
        # separately capped by owner. Only one best CP held.
        H.add(12*len(X.roots)+3*len(Z))
        try:
            for e in rates(X,A):
                B=finite_lower(X,e,A,bits);Y=materialize(M,D,e,L)
                H.add(len(Y.wire))
                record=(B["raw_lower_ticks"]-8*S*(len(Y.wire)-len(original)),e,B,Y)
                points+=1
                if best is None or (record[0],-len(Y.wire),-e.denominator,e)>(best[0],-len(best[3].wire),-best[1].denominator,best[1]):
                    if best is not None:H.drop(len(best[3].wire))
                    best=record
                else:H.drop(len(Y.wire))
        except REFUSALS as err:reason=str(err)
        if best is None:raise Refused(reason or "no complete finite-rate proof")
        paid,e,B,Y=best
        R["rate_menu"]=dict(points=points,complete=reason is None,refusal=reason,scope="finite lower offer only; not all-rate likelihood exclusion")
        R["interior"]=dict(rate=fracstr(e),cp_bytes=len(Y.wire),cp_sha256=sha256(Y.wire).hexdigest(),fee_bits=8*(len(Y.wire)-len(original)),finite_raw_lower_ticks=B["raw_lower_ticks"],finite_paid_lower_ticks=paid,point=None)
        return X,Z,Y
    finally:H.close()

def exact_point(T,M,Y,Z,A,bits,original):
    """Actual complete decoded bank, same full correlated source graph.
    Not evaluating the abstract mark/envelope instead of the decoded CP."""
    R=FX.stream(T,Y.model,A)
    check(R.source_token==T.source_token,"actual same source contraction")
    raw=ratio_ticks(Z,R.segments,A,bits);fee=8*(len(Y.wire)-len(original));S=1<<bits
    return dict(raw_delta_ticks=raw,paid_delta_ticks=(raw[0]-S*fee,raw[1]-S*fee),absolute_raw_ticks=absolute_ticks(R.segments,A,bits),receipt=R.receipt)

def run_offer(T,M,D,A,bits,original,cache,R,emit,label,anchor_expected):
    # The finite lower itself certifies a real portable CP; an optional
    # exact decoded point refusal is explicit and retains the proof.
    X,Z,Y=bound_offer(T,M,D,A,bits,original,cache,R,anchor_expected)
    H=Arena(A.L)
    try:
        H.add(12*len(X.roots)+3*len(Z)+len(Y.wire))
        emit(label+".interior",Y.wire,R)
        try:
            R["interior"]["point"]=exact_point(T,M,Y,Z,A,bits,original)
            P=R["interior"]["point"];v,w=P["raw_delta_ticks"];v=max(v,R["interior"]["finite_raw_lower_ticks"])
            check(v<=w,"directed finite certificate overlaps decoded exact point")
            P["raw_delta_ticks"]=(v,w);P["paid_delta_ticks"]=(v-(1<<bits)*R["interior"]["fee_bits"],w-(1<<bits)*R["interior"]["fee_bits"])
        except REFUSALS as e:R["interior"]["refusal"]=str(e)
        emit(label+".interior",Y.wire,R)
        # A deterministic endpoint is its own actual physical
        # comparator, no extrapolation from finite stochastic lower.
        try:
            V=materialize(M,D,F(1),A.L);H.add(len(V.wire))
            try:
                R["endpoint"]=dict(cp_bytes=len(V.wire),cp_sha256=sha256(V.wire).hexdigest(),fee_bits=8*(len(V.wire)-len(original)),point=exact_point(T,M,V,Z,A,bits,original))
                emit(label+".endpoint",V.wire,R)
            finally:H.drop(len(V.wire))
        except REFUSALS as e:R["endpoint_refusal"]=str(e)
        return R
    finally:H.close()

def probe(T,M,A,bits,emit,*,paired=True,owner_certified=False,anchor_expected=None):
    check(owner_certified is True and type(paired)is bool and type(bits)is int and bits>0,"actual complete owner-bound full source probe")
    T.check(M);L=A.L;original=M.wire();R=dict(scope="whole actual TRAIN tied absent-outcome local proposal; no all-rate, all-map or all-history exclusion",trace=T.quote(),scale_bits=bits,original_bytes=len(original),original_sha256=sha256(original).hexdigest(),complete_exposure=False)
    C=E=J=None
    try:
        # Current deterministic anchor admits exact functional weighted
        # rows: a one-support prior + every conditional op deterministic
        # + positive diagonal observed head => each circuit effect row
        # has exactly one nonzero endpoint. No full Cartesian cache
        # forecast. For arbitrary stochastic anchors retain the general
        # conservative dense offer or exact last-use fallback.
        q=R["trace"];L.charge(q["nodes"]);functional=len(M.prior.terms)==1 and all(o.default is None or (len(o.default.terms)==1 and all(len(r.terms)==1 for j,r in o.rows))for o in M.ops)
        cached=sum(4*n.shape[0]for n in T.nodes)if functional else q["dense"]
        R["cache_offer"]=dict(functional=bool(functional),matrix_cells_upper=cached,scope="retained matrix cells only; reverse/scratch/limbs/AS separate")
        attempted=False
        if cached+5*q["nodes"]<=L.cells-L.live:
            attempted=True
            try:C=FX.Cache(T,M,A)
            except REFUSALS as err:R["optional_cache_refusal"]=str(err)
        E=expose(T,M,A,scope="input",cache=C,route="recompute"if attempted and C is None else"auto",owner_certified=True)
        R["exposure"]=E.geometry();q,g=choose(E.offers(M,absent_only=True),L);R["offer_geometry"]=g;R["complete_exposure"]=True
        if q is None:R["reason"]="no actual absent-output local proposal";return R
        e,d=q;R["selected"]=dict(edit=edit_info(e),derivative_ln=[fracstr(x)for x in d]);D=Direction(M,(e,),owner_certified=True)
        R["single"]={}
        try:run_offer(T,M,D,A,bits,original,C,R["single"],emit,"single",anchor_expected)
        except REFUSALS as err:R["single"]["refusal"]=str(err)
        # Only skip joint proposal if the single interior has a verified
        # paid improvement beating its independently scored endpoint.
        # Unknown endpoint is not considered beaten.
        I=R["single"].get("interior",{});P=I.get("point");Q=R["single"].get("endpoint",{}).get("point")
        if paired and not(P and Q and P["paid_delta_ticks"][0]>max(0,Q["paid_delta_ticks"][1])):
            try:
                J=expose_shadow(T,M,D,A,scope="input",cache=C,owner_certified=True)
                R["shadow_geometry"]=J.geometry()
                z,g=choose(J.newly_reached(E,absent_only=True),L);R["shadow_geometry"]["eligible"]=g
                if z is not None:
                    b,d=z;R["downstream"]=dict(edit=edit_info(b),derivative_ln=[fracstr(x)for x in d])
                    B=Direction(M,(b,),owner_certified=True)
                    V=neutral_stage(T,M,D,B,E,F(1),L,owner_certified=True)
                    # The b-only edit is exactly source-neutral (not
                    # all histories); all final code charged vs original.
                    R["paired"]=dict(neutral_downstream_bytes=len(V.downstream.wire),neutral_source_only=True)
                    J.close();J=None;E.close();E=None
                    if C is not None:C.close();C=None
                    run_offer(T,V.model,V.activation,A,bits,original,None,R["paired"],emit,"paired",anchor_expected)
            except REFUSALS as err:R["paired_refusal"]=str(err)
        return R
    except REFUSALS as err:R["refusal"]=str(err);return R
    finally:
        for x in (J,E,C):
            if x is not None:x.close()
        R["named"]=L.receipt()

def main(seconds,cells,work,precision,limbs,bits,out,paired=True):
    """Root only, Phase326 actual accepted CP596 and complete original
    TRAIN ledger. Limits explicit owner offers, no additional data."""
    start=time.perf_counter();L=Limits(work,cells,seconds,limbs);W=Work(work,cells,seconds);A=Arithmetic(L,precision)
    Jp=Path("phase314_global_target_ledger.private.json");Jb=Jp.read_bytes();J=json.loads(Jb);K=json.loads(Path("phase306_natural_key_geometry.json").read_text());R0=json.loads(Path("phase326_affine_runtime.json").read_text())
    N=J["events"];s=bytes.fromhex(J["binding"]["source_jsonl_sha256"]);o=bytes.fromhex(J["binding"]["old_sha256"])
    check(R0["complete"] and R0["actual_term_color_parity"] and R0["events"]==N and R0["fields"]==J["binding"]["fields"],"actual accepted independently verified source reference")
    check(all(J["binding"][k]==K["binding"][k]for k in ("source_jsonl_sha256","raw_sha256","events")),"actual same complete source schedule/target ledger")
    a=next(q for q in K["offers"]if q["id"]==0)
    c=Path("phase306_natural_key_geometry.0.cp.private.bin").read_bytes();p=Path("phase306_natural_key_geometry.0.schedule.private.bin").read_bytes()
    check(sha256(c).hexdigest()==a["cp_sha256"] and sha256(p).hexdigest()==a["packet_sha256"],"actual selected structural receipt");P=Packet.read(p,s,c,expected_events=N)
    z=Path("phase325_affine_joint_fit.proposal.private.bin").read_bytes();check(sha256(z).hexdigest()==R0["cp_sha256"] and len(z)==R0["cp_bytes"],"actual accepted Phase326 CP")
    M=Model.read(z);check(M.wire()==z and sha256(M.old).digest()==o,"actual canonical strongest old law")
    def read(row):
        x=Path(row["path"]).read_bytes()
        check(len(x)==row["bytes"] and sha256(x).hexdigest()==row["sha256"],"actual immutable directed target column")
        return x
    Y=read(J["columns"]["y"]);I=read(J["columns"]["inverse"])
    Q=PackedSource(Y,I,N,bits,L,W,s,o,owner_certified=True)
    receipt=dict(source_token=s.hex(),old_token=o.hex(),schedule_token=sha256(p).hexdigest(),target_token=sha256(Jb).hexdigest(),events=N,fields=R0["fields"],reference=R0["cp_sha256"])
    result=dict(binding=receipt,scope="root-only complete original TRAIN source; no new raw observer, frozen/heldout excluded",complete_trace=False)
    T=None;written={}
    def atomic(path,w):
        p=Path(path);q=Path(path+".tmp");q.write_bytes(w);q.replace(p)
    def emit(label,w,R):
        # Survive optional later point refusal/watchdog: verified
        # finite lower and exact CP receipt independently staged.
        h=sha256(w).hexdigest()
        if label in written:check(written[label]==h,"immutable actual candidate label")
        else:
            atomic(out+"."+label+".private.bin",w);written[label]=h
        atomic(out+"."+label+".json",json.dumps(dict(binding=receipt,source_complete=True,candidate_sha256=h,report=R),indent=2,default=str).encode())
    try:
        T=Trace(M,L,c,P,s,owner_certified=True,old_law_rebound=True,old_token=o)
        for i in range(N):
            L.charge();y,b=Q.row(i);T.add(y,b)
        check(T.segment_events==0 and T.proxy.fields==R0["fields"] and sum(T.roots.values())==R0["resets"],"actual complete true reset boundaries, no synthetic suffix reset")
        T.seal(N);result["complete_trace"]=True;result["trace_build_seconds"]=time.perf_counter()-start
        result["probe"]=probe(T,M,A,bits,emit,paired=paired,owner_certified=True,anchor_expected=R0["actual_raw"])
        # Anchor parity independently accepted native interval moments.
        # Its exact fixed tick denominators are 2^24; compare rationally.
        anchor=result["probe"].get("single",{}).get("anchor_raw_ticks")
        if anchor is not None:
            u,v=map(F,R0["actual_raw"]);q,r=(F(t,1<<bits)for t in anchor)
            check(q<=v and u<=r,"actual prior accepted native directed raw score parity")
            result["native_anchor_interval_overlap"]=True
    except REFUSALS as err:result["refusal"]=str(err)
    finally:
        if T is not None:T.close()
        result["limits"]=L.receipt();result["seconds"]=time.perf_counter()-start;result["peak_RSS_KiB"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    Path(out+".json").write_text(json.dumps(result,indent=2,default=str));return result

if __name__=="__main__":
    # seconds, named cells, work, Decimal precision, rational limb cap,
    # directed log tick bits, output prefix; optional single-only flag
    if len(sys.argv)not in(8,9):raise SystemExit("seconds cells work precision limbs ticks_bits out [single]")
    print(json.dumps(main(float(sys.argv[1]),*map(int,sys.argv[2:7]),sys.argv[7],len(sys.argv)==8),indent=2,default=str))

