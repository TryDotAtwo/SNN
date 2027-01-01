"""Root-only SQA1 source acquisition on an already frozen static ICP1.

Inputs are private same-FIT witness/relative moment receipts. No gold,
test loader, or per-byte Python old observer. Count/grid proposals are
finite declared arithmetic offers, not identified population operators.
A complete native ratio-profile pass shares ONE old selected observer;
one final canonical decoded native replay is mandatory. OFF (old CP)
survives every refusal. All unvisited structure/head offers unresolved.
"""
from time import perf_counter
START=perf_counter()
import argparse,json,math,sys,resource
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt
from predictive_state_operations_cli import load_source,atomic_json,atomic,nowusage,limit_as

def digest(x):return sha256(x).hexdigest()
def actual_int(x,minimum=0):
    if type(x)is not int or x<minimum:raise ValueError("actual integer receipt")
    return x
def rational(x):
    if not isinstance(x,(tuple,list))or len(x)!=2:raise ValueError("actual rational pair")
    a,b=x
    if type(a)is not int or type(b)is not int or b<=0:raise ValueError("actual rational numerator/denominator")
    return F(a,b)
def same_source(x,source,oldsha,base_sha):
    return (x.get("corrected_cp_sha256")==oldsha and x.get("old_cp_sha256")==base_sha
        and all((x.get("source")or{}).get(k)==source[k]for k in ("sha256","bytes","docs","offsets_sha256")))

def bind_plan(P,relative,old,source,exposure,planhash):
    """Consume existing private exact receipt only. Do not reconstruct
    observations or prior latent states, or infer a population model."""
    from signed_sequence_model import base_control
    # Exact private receipt schema, not import/rebuild of raw trie.
    from types import SimpleNamespace
    def boolprod(m,n):return sum(1<<(2*i+j)for i in range(2)for j in range(2)if any(m&(1<<(2*i+k))and n&(1<<(2*k+j))for k in range(2)))
    base,w=base_control(old);a,b=digest(old),digest(base)
    if not same_source(P,source,a,b):raise ValueError("actual raw witness/CP/framing identity")
    if P.get("plan")is None:return None,None,None
    V=P["witness"];rows=tuple(V["rows"]);tests=tuple(V["tests"]);A=tuple(V["actions"])
    path=tuple(V["path"]);masks=tuple(V["action_support_masks"]);d=tuple(V["core_counts"])
    Z=tuple(tuple(tuple(row)for row in H)for H in V["action_counts"])
    k=actual_int(V["min_actual_witness_path_count"],1)
    if any(len(x)!=2 for x in (rows,tests,A,masks,d,Z))or len(path)!=3 or any(type(x)is not int for x in rows+tests+A+path+masks+d):raise ValueError("actual witness extent")
    if rows[0]==rows[1]or tests[0]==tests[1]or A[0]==A[1]or min(rows)<0 or min(tests)<=0 or min(A)<0 or max(A)>255 or min(d)<=0 or any(x not in(0,1)for x in path):raise ValueError("actual witness shape")
    if any(len(H)!=2 or any(len(row)!=2 or any(type(v)is not int or v<0 for v in row)for row in H)for H in Z):raise ValueError("actual moment support")
    if masks!=tuple(sum(1<<(2*i+j)for i in range(2)for j in range(2)if H[i][j]>0)for H in Z):raise ValueError("actual support masks")
    i,j,l=path
    if not boolprod(masks[0],masks[1])&(1<<(2*i+l))or boolprod(masks[1],masks[0])&(1<<(2*i+l))or min(*d,Z[0][i][j],Z[1][j][l])!=k:raise ValueError("actual noncommuting support witness")
    E=P["positive_count_offer"]
    if tuple(E["actions"])!=A or tuple(E["actual_action_counts"])!=tuple(exposure[c]for c in A):raise ValueError("actual action exposure binding")
    X=SimpleNamespace(rows=rows,tests=tests,actions=A,path=path,support=masks,core_counts=d,action_counts=Z,bottleneck=k);R=RC=None
    if relative is not None:
        if not same_source(relative,source,a,b)or relative.get("plan_sha256")!=planhash:raise ValueError("actual relative moment/plan identity")
        if relative.get("complete") is True:
            if tuple(relative["actions"])!=A:raise ValueError("actual relative action ordering")
            R=tuple(tuple(tuple(tuple(rational(v)for v in z)for z in row)for row in M)for M in relative["relative_matrices"])
            if len(R)!=2 or any(len(M)!=2 or any(len(row)!=2 or any(len(z)!=2 or not 0<=z[0]<=z[1] for z in row)for row in M)for M in R):raise ValueError("actual directed relative moments")
            for M,S in zip(R,Z):
                if any((M[i][j][0]>0)!=(S[i][j]>0)or not S[i][j] and M[i][j][1]!=0 for i in range(2)for j in range(2)):raise ValueError("actual raw/relative support identity")
            if "candidate_matrices" in relative:
                RC=tuple(tuple(tuple(rational(z)for z in row)for row in M)for M in relative["candidate_matrices"])
                if len(RC)!=2 or any(len(M)!=2 or any(len(row)!=2 for row in M)for M in RC)or any(not R[k][i][j][0]<=RC[k][i][j]<=R[k][i][j][1]for k in range(2)for i in range(2)for j in range(2)):raise ValueError("actual relative rational candidate outside directed box")
    return X,R,RC

@dataclass(frozen=True)
class Offer:
    structure:object
    origin:str
    physical:int
    work:int

def state_cardinality(B,n):
    # All nonzero states have maxabs B + first-nonzero positive.
    return 1+((2*B+1)**n-(2*B-1)**n)//2

def structural_offers(X,R,RC,exposure,W,cp_room):
    """Initial evidence/encoding-derived finite offers. Exact primitive
    ops + coefficient ULEB tiers within native int64 dot regime.
    Grid 1, actual primitive initializer magnitude, and state-code
    boundary tiers up to actual operator magnitude. Narrow dot
    certificate, not a fixed arithmetic assumption; exact wide
    primitive offer retained if physically payable, larger grid and
    other operation/precision choices explicitly unresolved."""
    from signed_sequence_fit import eye,contrast,inv,matmul,quant_matrix
    from signed_quadratic_observer import rational_vector
    from signed_sequence_model import Structure,identity,grid,matrix_wire,zz
    from causal_native_package import u
    I=eye(2);H=tuple(tuple(F(X.core_counts[i] if i==j else 0)for j in range(2))for i in range(2))
    A0=tuple(matmul(inv(H),tuple(tuple(map(F,row))for row in M))for M in X.action_counts)
    inputs=[("raw-count",A0)] if RC is None else [("corrected-rational",RC),("raw-count",A0)]
    if R is not None:
        for t,name in ((0,"corrected-lower"),(1,"corrected-upper")):
            inputs.append((name,tuple(tuple(tuple(z[t]for z in row)for row in M)for M in R)))
    initials=(tuple(map(F,X.core_counts)),)+I
    out={}
    fast=(1<<63)-1 # actual native ORow.dot64 signed bound
    for tag,M in inputs:
        for C in (I,contrast(2)):
            D=inv(C);A=[]
            for c,T in zip(X.actions,M):
                T=tuple(tuple(T[j][i]+I[i][j]for j in range(2))for i in range(2))
                A.append((c,matmul(matmul(C,T),D)))
            P=tuple((c,quant_matrix(T,None,W))for c,T in A)
            coeff=max(1,*(abs(v)for _,T in P for row in T.rows for _,v in row))
            kmax=min(len(zz(coeff)),len(zz(fast)),max(0,cp_room))
            # Distinct actual coefficient-code fields; not every possible
            # magnitude in these tiers. Exact primitive always offered.
            Q=list(dict.fromkeys(min(fast,(1<<(7*k-1))-1) for k in range(1,kmax+1)))
            banks=[P]+[tuple((c,quant_matrix(T,q,W))for c,T in A)for q in Q]
            for bank in dict.fromkeys(banks):
                n=2;L=max(1,*(sum(abs(v)for _,v in row)for _,T in bank for row in T.rows));m=max(1,*(abs(v)for _,T in bank for row in T.rows for _,v in row))
                if sum(len(matrix_wire(T))for T in dict.fromkeys(T for _,T in bank))>cp_room:continue
                for z in initials:
                    W.charge(1,kind="actual evidence grid offer")
                    y=rational_vector(tuple(sum((a*b for a,b in zip(row,z)),F(0))for row in C),W)
                    h=max(1,*map(abs,y));g=max(1,min(fast//L,max(h,m))) if L<=fast else 1
                    K=min(len(zz(g)),max(0,cp_room));B={1,min(g,h),g}
                    for k in range(1,K+1):B.add(min(g,(1<<(7*k-1))-1))
                    for b in sorted(B):
                        S=Structure.build(b,y,bank);w=S.wire()
                        if len(w)>cp_room or w in out:continue
                        if all(S.step(S.initial,c,W)==S.initial for c in S.D):
                            # Globally absorbed initial state. Dynamic
                            # head always constant; static control offered.
                            continue
                        cost=sum(exposure[c]*max(1,T.n+sum(len(r)for r in T.rows)) for c,T in S.actions)
                        out[w]=Offer(S,tag,len(w),cost)
    # One cheap distinct offer per actual evidence origin before broad
    # tiers. No probabilistic ranking or cross-family exclusion.
    A=sorted(out.values(),key=lambda p:(p.physical,p.work,p.structure.wire()))
    first=[];seen=set()
    for x in A:
        if x.origin not in seen:seen.add(x.origin);first.append(x)
    B=set(id(x)for x in first)
    return tuple(first+[x for x in A if id(x)not in B])

@dataclass(frozen=True)
class Lane:
    model:object
    kind:str
    rank:int
    structure_key:bytes
    source_states:int
    extensional_table_bytes:int|None=None

def heuristic(H,T,C,global_counts,N,bits,W):
    # Exact integer directed derivative ranking vs the empirical
    # unconditional categorical law, NOT the actual old DGR score.
    # This is only a source-supported proposal order, never a prune.
    v=0;S=1<<bits
    for x,D in zip(T.states,C):
        R=H.distribution(x,W)
        if R is None:continue
        for c,n in D.items():
            a=F(N)*R.get(c,F(0))/global_counts[c]-1
            v+=n*(-(-a.numerator*S//a.denominator));W.charge(1,kind="empirical unconditional proposal ranking")
    return (3*max(0,v)+1)//2 # concave empirical gain upper, nats→bits via ln2>2/3

def ticket_tiers(N):
    from causal_native_package import u
    return tuple(dict.fromkeys(min(N,(1<<(7*k))-1)for k in range(1,len(u(max(1,N)))+1))) if N else ()

def profile_precision(N):
    # One-sided additional quantization regret < 1 bit at desired
    # precision before any memory-induced coarsening. No promise
    # on actual native input interval width or exported coarsening.
    return min(64,max(2,(3*max(1,N)).bit_length()+1))

def raw_head_menu(old,raw,O,offers,W,*,deadline,pass_seconds,cp_cap,aslim,
                  head_limit=None,progress=None):
    """Raw-only finite structure prep; keep no trajectory across offers.
    Wall admission is forecast, NOT a safe score exclusion: compare
    available time to measured same-source full pass per head, one shared
    old pass and one replay. This intentionally conservative planning
    scenario is not a native throughput bound. Caller may instead
    supply an explicit head-event contract.
    """
    from signed_sequence_fit import Trajectory,heads,ticket_counts,winner,exact_static
    from signed_sequence_model import Model,Structure,FactorHead,TableHead
    from pst_memory_bridge import Gate
    from predictive_state_operations import Refused
    from dgr_target_ledger import _head
    N=len(raw);bits=(8*max(1,N)).bit_length()+8
    if bits>55:raise Refused("actual native log tick bit extent")
    C0=Counter(raw);ext=ticket_tiers(N);stat=[];packs=[];reached=0;prep=[]
    def slots():
        # 1 old profile observer + 1 independent decoded replay.
        q=max(0,int((deadline-perf_counter())//pass_seconds)-2)
        return q if head_limit is None else min(q,head_limit)
    def size(M):return M.prefix_size()+2
    def ranker(L):return (L.rank,-size(L.model))
    def feasible(M):return size(M)<=cp_cap
    # Actual independent static full-row controls. Both winner and
    # empirical count field tiers are offered; select by surrogate.
    Z=Structure.build(1,(1,),());ks=Z.wire();exact_stat=None
    for e in ("winner",)+ext+(None,):
        r=winner(C0)if e=="winner"else ticket_counts(C0,e)
        if r is None:continue
        H=FactorHead.build(((1,),),(r,));M=Model(old,Z,H,Gate(1,0));z=H.wire()
        if not feasible(M):continue
        if e is None:exact_stat=Lane(M,"static",0,ks,1)
        if any(L.model.H.wire()==z for L in stat):continue
        # Exact unconditional derivative: N*sum(R)-N=0 for
        # rows supported on observed target alphabet.
        stat.append(Lane(M,"static",0,ks,1))
    # Include strongest full empirical count control and point control
    # at actual physical sizes; other static ticket tiers defer if slots.
    stat.sort(key=lambda x:size(x.model))
    if stat:
        full=stat[-1] if exact_stat is None else exact_stat;point=min(stat,key=lambda x:(len(x.model.H.lanes[0][1].A),size(x.model)))
        stat=list(dict.fromkeys((full,point)))+[x for x in stat if x not in (full,point)]
    if not stat:return (),dict(status="no payable static control",structures=0)
    # Actual strongest raw empirical target-row control for each
    # retained state trajectory. Every dynamic pack includes signed
    # and same-state categorical proposals before optional extra heads.
    def pack_rank(p):
        return max((ranker(x)for x in p if x.kind=="signed"),default=(-10**100,-10**100))
    def choose(q):
        if q<=0:return []
        A=[stat[0]]
        for P in sorted(packs,key=pack_rank,reverse=True):
            if len(A)+2>q:break
            A+=list(P[:2])
        # Matched controls first. Then actual other offered heads.
        E=[x for x in stat[1:]]+[x for P in packs if P[0]in A for x in P[2:]]
        E.sort(key=ranker,reverse=True)
        return A+E[:max(0,q-len(A))]
    last=0.0
    for J,x in enumerate(offers):
        q=slots()
        if q<3:break
        # Never spend the measured room reserved for one complete
        # signed/table/static comparison and old/replay. Extra prep
        # admission is forecast from actual preceding prep durations.
        if deadline-perf_counter()<5*pass_seconds+last:break
        S=x.structure;start=perf_counter()
        try:
            # Maximum actual state change positions bounded by action
            # occurrences plus document ends; no per-byte state vector.
            runs=min(N,len(O)-1+sum(C0[c]for c in S.D));states=min(state_cardinality(S.B,S.n),runs+1)
            _head(aslim,None,16*runs)
            T=Trajectory(raw,O,S,W,run_cap=runs,state_cap=max(1,states));C=T.counts(W);reached+=1
            if len(set(T.ids))<=1:
                prep.append(dict(origin=x.origin,bytes=x.physical,states=len(T.states),status="actual constant trajectory"));continue
            # Actual one-byte signed coefficient code yields a finite
            # rational orthogonal frame offer. Larger feasible frame
            # extents from actual operator coefficients also offered
            # when the same source-derived coefficient field permits.
            m=max(1,*(abs(v)for _,A in S.actions for row in A.rows for _,v in row))
            from signed_sequence_model import zz
            K=min(len(zz(m)),len(zz((1<<63)-1)))
            rot=tuple(dict.fromkeys(isqrt(((1<<(7*k-1))-1)//2)for k in range(1,K+1)))
            # Source finite count proposals; exact integer table counts
            # offered in addition to quantization field breakpoints.
            B=[];key=S.wire();duplicates=set()
            exact_table=None
            for H in heads(T,C,ext,rot,bits,W,table=True):
                M=Model(old,S,H,Gate(1,0));w=H.wire()
                if w in duplicates or not feasible(M):continue
                duplicates.add(w)
                Z0,same=exact_static(old,M,T)
                if same:
                    if Z0 is not None and feasible(Z0):
                        v=Z0.H.wire()
                        if not any(a.model.H.wire()==v for a in stat):
                            stat.append(Lane(Z0,"static",0,Z0.S.wire(),1))
                    continue
                v=heuristic(H,T,C,C0,N,bits,W)-8*(1<<bits)*(size(M)-len(old))
                kind="table" if isinstance(H,TableHead)else "signed"
                B.append(Lane(M,kind,v,key,len(T.states)))
            # Actual unrestricted integer count table is a strong
            # empirical same-state comparator, not only point or
            # rounded proposals.
            D=[]
            for s,A in zip(T.states,C):
                r=ticket_counts(A,None)
                if r is not None:D.append((s,r))
            if D:
                H=TableHead(S.n,tuple(sorted(D)));M=Model(old,S,H,Gate(1,0));w=H.wire()
                if feasible(M):
                    exact_table=next((z for z in B if z.model.H==H),None)
                    if exact_table is None and w not in duplicates:
                        v=heuristic(H,T,C,C0,N,bits,W)-8*(1<<bits)*(size(M)-len(old));exact_table=Lane(M,"table",v,key,len(T.states));B.append(exact_table)
            A=sorted((z for z in B if z.kind=="signed"),key=ranker,reverse=True)
            F0=sorted((z for z in B if z.kind=="table"),key=ranker,reverse=True)
            if A and F0:
                if exact_table is not None:F0=[exact_table]+[z for z in F0 if z!=exact_table]
                # Matched exact-count arbitrary state table always
                # eligible, in addition to the best empirical proposal.
                # Extensional source table size of the leading signed
                # decoder: same whole source law at any common gate.
                from dataclasses import replace
                D=[]
                for s,Q in zip(T.states,C):
                    if not Q:continue
                    v=A[0].model.H.distribution(s,W)
                    if v is not None:D.append((s,ticket_counts(v,None)))
                if D:
                    H=TableHead(S.n,tuple(sorted(D)));M=Model(old,S,H,Gate(1,0))
                    A[0]=replace(A[0],extensional_table_bytes=size(M))
                p=(A[0],F0[0],*sorted(A[1:]+F0[1:],key=ranker,reverse=True))
                packs.append(p)
                # Retain complete packs only; dropped/unvisited are
                # proposal deferral, not proof of no source gain.
                keep=choose(slots());ids={p[0].structure_key for p in packs if p[0]in keep}
                packs=[p for p in packs if p[0].structure_key in ids]
                # Bound retained offers by current forecast capacity;
                # actual native memory admission later can only defer.
                keepids={(z.structure_key,z.model.H.wire())for z in keep}
                packs=[tuple(z for j,z in enumerate(p)if j<2 or(z.structure_key,z.model.H.wire())in keepids)for p in packs]
            prep.append(dict(origin=x.origin,bytes=x.physical,state_bits=S.state_bits,states=len(T.states),runs=len(T.ends),action_uses=T.transitions,offered_heads=len(B),nonstatic_signed=len(A),same_state_table=len(F0)))
        except (Refused,MemoryError)as e:
            prep.append(dict(origin=x.origin,bytes=x.physical,status="structure partial: "+(str(e)or type(e).__name__)))
        finally:
            # No raw run ledger retained across structure proposals.
            T=C=None;last=max(last,perf_counter()-start)
        if progress is not None:progress(dict(structures_seen=len(prep),structures_offered=len(offers),retained_heads=len(choose(slots())),elapsed=perf_counter()-START))
    A=choose(slots())
    # Keep at least one matched dynamic pair to justify new old pass.
    if not any(x.kind=="signed"for x in A):A=[]
    return tuple(A),dict(structures=len(offers),seen=len(prep),actual_state_trajectories=reached,selected_heads=len(A),per_structure=prep,forecast_head_slots=slots(),scope="source support proposal order only; omitted candidates unresolved")

def measured_reserve(J,source,oldsha,basesha):
    if J.get("cp_sha256")!=oldsha or J.get("old_cp_sha256")!=basesha or any((J.get("source")or{}).get(k)!=source[k]for k in ("sha256","bytes","docs","offsets_sha256")):raise ValueError("actual prior static incumbent/source timing identity")
    P=J.get("selected_ledger")or{};N=source["bytes"]
    if not P.get("complete")or P.get("requested")!=N or P.get("events_done")!=N:raise ValueError("complete actual same-source prior pass required")
    t=float(P.get("full_seconds",0))
    if not math.isfinite(t)or t<=0:raise ValueError("actual measured prior old pass")
    Q=P.get("native")or{};A=Q.get("old")or{}
    resident=max((int(A.get("resident_"+k,0))+int(A.get("base_named_"+k,0))for k in ("start","end")),default=0)
    scratch=int(Q.get("scratch_bytes",0))
    # Prior measured named resident/scratch and physical AS growth
    # are forecasts for common old observer, never certified maxima.
    # Output buffers of current synchronous consumer charged separately.
    snapshots=P.get("actual_as_snapshots")or{};start=snapshots.get("initial")
    asgrow=max((int(v)-int(start)for k,v in snapshots.items()if start is not None and v is not None),default=0)
    if resident<=0 or scratch<0:raise ValueError("actual prior named observer receipt")
    return t,resident+scratch,max(asgrow,0),P

def native_geometry(A,old,raw,O,args,W,aslim,reserve,named_old,asgrow):
    """Actual native preparation-only quote; no source observation.
    Reserve same-source measured old geometry and one widest event,
    then choose maximal useful profile packet allowed by named/AS
    headroom; root may impose tighter actual byte contract. Defer
    complete matched packs before old pass if quote does not fit.
    """
    from sqa_native import Prepared
    from signed_sequence_model import base_control
    from predictive_state_operations import Refused
    from dgr_target_ledger import _head
    base,w=base_control(old);N=len(raw);q=max(1,len(w));minchunk=32*(q+1)
    stream_max=min(args.memory,minchunk*max(1,max((b-a for a,b in zip(O,O[1:])),default=1)))
    if args.stream_bytes is not None:stream_max=min(stream_max,args.stream_bytes)
    if stream_max<minchunk:raise Refused("actual one widest old event packet")
    t=perf_counter();quote=None
    # Preserve one full signed/table/static comparison. Remove only
    # complete extra packs or optional controls; no score prune.
    def smaller(A):
        if len(A)<=3:return ()
        by={}
        for z in A:
            if z.kind!="static":by.setdefault(z.structure_key,[]).append(z)
        for i in range(len(A)-1,-1,-1):
            z=A[i]
            if z.kind=="static":
                if sum(x.kind=="static"for x in A)>1:return A[:i]+A[i+1:]
                continue
            b=by[z.structure_key]
            more=sum(x.kind==z.kind for x in b)>1
            if more:return A[:i]+A[i+1:]
            if len(by)>1:return tuple(x for x in A if x.structure_key!=z.structure_key)
        return ()
    trials=[]
    while A:
        W.charge(1,kind="actual native prepare-only quote")
        end=W.end-perf_counter()
        if end<=0:raise Refused("actual source admission deadline")
        try:
            with Prepared(args.native_lib,tuple(x.model for x in A),raw,O,memory=args.memory,
                          seconds=end,bits=args.bits,physical_limit=aslim,
                          log_entries=0,profile_bytes=0,profile_precision=0)as P:
                R=P.receipt
                # Exact fixed named CP packet/raw/frame overhead +
                # measured preparation resident; old reserve forecast.
                ext=N+P.external_model_bytes+8*len(O)+16*len(A)+224
                oldneed=N+8*len(O)+len(base)+named_old+minchunk
                room=min(args.memory-ext-P.reserved,
                         args.memory-P.external_model_bytes-P.reserved-oldneed)
                # Measured actual process AS at preparation; reserve
                # prior AS increase, at least old named resident.
                head,_=_head(aslim,None);room=min(room,head-max(named_old+minchunk,asgrow))
                # Exact native finite useful hash geometry, one half-full
                # table/head + shared rebin; larger packets never add
                # more than N distinct observed ratio records.
                slots=1<<(max(1,2*max(1,N))-1).bit_length()
                useful=40*slots*(int(R["heads"])+1)+len(A)*(48+32+64)
                room=min(room,useful)
                if args.profile_bytes is not None:room=min(room,args.profile_bytes)
                # Minimum actual known half-full hash slots (2 per H)
                # and one 2-slot scratch, plus metadata. Native exact
                # allocation is authority, this is only preadmission.
                minimum=40*2*(int(R["heads"])+1)+int(R["heads"])*(48+32)
                trials.append(dict(heads=len(A),quote=R,profile_room=room,minimum_profile_geometry=minimum))
                if room>=minimum:
                    quote=(R,int(room));break
        except (Refused,MemoryError)as e:trials.append(dict(heads=len(A),refused=str(e)or type(e).__name__))
        except Exception as e:
            from semantic_shared_renewal_io import Unresolved
            if not isinstance(e,Unresolved):raise
            trials.append(dict(heads=len(A),refused=str(e)))
        # Entire candidate batch not yet observed; preparation-only
        # geometric fallback is safe. No silent restart of old stream.
        A=smaller(A)
        import gc
        gc.collect()
    if not A or quote is None:raise Refused(("actual minimum matched native profile preparation unaffordable",trials))
    return A,quote[1],stream_max,dict(seconds=perf_counter()-t,trials=trials,
        measured_old_named_reserve=named_old,measured_old_as_growth=asgrow,scope="previous same-source actual geometry is a resource forecast; native measured admission and AS authoritative")

def fit_profile(M,P,bits,W,old,cp_cap,incumbent=0):
    """Optimize exact concave lower and upper endpoint profiles with
    existing all-positive physical scalar gate solver. For each fixed
    rate true complete source gain lies between these endpoint laws.
    Optimizing both gives valid finite offered all-rate bounds without
    treating a rounded midpoint as exact truth.
    """
    from event_effect_patch_adapter import MixtureProfile,GeneralRoot
    from event_cursor_gate_v2 import fit_gate
    from pst_memory_bridge import Gate
    from signed_sequence_model import Model
    from predictive_state_operations import Refused
    f=M.prefix_size();prefix=M.prefix()
    def encode(b,a):return prefix+Gate(b,a).wire()
    A=tuple((l,n)for (l,h),n in P.D.items());B=tuple((h,n)for (l,h),n in P.D.items())
    L=MixtureProfile(A);U=L if A==B else MixtureProfile(B)
    a=fit_gate(L,old,f,encode,bits,W,incumbent,cp_cap,root_factory=GeneralRoot)
    cp=None;lo=incumbent;hi=None;score=None;complete=a.complete
    # Lower endpoint optimum itself is already a valid source lower.
    # Preserve it before any optional upper solve/profile reevaluation.
    if a.cp is not None:
        cp=a.cp;lo=a.lower;score=(a.raw[0],None)
        try:
            Z=Model.read(cp);w=P.value(Z.gate.rate,bits,W)
            fee=8*(1<<bits)*(len(cp)-len(old));score=w;lo=w[0]-fee;hi=w[1]-fee
        except (Refused,MemoryError):complete=False
    b=a if U is L else None
    if b is None:
        try:
            b=fit_gate(U,old,f,encode,bits,W,max(incumbent,lo),cp_cap,root_factory=GeneralRoot)
            if b.cp is not None:
                Z=Model.read(b.cp);w=P.value(Z.gate.rate,bits,W)
                fee=8*(1<<bits)*(len(b.cp)-len(old))
                if w[0]-fee>lo:lo=w[0]-fee;hi=w[1]-fee;cp=b.cp;score=w
        except (Refused,MemoryError):complete=False
    if cp is not None:
        Z=Model.read(cp)
        if Z.old!=old or Z.S!=M.S or Z.H!=M.H:raise AssertionError("actual gate-only decoded CP")
    upper=None if b is None else b.upper
    if upper is not None:upper=max(upper,lo)
    return cp,dict(lower=lo,upper=upper,selected_upper=hi,raw=score,
                  complete=complete and b is not None and b.complete,
                  points=a.points+(0 if b is a or b is None else b.points),
                  status_lower=a.status,status_upper="unresolved" if b is None else b.status)


def select_native(A,old,raw,O,args,W,aslim,reserve,named_old,asgrow,progress=None):
    from sqa_native import Prepared,stream_old,score_source,PInfo
    import ctypes
    from signed_sequence_fit import Profile
    from signed_sequence_model import Model
    from predictive_state_operations import Refused
    from semantic_shared_renewal_io import Unresolved
    from dgr_target_ledger import _head
    bits=args.bits;N=len(raw);base_end=W.end;W.end=base_end-reserve
    fits=[];best=0;proposed=None;chosen=None;proposed_raw=None;batch=None
    groups={k:dict(lower=0,upper=0,complete=True,lanes=0)for k in ("signed","table","static")}
    report={}
    try:
        A,profile_bytes,stream_bytes,quote=native_geometry(A,old,raw,O,args,W,aslim,reserve,named_old,asgrow);report["native_geometry"]=quote
        report["admitted_lanes"]=len(A);report["actual_native_head_events"]=N*len(A)
        report["native_profile_bytes"]=profile_bytes;report["stream_bytes_cap"]=stream_bytes
        M=tuple(x.model for x in A)
        with Prepared(args.native_lib,M,raw,O,memory=args.memory,seconds=W.end-perf_counter(),bits=bits,
                      physical_limit=aslim,log_entries=0,profile_bytes=profile_bytes,profile_precision=profile_precision(N))as P:
            # All lanes neutral: collect exact semantic/base ratio
            # profiles but skip needless fixed gate logs. The actual
            # full zero-gate result is a strong identity check.
            old_receipt=stream_old(P,args.selected_lib,stream_bytes=stream_bytes,cache_bytes=args.cache_bytes)
            scores=P.results();report["old_profile_observer"]=old_receipt;report["native_profile_pass"]=P.receipt;report["native_profile_pass_completed"]=True
            if any((s["raw_lo"],s["raw_hi"])!=(0,0)for s in scores):raise AssertionError("actual neutral source gate")
            for i,x in enumerate(A):
                W.charge(1,kind="actual complete native profile consumer")
                z=groups[x.kind];z["lanes"]+=1;start=perf_counter()
                try:
                    # Borrowed packed native records, one profile at
                    # a time. No raw-byte Python observer. Actual
                    # physical AS and optional caller named cap.
                    I=PInfo()
                    if P.L.sqa_profile_info(P.ptr,i,ctypes.byref(I)):raise Refused("actual native profile info unavailable")
                    W.charge(int(I.records),int(I.records),kind="actual native profile export records")
                    p,meta=P.as_profile(i,output_bytes=profile_bytes)
                    if p.active!=sum(p.D.values())or p.active>N:raise AssertionError("actual complete native ratio profile")
                    V=fit_profile(x.model,p,bits,W,old,args.cp_cap,z["lower"])
                    cp,Q=V;Q.update(kind=x.kind,structure_bytes=len(x.structure_key),state_bits=x.model.S.state_bits,
                        source_states=x.source_states,extensional_table_bytes=x.extensional_table_bytes,
                        profile=meta,seconds=perf_counter()-start,cp_bytes=None if cp is None else len(cp))
                    fits.append(Q);z["lower"]=max(z["lower"],Q["lower"])
                    z["upper"]=None if Q["upper"] is None or z["upper"] is None else max(z["upper"],Q["upper"])
                    z["complete"]&=Q["complete"]
                    if cp is not None and Q["lower"]>best:
                        best=Q["lower"];proposed=cp;chosen=x.kind;proposed_raw=Q["raw"]
                        if progress is not None:progress(dict(event="strict_profile_lower_not_yet_replayed",kind=chosen,paid_lower=best,cp_bytes=len(cp),elapsed=perf_counter()-START))
                except (Refused,Unresolved,MemoryError,RecursionError)as e:
                    z["upper"]=None;z["complete"]=False
                    fits.append(dict(kind=x.kind,status="profile partial",refused=str(e)or type(e).__name__))
                finally:p=None
            report["native_profile_complete"]=True
    except (Refused,Unresolved,MemoryError,RecursionError)as e:
        report["refused"]=str(e)or type(e).__name__;report["native_profile_complete"]=False
        # If initial old pass was partial, no profiles accepted. A
        # later profile consumer refusal retains only already finished
        # profiles; remaining head upper is unknown.
    finally:
        W.end=base_end
    for k,z in groups.items():
        if z["lanes"]<sum(x.kind==k for x in A):z["complete"]=False;z["upper"]=None
    report.update(profile_fits=fits,controls=groups,proposed_paid_lower=best,proposed_kind=chosen,
        complete_offered_rate_profiles=all(z["complete"]for z in groups.values()),
        scope="actual selected finite head menu and physical gate endpoint bounds. Unvisited structure/head/precision offers, arbitrary categorical readouts and unseen data unresolved.")
    if proposed is None:return old,report
    # No native batch/profile objects or all-head old state live during
    # independent complete decoded replay. Exactly one final winner
    # replay; no replay for intermediate proposal rates.
    A=();M=None;P=None;import gc;gc.collect()
    try:
        Z=Model.read(proposed)
        if Z.wire()!=proposed or Z.old!=old:raise AssertionError("actual final canonical independent decoder")
        q=score_source(args.native_lib,args.selected_lib,(proposed,),raw,O,memory=args.memory,
            seconds=W.end-perf_counter(),bits=bits,stream_bytes=report["stream_bytes_cap"],physical_limit=aslim,
            cache_bytes=args.cache_bytes,log_entries=args.log_entries)
        if not q["complete"]or len(q["scores"])!=1:raise Refused("actual independent native replay partial")
        v=q["scores"][0];a,b=proposed_raw;l=max(a,v["raw_lo"]);h=v["raw_hi"] if b is None else min(b,v["raw_hi"])
        if l>h:raise AssertionError("actual source profile/decoded native interval disjoint")
        fee=8*(1<<bits)*(len(proposed)-len(old));lower=l-fee;upper=h-fee
        if lower<=0:raise AssertionError("strict actual source paid proposal lost on interval intersection")
        report.update(verified_replay=q,verified=dict(kind=chosen,raw_lo=l,raw_hi=h,fee=fee,paid_lo=lower,paid_hi=upper,cp_bytes=len(proposed)))
        if chosen=="signed":
            K=[groups[k]["upper"]for k in ("static","table")]
            report["signed_vs_admitted_controls_lower"]=None if any(x is None for x in K)else lower-max(K)
        return proposed,report
    except (Refused,Unresolved,MemoryError,RecursionError)as e:
        report["replay_refused"]=str(e)or type(e).__name__;return old,report

def main():
    p=argparse.ArgumentParser()
    for k in ("base","raw","meta","plan","prior-report","native-lib","selected-lib","out","report"):p.add_argument("--"+k,required=True)
    p.add_argument("--relative")
    p.add_argument("--seconds",type=float,required=True);p.add_argument("--memory",type=int,required=True)
    p.add_argument("--cp-cap",type=int,required=True) # actual whole portable CP physical affordability contract
    p.add_argument("--work",type=int);p.add_argument("--records",type=int)
    p.add_argument("--native-head-events",type=int) # optional actual named evaluation cap, not a default empirical guess
    p.add_argument("--profile-bytes",type=int);p.add_argument("--stream-bytes",type=int)
    p.add_argument("--cache-bytes",type=int,default=0);p.add_argument("--log-entries",type=int,default=0)
    a=p.parse_args()
    if not math.isfinite(a.seconds)or a.seconds<=0 or any(x is not None and x<1 for x in (a.memory,a.cp_cap,a.work,a.records,a.native_head_events,a.profile_bytes,a.stream_bytes))or min(a.cache_bytes,a.log_entries)<0:raise ValueError("actual source resource contract")
    aslim=limit_as(a.memory);deadline=START+a.seconds
    from predictive_state_operations import Work,Refused
    from semantic_shared_renewal_io import Unresolved
    from signed_sequence_model import base_control
    old=Path(a.base).read_bytes();base,w=base_control(old);oldsha=digest(old);basesha=digest(base)
    if not old.startswith(b"ICP1")or len(old)>a.cp_cap:raise ValueError("actual frozen static corrected source CP and whole cap")
    # Preserve exact old checkpoint before any optional new source work.
    atomic(a.out,old);current=old;report=dict(old_cp_sha256=oldsha,reference_dgr_sha256=basesha,
       old_bytes=len(old),cp_cap=a.cp_cap,actual_as_limit=aslim,wall_contract=a.seconds,scope="source-only native signed algebraic operation acquisition")
    W=None;source=None
    def progress(z):print(json.dumps(z,separators=(",",":")),flush=True)
    try:
        raw,O,source=load_source(SimpleNamespace(raw=a.raw,metadata=a.meta));N=len(raw)
        source["offsets_sha256"]=digest(b"".join(int(x).to_bytes(8,"little")for x in O));report["source"]=source
        a.bits=(8*max(1,N)).bit_length()+8;report["bits"]=a.bits
        if not N or a.bits>55:raise Refused("actual nonempty source/native log width")
        j0=Path(a.plan).read_bytes();P=json.loads(j0);R=None if a.relative is None else json.loads(Path(a.relative).read_bytes())
        J=json.loads(Path(a.prior_report).read_bytes())
        reserve,named_old,asgrow,prior=measured_reserve(J,source,oldsha,basesha)
        report["prior_observer_forecast"]=dict(seconds=reserve,named_resident_scratch=named_old,as_growth=asgrow,
            scope="actual complete same-source prior pass, not future time/physical bound")
        W=Work(math.inf if a.work is None else a.work,math.inf if a.records is None else a.records,deadline-perf_counter())
        # Counter exact actual raw only, not likelihood or labels.
        C=Counter(raw);X,relative,RC=bind_plan(P,R,old,source,C,digest(j0))
        if X is None:raise Refused("no admitted actual raw support witness; unknown other structures")
        report["moment_offer"]=dict(raw_support=True,relative=relative is not None,relative_rational=RC is not None,
            scope="private empirical moment proposals only; no population/state identification")
        if deadline-perf_counter()<5*reserve:raise Refused("forecast cannot cover even matched static/signed/table profile and independent replay")
        # Preserve preparation forecast room for one exact matched
        # comparison; actual work and wall admission remain authoritative.
        W.end=deadline-5*reserve
        offers=structural_offers(X,relative,RC,C,W,a.cp_cap-len(old))
        lim=None if a.native_head_events is None else a.native_head_events//N
        A,Q=raw_head_menu(old,raw,O,offers,W,deadline=deadline,pass_seconds=reserve,cp_cap=a.cp_cap,aslim=aslim,head_limit=lim,progress=progress)
        report["raw_head_menu"]=Q;del offers,C
        if not A:raise Refused("no material nonstatic matched head pack under actual forecast and resources")
        W.end=deadline
        current,Q=select_native(A,old,raw,O,a,W,aslim,reserve,named_old,asgrow,progress)
        report["acquisition"]=Q
    except (Refused,Unresolved,MemoryError,RecursionError,OSError)as e:
        report["refused"]=str(e)or type(e).__name__
    # No unverified provisional CP written. Actual full paid score
    # only on complete native profile + canonical decoded replay.
    if current!=old:atomic(a.out,current)
    report.update(accepted=current!=old,cp_bytes=len(current),cp_sha256=digest(current),full_seconds_before_finalization=perf_counter()-START,
       named_work=None if W is None else W.n,named_peak_records=None if W is None else W.peak,
       named_stats=None if W is None else dict(W.stats),wall_scope="full CLI excluding external native compilation and final report fsync; outer watchdog authoritative",**nowusage())
    atomic_json(a.report,report)
if __name__=="__main__":main()
