"""Actual Phase280 input-only stochastic fork/interaction geometry.
Uses owner immutable event tape + actual offered PGM templates; no
answer labels, target probabilities, heldout, raw text loader or fit.
Exact sparse single rewire fork and two ordered rewire interactions
on append-only baseline, same public raw-address IDs:
delta_ab=(R_b-I)delta_a; later ordinary append cancels from difference.
Query-visible local rooted counts at actual query addresses only.
Merge/retire first forks report future physical address reuse geometry;
not full nonlinear pair exclusion. No runtime persistent posterior claim
because current JRA answer signature is terminal only.
"""
from collections import defaultdict,Counter
from pathlib import Path
import pickle,hashlib,time,sys,json,resource
from phase244_latent_key_geometry import load
from context_key_graph import Schema
from recurrent_raw_context import Event,append_templates,materialize
from recurrent_activation_atlas import _parts
from joint_latent_parse import Limits,Refused
from latent_rule_provenance import Arena
from persistent_incidence_memory import Spec

def add(D,k,v):
    if v:
        z=D.get(k,0)+v
        if z:D[k]=z
        elif k in D:del D[k]

def signature(D):return tuple(sorted(D.items()))
def delta_apply(op,refs,args,edges,S,L):
    """Exact linear map-minus-identity on actual signed sparse edge
    differences. PGM Rewrite.outputs semantics, no gold.
    """
    A=tuple(args[j]for j in refs);D={}
    for (r,p),c in edges:
        L.charge(1+len(p));add(D,(r,p),-c)
        for q,n in op.outputs(S,r,p,A,L):
            z=tuple((p if t.kind==0 else A)[t.index]for t in q.ports)
            add(D,(q.route,z),c*n)
    return D
def rooted(D,Q,L):
    A={}
    for (r,p),n in D.items():
        for j,v in enumerate(p):
            L.charge()
            if v in Q:add(A,(r,j,v),n)
    return len(A)
def encode(rows,S,L):
    I={};R=[];Q=set()
    for e in rows:
        if not isinstance(e,Event):raise ValueError("actual owner typed event")
        a=S.routes[e.route];p=tuple(I.setdefault((t.namespace,w),len(I))for t,w in zip(a.ports,e.values))
        if len(p)!=len(a.ports)or a.field not in (0,1):raise ValueError("actual pre-answer route")
        L.charge(1+len(p));R.append((e.route,p))
        if a.field==1:Q.update(p)
    return R,Q
def classify(S,O,L):
    """Use training source atlas resolved semantics; exact sparse route
    if one keep rewrite with single equality test, all other rewrites
    direct sparse fallback. Multiple edit templates unresolved unless
    actual merge-only or retire-only source structure.
    """
    H=defaultdict(list);stats=Counter()
    for i,o in enumerate(O):
        L.charge();K=materialize(S,(),(),o);P=_parts(K,o.route)
        if P and all(a[0]=="merge"for a in P):
            H[o.route].append((i,"merge",tuple(a[1]for a in P)));stats["merge"]+=1
        elif P and len(P)==1 and P[0][0]=="rewrite":
            _,after,op,refs=P[0]
            if op.keep and len(op.rules)==1 and len(op.rules[0].tests)==1 and op.rules[0].tests[0].kind==0:
                r=op.rules[0];t=r.tests[0]
                H[o.route].append((i,"rewire_index",after,op,refs,r.source,t.port,refs[t.value]));stats["rewire_index"]+=1
            else:H[o.route].append((i,"rewire_direct",after,op,refs));stats["rewire_direct"]+=1
        else:
            T=o.template;B=append_templates(S)[o.route]
            if T.steps[:len(B.steps)]==B.steps and len(T.steps)==len(B.steps)+1 and T.steps[-1].tag in (3,4)and len(T.steps[-1].args)==1 and not T.steps[-1].guards and not T.outputs:
                H[o.route].append((i,"retire",T.steps[-1].args[0]));stats["retire"]+=1
            else:stats["unresolved_offer"]+=1
    return H,stats

def merge_map(args,groups):
    A=list(args);D={}
    for g in groups:
        h=A[g[0]];V={A[j]for j in g}
        A=[h if v in V else v for v in A]
        # Compose actual successive public transport on all original
        # argument values. Later same raw keys map to survivor.
        for v in tuple(D):
            if D[v]in V:D[v]=h
        for v in V:
            if v!=h:D[v]=h
    return {v:h for v,h in D.items()if v!=h}

def run(seconds,cells,work,*,pair_records,owner_certified=False):
    if not owner_certified:raise ValueError("actual owner Phase280 input tape and offer catalogue binding")
    t=time.monotonic();base,bank,G,*_=load()
    schema,old,source,rows=pickle.loads(Path("phase280_recurrent_event_tape.private.bin").read_bytes())
    if old!=hashlib.sha256(base).hexdigest()or type(source)is not str or len(source)!=64 or any(c not in "0123456789abcdef"for c in source):raise ValueError("actual phase280 old/source binding")
    S=Schema.read(schema,G,bank)
    if S.wire()!=schema or S.target_field!=2:raise ValueError("actual same frozen pre-answer source schema")
    O=pickle.loads(Path("phase280_recurrent_offers.private.bin").read_bytes())
    L=Limits(work,cells,seconds);A=Arena(L);Sp=Spec.from_schema(S);stats=Counter();classified=Counter();offers=Counter();pairs=Counter();pair_frames=Counter();visible_pairs=Counter();reasons=None;done=0;event_done=0
    try:
        H,classified=classify(S,O,L)
        # Owner tape already acquired; no raw bytes read again. Count
        # only actual event/port and private key bytes in named storage.
        A.add(sum(2+sum(2+sum(1+len(v)for v in e.values)for e in f)for f in rows))
        for f in rows:
            R,Q=encode(f,S,L);B=Arena(L);past=Counter();post=defaultdict(Counter)
            active=[];active_ids={};active_post=defaultdict(set)
            later=Counter(v for r,p in R for v in set(p));query_later=Counter(v for r,p in R if S.routes[r].field for v in set(p));frame_pairs=set()
            try:
                for pos,(r,p)in enumerate(R):
                    for v in set(p):later[v]-=1;query_later[v]-=int(S.routes[r].field==1)
                    e=(r,p)
                    # baseline append-only occurrence index incl duplicate
                    # edges actual multiplicity.
                    def append():
                        if not past[e]:B.add(2+len(p))
                        past[e]+=1
                        for j,v in enumerate(p):
                            q=(r,j,v)
                            if not post[q][e]:B.add(4+len(p))
                            post[q][e]+=1
                    # all actual "after append" offers can use same
                    # indexed baseline current occurrence added in place.
                    append()
                    pending=[]
                    for a in H.get(r,()):
                        i,k=a[:2];L.charge();stats[k+"_uses"]+=1
                        if k=="merge":
                            D=merge_map(p,a[2])
                            if not D:continue
                            stats["merge_forks"]+=1;offers[i]+=1
                            V=set(D)|set(D.values())
                            if any(later[v]>0 for v in V):stats["merge_future_reuse"]+=1
                            if any(query_later[v]>0 for v in V):stats["merge_future_query_reuse"]+=1
                            continue
                        if k=="retire":
                            v=p[a[2]];stats["retire_forks"]+=1;offers[i]+=1
                            if later[v]>0:stats["retire_future_reuse"]+=1
                            if query_later[v]>0:stats["retire_future_query_reuse"]+=1
                            continue
                        after,op,refs=a[2:5]
                        if k=="rewire_index":
                            rr,j,z=a[5:8];q=(rr,j,p[z])
                            E=post.get(q,{})
                            ids=active_post.get(q,())
                        else:E=past;ids=range(len(active))
                        # Before-append actual template excludes exactly
                        # current new occurrence, not every identical edge.
                        V=tuple((x,n-int(not after and x==e))for x,n in E.items()if n-int(not after and x==e))
                        D=delta_apply(op,refs,p,V,Sp,L)
                        if D:
                            stats["rewire_forks"]+=1;offers[i]+=1
                            v=rooted(D,Q,L)
                            if v:stats["rewire_query_visible_forks"]+=1
                            # Pending grouped effects are inserted ONLY after
                            # all current-event offers, never same-event pairs.
                            z=signature(D);B.add(3+sum(3+len(p0)for (r0,p0),c in z));pending.append((i,z))
                        # Exact interaction (R_b-I)delta_a over surviving
                        # earlier forks. Index checks only potentially
                        # affected edge support; complete for single-test keep.
                        for j0 in ids:
                            z,C=active[j0];L.charge()
                            d=delta_apply(op,refs,p,z,Sp,L)
                            if not d:continue
                            n=sum(C.values());stats["rewire_pair_interactions"]+=n
                            V=dict(z)
                            for x,c in d.items():add(V,x,c)
                            if not V:stats["rewire_pair_erases_earlier_effect"]+=n
                            else:stats["rewire_pair_retains_earlier_effect"]+=n
                            v=rooted(d,Q,L)
                            if v:stats["rewire_pair_query_visible_interaction"]+=n
                            if V and rooted(V,Q,L):stats["rewire_pair_query_visible_survival"]+=n
                            for j,n0 in C.items():
                                q=j,i
                                if q not in pairs:
                                    if len(pairs)>=pair_records:raise Refused("actual distinct interacting offered pair record cap")
                                    A.add(7)
                                pairs[q]+=n0
                                if q not in frame_pairs:B.add(2);frame_pairs.add(q)
                                if v:
                                    if q not in visible_pairs:A.add(3)
                                    visible_pairs[q]+=n0
                    for i,z in pending:
                        j=active_ids.get(z)
                        if j is None:
                            B.add(4+sum(3+len(p)for (r,p),c in z));j=len(active);active_ids[z]=j;active.append((z,Counter()))
                            for (r0,p0),c in z:
                                for k,v in enumerate(p0):
                                    x=(r0,k,v)
                                    if j not in active_post[x]:B.add(2);active_post[x].add(j)
                        C=active[j][1]
                        if i not in C:B.add(2)
                        C[i]+=1
                    event_done+=1
                for k in frame_pairs:pair_frames[k]+=1
                stats["max_active_effect_groups"]=max(stats["max_active_effect_groups"],len(active));stats["active_effect_groups_sum"]+=len(active)
                done+=1
            finally:B.close()
    except (Refused,MemoryError)as e:reasons=str(e)
    finally:A.close()
    return dict(scope="actual frozen pre-answer TRAIN input-only fork geometry; ordered linear rewrite pair interactions exact on append-only baseline; no repeated posterior reads or answer likelihood claim",
                complete=done==len(rows)and reasons is None,frames=done,total_frames=len(rows),events=event_done,
                offered=len(O),classified=dict(classified),counts=dict(stats),
                distinct_active_offers=len(offers),distinct_interacting_rewrite_offer_pairs=len(pairs),
                distinct_query_visible_interaction_pairs=len(visible_pairs),max_pair_frame_support=max(pair_frames.values(),default=0),
                max_pair_interaction_uses=max(pairs.values(),default=0),refusal=reasons,
                seconds=time.monotonic()-t,peakRSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,named=L.receipt())
if __name__=="__main__":
    print(json.dumps(run(float(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),pair_records=int(sys.argv[4]),owner_certified=len(sys.argv)==6 and sys.argv[5]=="--owner-certified"),indent=2))
