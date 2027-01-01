"""Exact static physical-rule relevance before ANY nominal support grounding.

Abstract predicate productivity ignores tuple compatibility, so only an
overapproximation of actual positive proof existence. Inside/outside
minimal physical mask contexts identify whether a distinguished actual
rule use or input predicate can occur in ANY affordable abstract proof.
Unlike inside-only minima, does not erase a rule merely because another
proof already makes its head predicate productive.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from latent_rule_provenance import Compiler,Budget,Arena,Antichain,multiply,ids
from latent_relation_head import Head
from joint_latent_parse import Refused


def nonneutral_head_min(queries,K):
    """Actual RMH1 nonneutral row lower, independent of target labels.
    One nonempty row: tag4, count>=1, key>=1(all Boolean) or
    >=2 per encoded query blob, layout>=1, proper compact ticket row
    >=min(4,1+K). Dictionary cannot reduce this mandatory row.
    """
    if type(K)is not int or K<1:raise ValueError('actual nonempty answer dictionary')
    Q=tuple(queries);key=1 if all(q.mode==0 for q in Q)else 2*len(Q)
    return 6+key+min(4,1+K)


def query_caps(C,answers,absolute_cap,empty_outer_size):
    """Caller-certified actual additive embedded Program/head byte
    tariff and monotone deletion of OTHER queries. empty_outer_size
    returns actual complete CP bytes length with no optional rules and
    empty head. Any active descendant containing q pays >= this base,
    actual optional rule payload floor, and nonempty head payload.
    """
    if type(absolute_cap)is not int or absolute_cap<0:raise ValueError('actual physical CP cap')
    K=len(answers);out=[]
    for j,q in enumerate(C.queries):
        P=C.program(0,(j,));a=empty_outer_size(P)
        if type(a)is bytes:a=len(a)
        if type(a)is not int or a<0:raise ValueError('actual full empty-head physical byte length')
        out.append(absolute_cap-a-nonneutral_head_min((q,),K))
    return tuple(out)


@dataclass(frozen=True)
class Screen:
    cap:int
    queries:tuple # original query IDs not proven constant empty
    rules:tuple # original all-rule IDs possible in affordable abstract proof
    optional:tuple # original optional physical IDs
    inputs:tuple # actual potentially visible writable predicate IDs
    empty_queries:tuple
    physical_query_exclusions:tuple
    complete:bool
    stats:dict


def writable(P):
    """Only actual routed positive alternatives, no raw source labels."""
    out=set()
    for i in {i for j,t,i in P.routes}:
        c=P.choices[i]
        for E,p in zip(c.effects,c.tickets):
            if not p:continue
            for w in E:
                if w.mode:raise Refused('positive static relevance requires actual insert-only writes')
                out.add(w.pred)
    return frozenset(out)


def static_screen(C,cap,*,queries=None,L=None,physical_query_exclusions=()):
    """Complete proof only when abstract inside/outside fixed points finish.
    cap actual lower byte allowance for ALL supplied query candidates;
    use MAX single-query allowance to preserve a shared whole menu.
    More restrictive per-query bounds require caller filtering all
    infeasible (mask,Q) combinations before any source authority.
    """
    L=C.L if L is None else L
    if type(cap)is not int or cap<0:raise ValueError('actual finite rule payload cap')
    if C.B.cap is not None:cap=min(cap,C.B.cap)
    B=Budget(C.optional,cap);R=C.R;N=len(C.P.sigs);guards=C.rule_masks
    Q=tuple(range(len(C.queries)))if queries is None else tuple(queries);W=writable(C.P);A=Arena(L);stats={}
    fallback=Screen(cap,Q,tuple(range(len(R))),tuple(range(B.n)),tuple(sorted(W)),(),tuple(physical_query_exclusions),False,dict(complete=False))
    try:
        A.add(4*N+3*len(R));I=[Antichain(B,A)for _ in range(N)];uses=defaultdict(set);byhead=defaultdict(set)
        active=tuple(i for i,m in enumerate(guards)if B.possible(m))
        for p in W:I[p].put(0)
        for i in active:
            r=R[i];byhead[r.head.pred].add(i)
            for p in {a.pred for a in r.body}:A.add(2);uses[p].add(i)
        todo=deque(active);pending=set(active);inside_steps=0
        # Positive least fixed point of abstract existence proof masks.
        while todo:
            i=todo.popleft();pending.remove(i);r=R[i];inside_steps+=1;L.charge()
            S=multiply(B,L,(I[a.pred].S for a in r.body),guards[i])
            if I[r.head.pred].extend(S):
                for j in sorted(uses[r.head.pred]-pending):pending.add(j);todo.append(j)
        stats['inside_steps']=inside_steps;stats['inside_masks']=sum(len(x.S)for x in I)
        alive=[];empty=[];O=[Antichain(B,A)for _ in range(N)];queue=deque();queued=set()
        def feed(p,S):
            if I[p].S and O[p].extend(S) and p not in queued:queued.add(p);queue.append(p)
        for j in Q:
            q=C.queries[j];L.charge()
            if not multiply(B,L,(I[a.pred].S for a in q.body)):
                empty.append(j);continue
            alive.append(j)
            # Outer proof context with exactly one distinguished body
            # occurrence replaced by a hole. Other occurrences still
            # need inside proof supports, even same predicate alias.
            for k,a in enumerate(q.body):
                feed(a.pred,multiply(B,L,(I[b.pred].S for i,b in enumerate(q.body)if i!=k)))
        relevant=set();outside_steps=0
        while queue:
            p=queue.popleft();queued.remove(p);outside_steps+=1
            # Snapshot because recursion can extend its own context.
            X=O[p].freeze();L.charge()
            for i in sorted(byhead[p]):
                r=R[i];m=guards[i]
                # Force this actual rule's own guard and ALL children;
                # minimal inside masks need not have selected this rule
                # if another proof already makes the head productive.
                if multiply(B,L,(X,*(I[a.pred].S for a in r.body)),m):
                    if i not in relevant:A.add(1);relevant.add(i)
                for k,a in enumerate(r.body):
                    S=multiply(B,L,(X,*(I[b.pred].S for j,b in enumerate(r.body)if j!=k)),m)
                    feed(a.pred,S)
        P=tuple(sorted(p for p in W if O[p].S));J=tuple(sorted(relevant));K=tuple(i-C.base_n for i in J if i>=C.base_n)
        stats.update(outside_steps=outside_steps,outside_masks=sum(len(x.S)for x in O),
                     abstract_live_queries=len(alive),abstract_empty_queries=len(empty),
                     abstract_relevant_rules=len(J),abstract_relevant_optional=len(K),
                     abstract_relevant_writable=len(P),complete=True)
        return Screen(cap,tuple(alive),J,K,P,tuple(empty),tuple(physical_query_exclusions),True,stats)
    except (Refused,MemoryError,RecursionError):return fallback
    finally:A.close()


def reduce_menu(C,S,*,subset_code_monotone=False,constant_query_code_monotone=False):
    """Actual no-more-expensive source representative only under explicit
    owner full codec deletion premises. Remove unseen/unused optional
    definitions and constant-empty queries; mandatory physical base stays.
    If a query can never gain under the absolute physical cap, it may be
    omitted independently of semantic deletion. No change to arbitrary
    grammar or write support; static logical proof is only this menu.
    """
    if not S.complete:return C
    R=tuple(C.optional[i]for i in S.optional)if subset_code_monotone else C.optional
    bad=set(S.physical_query_exclusions)
    if constant_query_code_monotone:bad.update(S.empty_queries)
    Q=tuple(q for j,q in enumerate(C.queries)if j not in bad)
    return Compiler(C.P,R,Q,C.L,S.cap)

