"""Exact finite union of physically tied positive dynamic definitions.

Input-only Catalog supplies actual (storage predicate, Clause/Goal) cells.
Each is one binary global parameter, not a whole constructor alternative.
Shared closure once per storage posterior; positive guards preserve all
joint interactions. Missing selected goals are padded as empty responses
only inside the relaxation; no active decoded CP lacks requested goals.
Scope is the offered definition library, not arbitrary clause grammar.
"""
from collections import defaultdict
from types import SimpleNamespace
from fractions import Fraction as F
from dynamic_clause_memory import Constructor,Clause,Goal,Observer,context_storage
from dynamic_clause_family import (ZeroBudget,model_factory,all_refs,rewrite_constructor,
    span_compact,storage_compact,compiled_root,REFUSALS)
from dynamic_clause_acquire import clause_floor
from learned_span_operations import Operation,Expr
from latent_static_rule_fee import nonneutral_head_min
from latent_rule_provenance import Arena
from latent_rule_forest import partition_roots
from latent_fact_forest import pair_cells
from joint_write_family import Packet,Driver,Result
from joint_latent_parse import Refused as ParseRefused
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import DiagramLimit
from causal_native_package import u,blob

NAMED=(ParseRefused,Refused,Unresolved,DiagramLimit,RecursionError)


def expr_calls(e):
    if e.kind==6:yield e.args[0]
    for x in e.args:
        if isinstance(x,Expr):yield from expr_calls(x)


def expr_remap(e,J):
    A=tuple(expr_remap(x,J)if isinstance(x,Expr)else x for x in e.args)
    if e.kind==6:A=(J[A[0]],)+A[1:]
    return Expr(e.kind,A)


def sizeblob(n):
    return len(u(n))+n


class DefinitionFamily:
    """Independent reusable definition guards with shared actual storage.

    Base has no fixed constructors (fixed raw grammar/storage/SpanBank
    and mode are retained). Clause/Goal cells have no Match-dependent
    appended columns. Arbitrary positive recursion and observer arity
    are exact. If the certificate fails, no semantic dead-bit deletion
    or representation-monotone exact tariff is assumed.
    """
    def __init__(self,base,definitions,L,*,factory=model_factory):
        self.base=base;self.L=L;self.factory=factory;self.analysis=self;self.nr=0
        self.C=SimpleNamespace(B=ZeroBudget());self.defs=tuple(definitions)
        self.base_cons=tuple(base.constructors)+(base.static,);N=len(self.base_cons)
        if any(c.clauses or c.goals or c.matches for c in self.base_cons):
            raise ValueError('actual empty constructor cover')
        if len(set(self.defs))!=len(self.defs):raise ValueError('actual unique physical definition IDs')
        self.domains=(2,)*len(self.defs);self.fixed=base;local=[];D={};self.goal_ids=defaultdict(list)
        self.cost=[];self.ops=[]
        deps=[]
        for o in base.span.ops:
            S=set(expr_calls(o.expr))
            deps.append(frozenset(S).union(*(deps[i]for i in S)))
        for gi,(i,x) in enumerate(self.defs):
            if type(i)is not int or not 0<=i<N or not isinstance(x,(Clause,Goal)):
                raise ValueError('actual independent constructor definition')
            B=list(self.base_cons);B[i]=Constructor((x,),())if isinstance(x,Clause)else Constructor((),(x,))
            local.append((gi,(1,),self.make(tuple(B))))
            self.cost.append(clause_floor(x));O={r.argument for r in all_refs(B[i])if r.kind==3}
            self.ops.append(frozenset(O).union(*(deps[j]for j in O)))
            if isinstance(x,Goal):
                k=x.group;z=(x.mode,x.signature)
                if k in D and D[k]!=z:raise ParseRefused('observer types differ: separate finite union family')
                D[k]=z;self.goal_ids[k].append(gi)
        self.local=tuple(local);self.observers=tuple(Observer(g,m,s)for g,(m,s)in sorted(D.items()))
        self.group_ids=tuple(q.group for q in self.observers)
        # Specialized exact monotonic-price certificate, not a restriction
        # on generic semantic compilation. In this geometry the compact
        # storage subset is always the shortest existing storage layout,
        # both ports are required on every retained route, and retained
        # operation/route indices only decrease on deletion.
        P=base.P;R=tuple((j,t)for j,t,i in P.routes)
        cover=context_storage(P.G,R,captures=False,block=True,delimiter=True)
        self.monotone=(factory is model_factory and base.mode==1 and not base.span.routes
                       and cover.fact_wire()==P.fact_wire())
        if self.monotone:
            for i,x in self.defs:
                if i==N-1:continue
                cols={r.argument for r in all_refs(Constructor((x,),())if isinstance(x,Clause)else Constructor((),(x,)))
                      if r.kind in(0,1,4,5,6)}
                if cols!={0,1}:self.monotone=False;break
        self.routes=R
        self.classes_bytes=len(base.classes.wire())
    def make(self,A,P=None,span=None):
        M=self.base
        return self.factory(M,M.P if P is None else P,tuple(A[:-1]),M.span if span is None else span,M.classes,A[-1])
    def rows(self,R=None):
        if R is not None and tuple(R):raise ValueError('actual fixed storage law')
        return ()
    def assignment(self,options,mask=0):
        A=tuple(options)
        if mask!=0 or len(A)!=len(self.domains)or any(type(x)is not int or x not in(0,1)for x in A):
            raise ValueError('actual complete physical definition assignment')
        return A
    def split(self,A):return self.assignment(A),0
    def ids(self,Q):
        Q=tuple(Q)
        if tuple(sorted(set(Q)))!=Q or any(type(i)is not int or not 0<=i<len(self.observers)for i in Q):
            raise ValueError('actual ordered observer subset')
        return frozenset(self.group_ids[i]for i in Q)
    def selected(self,A,Q):
        G=self.ids(Q);return tuple(i for i,b in enumerate(A)if b and
            (not isinstance(self.defs[i][1],Goal)or self.defs[i][1].group in G))
    def valid(self,A,Q):
        G=self.ids(Q);return bool(G)and G<={self.defs[i][1].group for i in self.selected(A,Q)if isinstance(self.defs[i][1],Goal)}
    def constructors(self,I):
        C=[[]for _ in self.base_cons];Q=[[]for _ in self.base_cons]
        for j in sorted(I):
            i,x=self.defs[j];(C if isinstance(x,Clause)else Q)[i].append(x)
        return tuple(Constructor(tuple(c),tuple(q))for c,q in zip(C,Q))
    def materialize(self,options,mask,queries,rows=None):
        A=self.assignment(options,mask);self.rows(rows)
        return self.make(self.constructors(self.selected(A,queries)))
    def programs(self,options,mask,Q,rows=None,project_offer=False):
        M=self.materialize(options,mask,Q,rows)
        if self.monotone and project_offer:
            # Exact same-law index/route-removal representation. All
            # retained rows still need BOTH actual source descriptors.
            Z=span_compact(storage_compact(M,self.factory),self.factory)
            if len(Z.wire())!=self.body_size(self.selected(options,Q)):
                raise AssertionError('actual certified DCL body size differs from decoded compact layout')
            yield Z;return
        yield M
        if project_offer:
            A=span_compact(M,self.factory);B=storage_compact(M,self.factory);C=span_compact(B,self.factory);S={M.wire()}
            for X in(A,B,C):
                w=X.wire()
                if w not in S:S.add(w);yield X
    def direct_value(self,A,DB,context,max_output):
        Q=range(len(self.observers));M=self.materialize(A,0,Q);z=M.observe(DB,self.L,max_output,context)
        K={q.group:w for q,w in zip(M.queries,z)}
        return tuple(K.get(q.group,b'\0')for q in self.observers)
    def body_size(self,I):
        """Lower byte count of actual DCL1 body for every descendant
        containing these nonduplicated selected definitions. In the
        certified uniform context geometry it is EXACT shortest of
        the existing full/compact representation offers, including
        arbitrary shared nested op dependencies and ULEB index widths.
        Else use only mandatory explicit definition fields.
        """
        I=tuple(sorted(set(I)));C=self.constructors(I);A=tuple(i for i,c in enumerate(C[:-1])if c.clauses or c.goals)
        if not self.monotone:
            # DCL1 tag+mode(5), storage layout >=2, span blob >=1,
            # fixed classes blob, count, each nonempty constructor
            # ID+clause count+goal count, static two counts.
            return 11+sizeblob(self.classes_bytes)+3*len(A)+sum(self.cost[i]for i in I)
        O=sorted(frozenset().union(*(self.ops[i]for i in I)));J={j:i for i,j in enumerate(O)}
        b=0 if not O else 5+len(u(len(O)))+sum(len(Operation(self.base.span.ops[j].arity,
            expr_remap(self.base.span.ops[j].expr,J)).wire())for j in O)
        # Owner derived context layout dominates its RMP wrapper.
        p=1+len(u(len(A)))+sum(len(u(self.routes[i][0]))+len(u(self.routes[i][1]))for i in A)
        n=5+p+sizeblob(b)+sizeblob(self.classes_bytes)+len(u(len(A)))
        for k,i in enumerate(A):
            z=rewrite_constructor(C[i],lambda j:j,J)
            n+=len(u(k))+len(z.wire(self.base.P.sigs[i]))
        return n+len(rewrite_constructor(C[-1],lambda j:j,J).wire(()))
    def lower_size(self,A,Q):
        """Require at least one physical Goal of each requested group.
        For missing group, min cheapest remaining one-goal extension.
        Max over groups is safe (shared costs need not be additive).
        None means no complete active assignment in this branch.
        """
        I=self.selected(A,Q);G=self.ids(Q);n=self.body_size(I);k=len(A)
        done={self.defs[i][1].group for i in I if isinstance(self.defs[i][1],Goal)}
        for g in G-done:
            J=tuple(i for i in self.goal_ids[g]if i>=k)
            if not J:return None
            n=max(n,min(self.body_size(I+(i,))for i in J))
        return n
    def screen(self,query_sets,answers,physical,absolute_lower):
        """Precompile safe definition removal: each selected physical
        def must coexist with some affordable goal in a queried group.
        Only universal physical exclusions, never individual score.
        Returns original retained IDs and all actually feasible Q.
        """
        Q=tuple(tuple(q)for q in query_sets);keep=set();survive=[]
        for q in Q:
            G=self.ids(q);h=nonneutral_head_min(tuple(self.observers[i]for i in q),len(answers))
            if not G:continue
            root=self.lower_size((),q)
            if root is None or absolute_lower(root,h)>physical:continue
            survive.append(q)
            for i,(p,x) in enumerate(self.defs):
                self.L.charge()
                if isinstance(x,Goal)and x.group not in G:continue
                n=self.body_size((i,))
                for g in G-{x.group}if isinstance(x,Goal)else G:
                    n=max(n,min(self.body_size((i,j))for j in self.goal_ids[g]))
                if absolute_lower(n,h)<=physical:keep.add(i)
        return tuple(sorted(keep)),tuple(survive)


def union_direct_root(F0,pool,DB,context,max_output=None):
    def go(A):
        i=len(A);F0.L.charge()
        if i==len(F0.domains):return pool.leaf(F0.direct_value(A,DB,context,max_output))
        return pool.mk(i,(go(A+(0,)),go(A+(1,))))
    return go(())


def union_frame_packet(F0,pool,facts,context,source_token,W,records,*,complete_storage=False,
                       max_output=None,direct_fallback=True,closure_factory=None,ground_factory=None):
    """Caller-certified COMPLETE same immutable actual storage law.
    Compiled local positive closure is shared; if it refuses, exact
    direct finite assignment fallback with absent groups padded only
    in the training response chart. General resource refusal is partial.
    """
    if complete_storage is not True or source_token is None or pool.family is not F0:
        raise ValueError('actual complete bound storage posterior')
    A=Arena(F0.L);D={};stats=defaultdict(int);snap=pool.snapshot()
    try:
        for DB,(a,b) in facts:
            a,b=F(a),F(b)
            if not 0<=a<=b<=1:raise ValueError('actual storage mass interval')
            if not b:continue
            s=pool.snapshot()
            try:
                if ground_factory is None:
                    r,z=compiled_root(F0,pool,DB,context,W,records,max_output,closure_factory)
                else:
                    try:r,z=compiled_root(F0,pool,DB,context,W,records,max_output,closure_factory,ground_factory)
                    except NAMED:
                        pool.rollback(s)
                        r,z=compiled_root(F0,pool,DB,context,W,records,max_output,closure_factory)
                        stats['shared_ground_refusals']+=1
                stats['compiled_DBs']+=1
            except NAMED:
                pool.rollback(s)
                if not direct_fallback:raise
                r=union_direct_root(F0,pool,DB,context,max_output);z={};stats['direct_DBs']+=1
            for k,n in z.items():stats[k]+=n
            old=D.get(r);x=(a,b)if old is None else(old[0]+a,min(F(1),old[1]+b))
            n=3+pair_cells(x)if old is None else pair_cells(x)-pair_cells(old)
            if n>0:A.add(n)
            D[r]=x
            if n<0:A.drop(-n)
        if not D or not sum(a for a,b in D.values())<=1<=sum(b for a,b in D.values()):
            raise ValueError('actual complete normalized storage posterior')
        return Packet(F0,pool,source_token,(),tuple(sorted(D.items()))),dict(stats,complete=True)
    except NAMED:pool.rollback(snap);raise
    # MemoryError aborts whole chart; no assumption about incomplete
    # allocation rollback. Physical AS remains caller's hard limit.
    finally:A.close()


class UnionDriver(Driver):
    """Branch on shared definition bits, not all constructor unions.
    Actual free head bound over canonical residual equality classes.
    absolute_lower(model_full_DCL_bytes,min_nonempty_RMH1_bytes)
      -> rigorous absolute physical outer CP lower bytes, incl contextual
         tag omissions/length prefixes, dictionary/base and framing.
    Caller supplies actual decoded build/verify (Driver ABI).
    """
    def __init__(self,*args,absolute_lower,**kw):
        super().__init__(*args,**kw);self.absolute_lower=absolute_lower
        if not isinstance(self.F,DefinitionFamily)or self.required<0:
            raise ValueError('actual active definition union vs nonnegative incumbent threshold')
        self.stats['context_price_certificate']=int(self.F.monotone and self.project_offer)
    def fee(self,A,Q,h):
        n=self.F.lower_size(A,Q)
        if n is None:return None
        b=self.absolute_lower(n,h)
        if type(b)is not int or b<0:raise ValueError('actual physical wrapper lower byte count')
        return b,8*(b-self.old_bytes)*(1<<self.bits)
    def solve(self,query_sets,*,seed_masks=()):
        S=self.S;D=S.pool.D;F0=self.F;root=self.raw-self.global_fee;Q0=tuple(tuple(q)for q in query_sets)
        # Optional budget-pruned response diagrams are exact only in
        # their bound complete physical CP domain. Never silently use
        # them as an unrestricted source chart.
        scope=getattr(S.pool,'union_cost_scope',None)
        if scope is not None:scope.validate_driver(self,Q0)
        try:
            if not S.sealed or S.closed:raise ValueError('actual sealed response panel')
            root=self.free(S.roots,self.raw)-self.global_fee
            if root<=self.best:return Result(None,None,None,None,root,True,dict(global_excluded=True))
            for q in Q0:
                G=F0.ids(q)
                if not G:continue
                h=nonneutral_head_min(tuple(F0.observers[i]for i in q),len(self.answers))
                A0=Arena(S.L)
                try:
                    try:R=S.pool.project(S.roots,q);projected=True
                    except NAMED:R=tuple(S.roots);projected=False
                    K=partition_roots(R);A0.add(len(R)+len(K));U=self.free(R,self.raw)
                    # Input-born witness seeds only priority, not an upper.
                    # No need to reinstantiate any source graph.
                    for I in seed_masks:
                        I=frozenset(I)
                        if any(type(j)is not int or not 0<=j<len(F0.domains)for j in I):raise ValueError('actual seed definition IDs')
                        a=tuple(int(i in I)for i in range(len(F0.domains)))
                        if not F0.valid(a,q):continue
                        f=self.fee(a,q,h)
                        if f is None or self.physical is not None and f[0]>self.physical or U-f[1]<=self.best:continue
                        v=tuple(D.point(r,a)for r in R)
                        if not projected:v=tuple(tuple(z[j]for j in q)for z in v)
                        self.stats['seed_offers']+=1;self.fit(a,q,v,U)
                    def visit(a,V,K,U):
                        i=len(a);S.L.charge(1+len(V));self.stats['boxes']+=1
                        f=self.fee(a,q,h)
                        if f is None:self.stats['missing_goal']+=1;return
                        if self.physical is not None and f[0]>self.physical:
                            self.stats['physical_boxes']+=1;return
                        if U-f[1]<=self.best:self.record(U-f[1]);self.stats['box_exclusions']+=1;return
                        if i==len(F0.domains):
                            z=tuple(D.value[r]for r in V)
                            if not projected:z=tuple(tuple(x[j]for j in q)for x in z)
                            self.stats['structural_offers']+=1;self.fit(a,q,z,U);return
                        x=F0.defs[i][1];dead=all(D.top(r)>i for r in V)
                        omit=isinstance(x,Goal)and x.group not in G
                        # A dead bit may still be needed to instantiate the
                        # observer schema. If a selected goal already has
                        # that group, its deletion is feasible. Otherwise
                        # test BOTH possibilities even if values are empty.
                        group_needed=isinstance(x,Goal)and not any(b and isinstance(y,Goal)and y.group==x.group
                            for b,(p,y) in zip(a,F0.defs))
                        if omit or dead and F0.monotone and self.project_offer and not group_needed:
                            self.stats['dormant_deleted']+=1
                            # Unrequested goal can still occur in an unprojected
                            # whole-signature fallback; cofactor it as well.
                            Z=V if dead else tuple(D.at(r,i,0)for r in V)
                            K1=K if dead else partition_roots(Z)
                            H=U if K1==K else self.free(Z,U)
                            visit(a+(0,),Z,K1,H);return
                        for b in(0,1):
                            n=2*len(V)+len(a)+1;S.L.take(n)
                            try:
                                Z=tuple(D.at(r,i,b)for r in V);K1=partition_roots(Z)
                                H=U if K1==K else self.free(Z,U)
                                visit(a+(b,),Z,K1,H)
                            finally:S.L.release(n)
                    visit((),R,K,U)
                finally:A0.close()
        except REFUSALS:self.complete=False;self.remaining=True
        # Whole neutral CP is separate and is never better than nonnegative
        # required. Physical-only prunes have no finite active candidate
        # inside the declared CP cap. On refusal keep original global upper.
        h=root if self.remaining else min(root,self.closed if self.closed is not None else 0)
        if self.winner is not None:h=max(h,self.winner.paid[1])
        return Result(self.winner,self.assignment,self.queries,self.provisional,h,self.complete,dict(self.stats))

