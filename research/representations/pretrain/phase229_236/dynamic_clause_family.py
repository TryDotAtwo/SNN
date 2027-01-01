"""Exact linked dynamic clause constructor learning on fixed raw storage.

Actual source values become dynamic relation names/arguments, not a
predetermined ontology. Every constructor alternative is one globally
tied physical parameter. Instantiate actual owner GroundClause/Goal
once per local option, attach exact guards, positive least-fixed-point
closure and actual observer tuple union over their joint choice MDD.
No hidden answer enters the compiler. Full physical CP and decoded
source Replay remain authority. Changed storage law uses actual replay.
"""
from dataclasses import dataclass
from collections import defaultdict,deque
from fractions import Fraction as F
from itertools import product,combinations
from types import SimpleNamespace
from dynamic_clause_memory import (Model,Constructor,Clause,Goal,Atom,Term,Ref,Match,Observer,
                                    GroundClause,GroundGoal,Execution,refs)
from latent_relation_memory import Program,Pattern,Rule,Query,Sort,projection,join
from learned_span_operations import SpanBank,Operation,Expr,Route
from causal_native_package import u,blob
from joint_latent_parse import Refused as ParseRefused
from predictive_state_operations import Refused
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import Diagram,DiagramLimit
from latent_rule_provenance import Arena
from latent_rule_forest import PoolWork
from joint_write_family import Pool,Panel,Driver,Packet
from latent_fact_forest import pair_cells

REFUSALS=(ParseRefused,Refused,DiagramLimit,Unresolved,MemoryError,RecursionError)


@dataclass(frozen=True)
class Group:
    """Actual linked replacement of complete constructor bundles.
    Target n_storage denotes static constructor. Every source row of
    the same actual storage predicate sees one SAME selected option.
    """
    targets:tuple
    options:tuple
    def __post_init__(self):
        T=tuple(self.targets);O=tuple(tuple(x)for x in self.options)
        if not T or not O or len(set(T))!=len(T)or any(type(i)is not int or i<0 for i in T)or any(len(x)!=len(T)or any(not isinstance(c,Constructor)for c in x)for x in O)or len(set(O))!=len(O):
            raise ValueError('actual finite linked constructor options')
        object.__setattr__(self,'targets',T);object.__setattr__(self,'options',O)


class ZeroBudget:
    n=0;cap=0;all=0;cost=()
    def possible(self,m):return type(m)is int and m==0


def model_factory(base,P,C,span,classes,static):
    """Owner's actual declared canonical OR full latent semantic mode
    is part of model law, never inferred from a source packet."""
    return Model(base.G,P,C,span,classes,static,mode=base.mode)


def all_refs(C):
    for m in C.matches:yield from refs(m.key)
    for x in C.clauses+C.goals:yield from refs(x)


def rewrite_ref(r,column,op):
    k=r.kind;a=r.argument
    if k in(0,1,4,5):return Ref(k,column(a))
    if k==6:return Ref.completed(column(a),column(r.args[0].argument))
    if k==3:return Ref.call(op[a],*(rewrite_ref(x,column,op)for x in r.args))
    return r


def rewrite_constructor(C,column,op,groups=None):
    def r(x):return rewrite_ref(x,column,op)
    def a(x):return Atom(x.name_sort,r(x.name),tuple(Term(t.sort,t.value if type(t.value)is int else r(t.value))for t in x.args))
    Q=tuple(Goal(q.group,tuple(a(x)for x in q.body),q.project,q.mode)for q in C.goals if groups is None or q.group in groups)
    R=tuple(Clause(a(c.head),tuple(a(x)for x in c.body))for c in C.clauses)
    # A Match with unused output can still condition existence; never
    # delete it merely because appended value columns are not read.
    M=tuple(Match(r(m.key),m.fields,m.outputs)for m in C.matches)
    return Constructor(R,Q,M if R or Q else ())


def span_compact(M,factory=model_factory):
    """Exact dead operation removal from actual pure span bank.
    Keep all transform routes and nested earlier-operation calls.
    """
    S=M.span;live={r.op for r in S.routes}
    for C in M.constructors+(M.static,):
        live.update(r.argument for r in all_refs(C)if r.kind==3)
    def calls(e):
        if e.kind==6:yield e.args[0]
        for x in e.args:
            if isinstance(x,Expr):yield from calls(x)
    Q=list(live)
    while Q:
        i=Q.pop()
        for j in calls(S.ops[i].expr):
            if j not in live:live.add(j);Q.append(j)
    I=tuple(sorted(live));J={i:j for j,i in enumerate(I)}
    if len(I)==len(S.ops):return M
    def expr(e):
        A=tuple(expr(x)if isinstance(x,Expr)else x for x in e.args)
        if e.kind==6:A=(J[A[0]],)+A[1:]
        return Expr(e.kind,A)
    B=SpanBank(M.G,tuple(Operation(S.ops[i].arity,expr(S.ops[i].expr))for i in I),
               tuple(Route(r.kind,r.key,J[r.op])for r in S.routes))
    C=tuple(rewrite_constructor(c,lambda i:i,J)for c in M.constructors)
    return factory(M,M.P,C,B,M.classes,rewrite_constructor(M.static,lambda i:i,J))


def storage_compact(M,factory=model_factory):
    """Owner exact positive observable column projection of cover
    storage. Constructors are pure functions of used row columns;
    collisions of dropped columns produce identical clause/goal sets.
    Match expansion still exact all compatible occurrences.
    """
    P=M.P
    if any(w.mode for c in P.choices for E in c.effects for w in E):return M
    Q=[]
    for i,(C,S)in enumerate(zip(M.constructors,P.sigs)):
        if not(C.clauses or C.goals):continue
        n=len(S);V=set()
        for r in all_refs(C):
            if r.kind in(0,1,4,5,6)and r.argument<n:V.add(r.argument)
        # Distinct projected tuple query retains exactly used columns;
        # zero used columns still retains predicate existence.
        Q.append(Query((Pattern(i,tuple(range(n))),),tuple(sorted(V)),2))
    A=Program(P.G,P.sigs,P.choices,P.routes,(),tuple(Q));Z,receipt=projection(A)
    I=receipt['predicates'];cols=receipt['columns'];C=[];op={i:i for i in range(len(M.span.ops))}
    for i in I:
        n=len(P.sigs[i]);K={p:j for j,p in enumerate(cols[i])};m=len(K)
        def column(p):
            if p<n:return K[p]
            return m+p-n # same ordered Match-appended coordinates
        C.append(rewrite_constructor(M.constructors[i],column,op))
    B=Program(Z.G,Z.sigs,Z.choices,Z.routes,(),())
    return factory(M,B,tuple(C),M.span,M.classes,M.static)


class Family:
    """Actual common storage law and fixed SpanBank operations.
    Constructor choices may use different operations/ports, with
    explicit same observer group/type schema across complete assignments.
    Synthetic training guard code is not serialized.
    """
    def __init__(self,base,groups,L,*,factory=model_factory):
        self.base=base;self.L=L;self.groups=tuple(groups);self.factory=factory;self.analysis=self;self.nr=0
        self.C=SimpleNamespace(B=ZeroBudget());self.domains=tuple(len(g.options)for g in self.groups)
        self.base_cons=tuple(base.constructors)+(base.static,);N=len(self.base_cons);seen=set();D={};guaranteed=set()
        for g in self.groups:
            if not isinstance(g,Group)or any(i>=N or i in seen for i in g.targets):raise ValueError('actual disjoint physical constructor cells')
            seen.update(g.targets)
        def schema(A):
            E=set()
            for C in A:
                for q in C.goals:
                    k=q.group;z=(q.mode,q.signature)
                    if k in D and D[k]!=z:raise ParseRefused('structural options change observer type; separate exact family')
                    D[k]=z;E.add(k)
            return E
        fixed=tuple(C if i not in seen else Constructor()for i,C in enumerate(self.base_cons))
        guaranteed.update(schema(fixed))
        self.fixed=self.make(fixed)
        V=[];local=[]
        for gi,g in enumerate(self.groups):
            A=[];Q=None
            for v in g.options:
                B=[Constructor()for _ in self.base_cons]
                for i,C in zip(g.targets,v):B[i]=C
                H=schema(B);Q=H if Q is None else Q&H
                A.append(self.make(tuple(B)))
            guaranteed.update(Q);V.append(tuple(A))
            J=defaultdict(list)
            for j,v in enumerate(g.options):
                for i,c in zip(g.targets,v):
                    if c.clauses or c.goals:J[i,c].append(j)
            for (i,c),H in J.items():
                b=[Constructor()for _ in self.base_cons];b[i]=c;local.append((gi,tuple(H),self.make(tuple(b))))
        # Same full observation schema required. Query subset selection
        # remains a separate actual code operation; moving a goal to a
        # different linked constructor within a group is allowed.
        if guaranteed!=set(D):raise ParseRefused('observer group absence depends on structural assignment; separate exact family')
        self.variant=tuple(V);self.local=tuple(local);self.observers=tuple(Observer(g,m,s)for g,(m,s)in sorted(D.items()))
        self.group_ids=tuple(q.group for q in self.observers)
    def make(self,A,P=None,span=None):
        M=self.base
        return self.factory(M,M.P if P is None else P,tuple(A[:-1]),M.span if span is None else span,M.classes,A[-1])
    def rows(self,R=None):
        if R is not None and tuple(R):raise ValueError('fixed actual storage law')
        return ()
    def assignment(self,options,mask=0):
        A=tuple(options)
        if mask!=0 or len(A)!=len(self.domains)or any(type(x)is not int or not 0<=x<d for x,d in zip(A,self.domains)):
            raise ValueError('actual coherent constructor assignment')
        return A
    def split(self,A):return self.assignment(A),0
    def materialize(self,options,mask,queries,rows=None):
        A=self.assignment(options,mask);self.rows(rows);Q=frozenset(self.group_ids[i]for i in queries);C=list(self.base_cons)
        for g,j in zip(self.groups,A):
            for i,x in zip(g.targets,g.options[j]):C[i]=x
        op={i:i for i in range(len(self.base.span.ops))}
        return self.make(tuple(rewrite_constructor(c,lambda i:i,op,Q)for c in C))
    def programs(self,options,mask,Q,rows=None,project_offer=False):
        M=self.materialize(options,mask,Q,rows);yield M
        if project_offer:
            # Offer actual full and exact compact representations; caller
            # prices entire outer checkpoint including shared old answer.
            A=span_compact(M,self.factory);B=storage_compact(M,self.factory);C=span_compact(B,self.factory);seen={M.wire()}
            for X in(A,B,C):
                w=X.wire()
                if w not in seen:seen.add(w);yield X


class Boolean:
    """Local canonical multi-valued Boolean diagram; actual physical
    variable choice domain, no independent per-use effects."""
    def __init__(self,F,W,records):
        self.L=F.L;self.A=Arena(self.L);self.memo={};self.D=Diagram({i:tuple(range(n))for i,n in enumerate(F.domains)},PoolWork(self.L,W),records)
        try:
            self.A.add(self.D.records);self.zero=self.D.leaf(False);self.one=self.D.leaf(True);self.A.add(6)
        except BaseException:self.close();raise
    def close(self):
        self.memo.clear();self.D=None;self.A.close()
    def mk(self,v,ch):
        D=self.D;ch=tuple(ch)
        if len(set(ch))==1:return ch[0]
        q=D.unique.get((v,ch))
        if q is not None:return q
        self.A.add(2+len(ch));return D.mk(v,ch)
    def guard(self,v,j):return self.mk(v,tuple(self.one if k==j else self.zero for k in range(len(self.D.options[v]))))
    def op(self,t,a,b):
        self.L.charge()
        zero=self.zero;one=self.one;D=self.D
        if a==b:return a
        if not t:
            if a==zero or b==zero:return zero
            if a==one:return b
            if b==one:return a
        else:
            if a==one or b==one:return one
            if a==zero:return b
            if b==zero:return a
        K=(t,min(a,b),max(a,b));q=self.memo.get(K)
        if q is not None:return q
        v=min(D.top(a),D.top(b));z=self.mk(v,tuple(self.op(t,D.at(a,v,j),D.at(b,v,j))for j in range(len(D.options[v]))))
        self.A.add(4);self.memo[K]=z;return z
    def meet(self,X):
        z=self.one
        for x in X:
            z=self.op(0,z,x)
            if z==self.zero:break
        return z


def compiled_root(F,pool,DB,context,W,records,max_output=None,closure_factory=None,ground_factory=None):
    """All actual dynamic clause/goal options instantiated independently
    of targets, guarded by one shared physical variable. Potential
    dynamic names are actual resolved source bytes. No predicate-name
    dictionary learned from answers or independent cooccurrence law."""
    L=F.L;B=Boolean(F,W,records);A=Arena(L);C={};Q={};held=0;gs={}
    try:
        def add(M,g):
            X,Y,n=M.instantiate(DB,L,max_output,context)
            try:
                for D,U in ((C,X),(Q,Y)):
                    for x in U:
                        if x not in D:A.add(x.cells+2)
                        D[x]=B.op(1,D.get(x,B.zero),g)
            finally:L.release(n)
        if ground_factory is None:
            add(F.fixed,B.one)
            for i,J,M in F.local:
                g=B.zero
                for j in J:g=B.op(1,g,B.guard(i,j))
                add(M,g)
        else:C,Q,gs=ground_factory(F,DB,context,max_output,B,A)
        if closure_factory is not None:
            snap=pool.snapshot()
            try:
                z=closure_factory(F,pool,C,Q,B)
                if z is not None:
                    root,receipt=z;pool.D.valid(root);return root,dict(gs,**receipt)
                pool.rollback(snap)
            except (ParseRefused,Refused,DiagramLimit,Unresolved,RecursionError):
                pool.rollback(snap)
            # Named refusal: actual same C/Q and local Boolean guards
            # remain valid. Work is NOT refunded. MemoryError aborts.
        K={a.key for c in C for a in(c.head,)+c.body};K.update(a.key for q in Q for a in q.body)
        I={k:i for i,k in enumerate(sorted(K))};A.add(sum(3+len(k[1])+len(k[2])for k in I))
        def atom(a):return Pattern(I[a.key],a.args)
        D=[{}for _ in I];R=[];uses=defaultdict(set)
        for c,g in C.items():
            h=atom(c.head)
            if not c.body:
                if any(type(x)is not bytes for x in h.args):raise AssertionError('actual ground fact')
                if h.args not in D[h.pred]:A.add(2+len(h.args)+sum(map(len,h.args)))
                D[h.pred][h.args]=B.op(1,D[h.pred].get(h.args,B.zero),g)
            else:
                r=Rule(h,tuple(map(atom,c.body)));j=len(R);R.append((r,g));A.add(3+len(r.body))
                for p in {x.pred for x in r.body}:A.add(1);uses[p].add(j)
        todo=deque(range(len(R)));pending=set(todo);A.add(2*len(R))
        from latent_relation_memory import value_tuple
        while todo:
            j=todo.popleft();pending.remove(j);r,g=R[j];p=r.head.pred;M={};H=Arena(L)
            try:
                for E in join(D,r.body,L):
                    x=value_tuple(r.head,E);z=B.meet((g,*(D[a.pred][value_tuple(a,E)]for a in r.body)))
                    if z==B.zero:continue
                    old=M.get(x,D[p].get(x,B.zero));v=B.op(1,old,z)
                    if v==old:continue
                    if x not in M:H.add(2+len(x)+sum(map(len,x)))
                    M[x]=v
                if M:
                    for x,v in M.items():
                        if x not in D[p]:A.add(2+len(x)+sum(map(len,x)))
                        D[p][x]=v
                    for j in sorted(uses[p]-pending):pending.add(j);todo.append(j)
            finally:H.close()
        O={q.group:q for q in F.observers};T={g:{}for g in O}
        for q,g in Q.items():
            r=tuple(map(atom,q.body));o=O[q.group];V=T[q.group]
            for E in join(D,r,L):
                x=tuple(E[i]for i in q.project)if o.mode else ()
                z=B.meet((g,*(D[a.pred][value_tuple(a,E)]for a in r)))
                if z==B.zero:continue
                if x not in V:A.add(2+len(x)+sum(map(len,x)))
                V[x]=B.op(1,V.get(x,B.zero),z)
        K=[];roots=[]
        for q in F.observers:
            V=T[q.group]
            if not q.mode and ()not in V:V[()]=B.zero
            x=tuple(sorted(V));A.add(2*len(x));K.append(x);roots.extend(V[k]for k in x)
        # Transfer exact complete observer VALUE function into shared
        # global canonical MDD, not Boolean intermediate tree identity.
        H={};D0=B.D
        def go(X):
            if X in H:return H[X]
            v=min((D0.top(r)for r in X),default=len(F.domains))
            if v==len(F.domains):
                i=0;S=[]
                for q,V in zip(F.observers,K):
                    if not q.mode:S.append(bytes((int(D0.value[X[i]]),)));i+=1;continue
                    A0=[k for k,r in zip(V,X[i:i+len(V)])if D0.value[r]];i+=len(V)
                    S.append(u(len(A0))if q.mode==1 else u(len(A0))+b''.join(b''.join(blob(x)for x in k)for k in A0))
                z=pool.leaf(tuple(S))
            else:z=pool.mk(v,tuple(go(tuple(D0.at(r,v,j)for r in X))for j in range(F.domains[v])))
            A.add(2+len(X));H[X]=z;return z
        root=go(tuple(roots));return root,dict(gs,ground_clauses=len(C),ground_goals=len(Q),derived_atoms=sum(map(len,D)),boolean_nodes=len(B.D.A))
    finally:A.close();B.close()


def direct_root(F,pool,DB,context,max_output=None):
    """General exact finite assignment fallback on SAME complete DB.
    Direct owner dynamic semantics, no inferred unsupported output."""
    L=F.L
    def go(A):
        i=len(A);L.charge()
        if i==len(F.domains):
            M=F.materialize(A,0,range(len(F.observers)));return pool.leaf(M.observe(DB,L,max_output,context))
        return pool.mk(i,tuple(go(A+(j,))for j in range(F.domains[i])))
    return go(())


def frame_packet(F,pool,facts,context,source_token,W,records,*,max_output=None,direct_fallback=True,complete_storage=False,closure_factory=None):
    """Exact complete actual storage posterior (point canonical only if
    the CP explicitly has that law; otherwise true full latent masses).
    One family response root per DB, same actual source context."""
    if complete_storage is not True or source_token is None:raise ValueError('actual owner complete same-model storage posterior required')
    L=F.L;A=Arena(L);D={};stats=defaultdict(int);snap=pool.snapshot()
    try:
        for DB,(lo,hi)in facts:
            a,b=F0(lo),F0(hi)
            if not 0<=a<=b<=1:raise ValueError('actual complete directed storage posterior')
            if not b:continue
            s=pool.snapshot()
            try:r,z=compiled_root(F,pool,DB,context,W,records,max_output,closure_factory);stats['compiled_DBs']+=1
            except (ParseRefused,Refused,DiagramLimit,Unresolved,RecursionError):
                pool.rollback(s)
                if not direct_fallback:raise
                r=direct_root(F,pool,DB,context,max_output);z={};stats['direct_DBs']+=1
            for k,n in z.items():stats[k]+=n
            old=D.get(r);x=(a,b)if old is None else(old[0]+a,min(F0(1),old[1]+b))
            n=3+pair_cells(x)if old is None else pair_cells(x)-pair_cells(old)
            if n>0:A.add(n)
            D[r]=x
            if n<0:A.drop(-n)
        if not D or not sum(a for a,b in D.values())<=1<=sum(b for a,b in D.values()):
            raise ValueError('actual complete normalized storage posterior')
        return Packet(F,pool,source_token,(),tuple(sorted(D.items()))),dict(stats,complete=True)
    except (ParseRefused,Refused,DiagramLimit,Unresolved,RecursionError):pool.rollback(snap);raise
    # MemoryError can interrupt pool mutation; caller discards chart,
    # never assumes a partially allocated rollback is complete.
    finally:A.close()

# Distinct alias for exact arithmetic in functions using F as Family.
F0=F

