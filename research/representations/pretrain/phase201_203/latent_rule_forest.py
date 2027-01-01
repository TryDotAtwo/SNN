"""Exact correlated insert-only parse-forest rule/query contraction. Source-only; directed positive arithmetic; actual rule identity and proper full CP acceptance. No independence, generic speed, or all-grammar claim."""
from dataclasses import dataclass
from collections import defaultdict, deque, Counter
from fractions import Fraction as F
from latent_relation_ground import BDD
from latent_relation_observation import Preparation
from latent_relation_memory import Program,projection,join,value_tuple,query_value,close_relations
from latent_rule_provenance import Compiler,Observation,Arena,ids,query_bytes,fact_cells
from latent_relational_joint_fit import Driver,StructuralResult
from latent_relation_head_fit import Panel as HeadPanel
from joint_latent_parse import Refused as ParseRefused,Arithmetic
from latent_fact_forest import pair_cells,fact_cells as db_cells
from decimal import Decimal
from predictive_state_operations import Refused,ticks
from semantic_shared_renewal_io import Unresolved
from weak_answer_witness import Diagram,DiagramLimit
from causal_native_package import u,blob

REFUSALS=(ParseRefused,Refused,DiagramLimit,Unresolved,MemoryError,RecursionError)


class PoolWork:
    def __init__(self,L,W):self.L=L;self.W=W
    def charge(self,n=1,records=0,kind='forest rule response'):
        self.L.charge(n)
        if self.W is not None:self.W.charge(n,records,kind)


class RulePool:
    """Shared actual rule-response MDD; leaf signatures exact bytes. Named cells, hard AS external."""
    def __init__(self,C,W,records):
        self.C=C;self.L=C.L;self.W=PoolWork(self.L,W);self.A=Arena(self.L);self.D=None
        try:
            self.D=Diagram({i:(0,1)for i in range(C.B.n)},self.W,records)
            self.A.add(self.D.records)
        except BaseException:self.close();raise
    def close(self):
        self.D=None;self.A.close()
    def leaf(self,x):
        D=self.D;q=D.term.get(x)
        if q is not None:return q
        self.A.add(3+len(x)+sum(map(len,x)))
        return D.leaf(x)
    def mk(self,v,a,b):
        D=self.D
        if a==b:return a
        q=D.unique.get((v,(a,b)))
        if q is not None:return q
        self.A.add(4);return D.mk(v,(a,b))
    def snapshot(self):return len(self.D.A),self.D.records,self.A.n
    def rollback(self,s):
        n,records,cells=s;D=self.D
        for r in range(n,len(D.A)):
            b=D.A[r]
            if b is None:del D.term[D.value.pop(r)]
            else:del D.unique[(b.v,b.ch)]
        del D.A[n:];D.records=records;self.A.drop(self.A.n-cells)
    def point(self,r,m):
        D=self.D
        while D.A[r]is not None:
            self.L.charge();b=D.A[r];r=b.ch[(m>>b.v)&1]
        return D.value[r]
    def project(self,r,Q,memo,A):
        """Preserve exact joint selected observer function, not marginal
        coordinate probabilities. Optional bounded canonical projection."""
        if r in memo:return memo[r]
        D=self.D;b=D.A[r]
        if b is None:z=self.leaf(tuple(D.value[r][i]for i in Q))
        else:z=self.mk(b.v,self.project(b.ch[0],Q,memo,A),self.project(b.ch[1],Q,memo,A))
        D.check(2*len(memo)+2);A.add(2);memo[r]=z;return z


@dataclass(frozen=True)
class LogicalView:
    """Training quotient retains original physical rule bits, not priced CP."""
    actual:object
    P:object
    R:tuple
    rule_masks:tuple
    queries:tuple
    B:object
    L:object


def logical_view(C):
    """Owner observable column projection across all rules/queries; preserve original bit guards. Actual CP still built from C."""
    P=C.P
    if any(w.mode for c in P.choices for E in c.effects for w in E):
        raise ParseRefused('observable union quotient requires actual positive insert-only writes')
    A=Program(P.G,P.sigs,P.choices,P.routes,C.R,C.queries)
    Z,receipt=projection(A);active=frozenset(receipt['predicates'])
    keep=tuple(i for i,r in enumerate(C.R)if r.head.pred in active)
    if len(Z.rules)!=len(keep):raise AssertionError('actual projected physical rule identity geometry')
    masks=tuple(C.rule_masks[i]for i in keep)
    # All projected rule definitions retain actual old ordering/guard.
    # Same syntax after projection is NOT one physical parameter.
    V=LogicalView(C,Z,Z.rules,masks,Z.queries,C.B,C.L)
    if Z.fact_wire()==P.fact_wire():
        return C,dict(receipt,used=False)
    return V,dict(receipt,used=True,physical_rule_cells=len(masks))


class Lineage:
    """Least fixed point over exact actual union-of-possible-fact support.
    Every fact variable represents membership of ONE actual nominal tuple.
    Every optional rule variable is its actual shared physical ID.
    No union-support co-occurrence assumption: the subsequent forest
    contraction evaluates the Boolean circuit on actual correlated paths.
    """
    def __init__(self,C,F0,B,mask=None,queries=None,*,inventory=None,paid_support=False):
        self.C=C;self.F=F0;self.B=B;self.dd=Z=BDD(B);self.mask=mask
        if mask is not None and not C.B.possible(mask):raise ValueError('actual finite paid mask')
        self.qids=tuple(range(len(C.queries)))if queries is None else tuple(queries)
        self.queries=tuple(C.queries[j]for j in self.qids)
        active=tuple((i,r,m)for i,(r,m)in enumerate(zip(C.R,C.rule_masks))
                     if C.B.possible(m)and(mask is None or not m or (m&mask)==m))
        need={a.pred for q in self.queries for a in q.body}
        while True:
            k=len(need);B.charge(len(active))
            for i,r,m in active:
                if r.head.pred in need:need.update(a.pred for a in r.body)
            if len(need)==k:break
        active=tuple((i,r,m)for i,r,m in active if r.head.pred in need);self.need=frozenset(need)
        # Inventory from immutable actual terminal-reachable transactions,
        # OR owner-certified input-only sufficient potential ground support
        # before replay. The latter can include impossible cooccurrences,
        # not omit any fact capable of affecting the declared observer.
        if inventory is None:
            if F0 is None:raise ValueError('actual finite certified potential ground support required')
            U=F0.inventory(arithmetic(F0,C.L))
        else:U=tuple(inventory)
        if len(U)>len(C.P.sigs):raise ValueError('actual complete nominal fact extent')
        # Binding owner certifies any appended signatures are intensional
        # only, initially empty, with identical actual write semantics.
        U=tuple(U)+(frozenset(),)*(len(C.P.sigs)-len(U))
        self.atom_ids={};D=[{}for _ in U]
        B.take(len(U)+len(active)+len(need));n0=len(U)+sum(fact_cells(x)for X in U for x in X);B.take(n0)
        try:
            for p,X in enumerate(U):
                if p not in need:continue
                for x in sorted(X):
                    if len(x)!=len(C.P.sigs[p]):raise ValueError('actual typed fact arity')
                    B.take(fact_cells(x)+3);j=len(self.atom_ids)
                    self.atom_ids[p,x]=j;D[p][x]=Z.var(j)
        finally:
            del U;B.release(n0)
        self.n=len(self.atom_ids);screen=None;self.paid_support={}
        if paid_support and mask is None and C.B.cap is not None and C.B.cap<sum(C.B.cost):
            from latent_lineage_budget import Feasible
            screen=Feasible(Z,self.n,C.B,B)
        def guard(m):return 1 if not m or mask is not None else Z.var(self.n+m.bit_length()-1)
        uses=defaultdict(set)
        for k,(_,r,m)in enumerate(active):
            for a in r.body:B.take(1);uses[a.pred].add(k)
        todo=deque(range(len(active)));queued=set(todo);B.take(2*len(active))
        # Stage each actual grounded rule change before committing; owner
        # join may iterate the SAME relation being recursively extended.
        while todo:
            k=todo.popleft();queued.remove(k);i,r,m=active[k];p=r.head.pred;g=guard(m);new={};held=0
            try:
                for E in join(D,r.body,B):
                    x=value_tuple(r.head,E)
                    terms=(g,*(D[a.pred][value_tuple(a,E)]for a in r.body))
                    if screen is not None and not screen.possible(terms):continue
                    f=Z.conjunction(terms)
                    if not f:continue
                    old=new.get(x,D[p].get(x,0));v=Z.op(1,old,f)
                    if v==old:continue
                    if x not in new:
                        c=fact_cells(x)+1;B.take(c);held+=c
                    new[x]=v
                if new:
                    for x,v in new.items():
                        if x not in D[p]:B.take(fact_cells(x)+1)
                        D[p][x]=v
                    for j in sorted(uses[p]-queued):todo.append(j);queued.add(j)
            finally:B.release(held)
        keys=[];roots=[]
        for q in self.queries:
            X={}
            for E in join(D,q.body,B):
                x=tuple(E[i]for i in q.project)if q.mode else ()
                terms=tuple(D[a.pred][value_tuple(a,E)]for a in q.body)
                if screen is not None and not screen.possible(terms):continue
                v=Z.conjunction(terms)
                if x not in X:B.take(fact_cells(x)+1)
                X[x]=Z.op(1,X.get(x,0),v)
            if not q.mode and ()not in X:X[()]=0;B.take(2)
            K=tuple(sorted(X));B.take(2*len(K));keys.append(K);roots.extend(X[x]for x in K)
        if screen is not None:
            self.paid_support=dict(calls=screen.calls,hits=screen.hits,omitted=screen.omitted,refused=screen.refused);screen.close()
        self.keys=tuple(keys);self.roots=tuple(roots);Z.drop_apply_cache()
        # Only actual essential input variables can matter. Do not retain
        # per-forest-node full support bitsets without actual named cap.
        self.essential=frozenset(v for v in Z.support(self.roots)if v<self.n);B.take(len(self.essential))
        self.delta_memo={};self.absent=None
    @classmethod
    def from_inventory(cls,C,inventory,B,mask=None,queries=None,paid_support=False):
        """Owner-certified finite possible input atom universe (or sufficient
        relevant subset) for this actual input, all declared rules/queries.
        No parse/answer data passed to rule compiler; unknown support REFUSES
        the owner certificate, not silently treated empty.
        """
        return cls(C,None,B,mask,queries,inventory=inventory,paid_support=paid_support)
    def ids_for_delta(self,delta,strict=False):
        """Actual completed insert transaction to relevant ground IDs.
        strict=True checks all actual rows in backward-relevant predicates
        are within the declared full input support. If the owner instead
        certified a smaller sufficient potential support, omitted rows
        proven irrelevant to the entire menu may be ignored.
        """
        B=self.B;A=set();held=0
        try:
            if len(delta)!=len(self.C.P.sigs):raise ValueError('actual complete inserted typed schema')
            for p,R in enumerate(delta):
                for x in R:
                    B.charge(1+len(x));v=self.atom_ids.get((p,x))
                    if strict and p in self.need and v is None:raise ParseRefused('actual insert outside certified full input inventory')
                    if v in self.essential and v not in A:B.take(1);held+=1;A.add(v)
            return frozenset(A)
        finally:B.release(held)
    def delta(self,i):
        if i in self.delta_memo:return self.delta_memo[i]
        A=self.ids_for_delta(self.F.deltas[i]);self.B.take(2+len(A));self.delta_memo[i]=A;return A
    def support_masks(self):
        """Optional exact possible-fact bitsets per actual forest node.
        All remaining fact variables outside a node's support can be set
        FALSE. Always safe to omit this optimization and keep residuals.
        """
        B=self.B;word=1+(self.n+63)//64
        # Dense cap only a resource route offer. Use actual reachable nodes.
        n=len(self.F.active)*(word+2)
        B.admit(len(self.F.active),n);B.take(n)
        X={}
        try:
            for q in self.F.active:
                t,a,b=self.F.nodes[q];B.charge(word)
                if t==0:X[q]=0
                elif t==1:X[q]=X[a]
                elif t==2:X[q]=X[a]|X[b]
                elif t==3:
                    m=X[a]
                    for v in self.delta(b):m|=1<<v
                    X[q]=m
                else:raise ValueError('actual forest opcode')
            self.absent=X
        except BaseException:B.release(n);raise
    def restrict(self,R,present=(),possible=None):
        """Exact Boolean cofactor: present true; other input variables
        outside actual possible support false, rule variables untouched.
        Interval masses play NO role in logical identity/simplification.
        """
        D=self.dd;B=self.B;H={};held=0
        def go(r):
            nonlocal held
            B.charge()
            if r<2:return r
            a=D.nodes[r];v,l,h=a
            if v>=self.n:return r
            if r in H:return H[r]
            if v in present:z=go(h)
            elif possible is not None and not (possible>>v)&1:z=go(l)
            else:z=D.make(v,go(l),go(h))
            B.take(2);held+=2;H[r]=z;return z
        try:return tuple(go(r)for r in R)
        finally:B.release(held)
    def terminal(self,R):
        i=0;S=[]
        for q,K in zip(self.queries,self.keys):
            if not q.mode:S.append(bytes((R[i],)));i+=1;continue
            X=[k for k,f in zip(K,R[i:i+len(K)])if f];i+=len(K)
            S.append(u(len(X))if q.mode==1 else u(len(X))+b''.join(b''.join(blob(x)for x in k)for k in X))
        if i!=len(R):raise AssertionError('actual query indicator geometry')
        return tuple(S)
    def rule_only(self,R):
        return all(r<2 or self.dd.nodes[r][0]>=self.n for r in R)
    def response(self,R,pool):
        """Convert exact residual rule-only Boolean functions to global
        canonical observable value MDD. Count/tuple identities can merge
        more than raw ground membership vectors."""
        B=self.B;D=self.dd;H={};held=0
        def go(X):
            nonlocal held
            if X in H:return H[X]
            v=min((D.nodes[r][0]for r in X if r>=2),default=None)
            B.charge(1+len(X))
            if v is None:z=pool.leaf(self.terminal(X))
            else:
                if v<self.n:raise ValueError('actual rule-only terminal residual')
                Y=tuple(D.nodes[r][1]if r>=2 and D.nodes[r][0]==v else r for r in X)
                Z=tuple(D.nodes[r][2]if r>=2 and D.nodes[r][0]==v else r for r in X)
                z=pool.mk(v-self.n,go(Y),go(Z))
            n=2+len(X);B.take(n);held+=n;H[X]=z;return z
        try:return go(tuple(R))
        finally:B.release(held)


class Recipe:
    """Same-topology source residual recipe, reusable on actual marked positive-support row views; original forest/pool lifetime required."""
    def __init__(self,F0,pool,E,root,L):
        self.owner=F0;self.pool=pool;self.nodes=F0.nodes;self.token=F0.source_token
        self.L=L;self.A=Arena(L);self.E=tuple(E);self.root=root;self.closed=False
        self.A.add(5*len(self.E)+4)
    def close(self):
        if not self.closed:self.closed=True;self.E=();self.nodes=None;self.owner=None;self.pool=None;self.A.close()
    def evaluate(self,F0,work=None,cells=None):
        if self.closed or self.pool.D is None or F0.nodes is not self.nodes or F0.source_token is not self.token or F0.root!=self.owner.root:
            raise ValueError('actual same marked forest topology/source and response pool')
        self.owner._check();F0._check()
        if F0 is not self.owner:
            from marked_latent_fact_forest import View,row_binding
            if not isinstance(F0,View)or row_binding(F0.program)!=row_binding(self.owner.program):
                raise ValueError('actual decoded positive-support physical row view required')
        B=prep(self.L,work,cells);A=arithmetic(F0,self.L);borrowed=0
        try:
            if A.L is not F0.A.L:A.L.take(F0.cells);borrowed=F0.cells
            return evaluate_geometry(F0,A,B,self.E,self.root)
        finally:
            B.close()
            if borrowed:A.L.release(borrowed)


def evaluate_geometry(F0,A,B,E,root):
    """Positive last-use contraction with real physical SCALE weights.
    Numeric mass cache trusted ONLY for exact frozen owner law.
    Reweighted marked views recompute necessary actual subtree masses
    once using critic's verified positive topological pass.
    """
    from latent_fact_forest import Forest
    current=type(F0)is Forest or getattr(F0,'mass_cache_current',False);M0=None
    if not current:
        from marked_latent_fact_forest import subtree_masses
        M0=subtree_masses(F0,A)
    refs=Counter();V={};payload=0;scratch=0
    def admit(n):
        nonlocal scratch
        B.take(n);scratch+=n
    def accumulate(M,r,x):
        nonlocal payload
        if not x[1]:return
        old=M.get(r);y=x if old is None else A.add(old,x)
        n=2+pair_cells(y)if old is None else pair_cells(y)-pair_cells(old)
        if n>0:B.take(n);payload+=n
        M[r]=y
        if n<0:B.release(-n);payload+=n
    def release(Y):
        nonlocal payload
        Y[2]-=1
        if not Y[2]:B.release(Y[1]);payload-=Y[1];Y[0].clear()
    try:
        admit(4*len(E))
        for q,t,a,b in E:
            if t in(1,3):refs[a]+=1
            elif t==2:refs[a]+=1;refs[b]+=1
        refs[root]+=1
        for j in sorted(range(len(E)),key=lambda k:E[k][0]):
            B.charge();q,t,a,b=E[j]
            if t==3:
                Y=V[a];Y[2]+=1;V[j]=Y;children=(a,)
            else:
                n0=payload;M={};children=()
                if t==0:
                    p=F0._p(A,F0.masses[q])if M0 is None else M0[q];accumulate(M,a,p)
                elif t==1:
                    p=F0._p(A,F0.nodes[q][2])
                    for r,x in V[a][0].items():accumulate(M,r,A.mul(x,p))
                    children=(a,)
                elif t==2:
                    for k in (a,b):
                        for r,x in V[k][0].items():accumulate(M,r,x)
                    children=(a,b)
                else:raise AssertionError('actual residual state opcode')
                V[j]=[M,payload-n0,1]
            for k in children:
                refs[k]-=1
                if not refs[k]:release(V.pop(k))
        if len(V)!=1 or root not in V:raise AssertionError('actual residual last-use DAG')
        X=V[root][0];qmass=intersect_mass(A,F0._p(A,F0.mass),X.values());return normalize(A,qmass,X.items(),B)
    finally:
        if payload:B.release(payload)
        if scratch:B.release(scratch)
        if M0 is not None:M0.close()


class Contraction:
    """Exact reverse pushforward of actual forest response functions.
    Structural state graph separate from physical positive weights so
    same-support tied row edits can reuse every actual query cofactor."""
    def __init__(self,G,pool,keep_recipe=False):
        self.G=G;self.F=F0=G.F;self.A=F0.A;self.B=G.B;self.pool=pool
        self.keep_recipe=keep_recipe;self.recipe=None
        self.calls=0;self.hits=0;self.bypass=0
    def run(self):
        G=self.G;F0=self.F;B=self.B;A=self.A;I={};S=[];todo=[];scratch=0
        def admit(n):
            nonlocal scratch
            B.take(n);scratch+=n
        def put(q,R):
            self.calls+=1;B.charge(1+len(R))
            if G.absent is not None:R=G.restrict(R,possible=G.absent[q])
            k=(q,R);j=I.get(k)
            if j is not None:self.hits+=1;return j
            admit(7+len(R));j=len(S);I[k]=j;S.append((q,R,None));todo.append(j);return j
        try:
            root=put(F0.root,G.roots)
            while todo:
                j=todo.pop();q,R,z=S[j];t,a,b=F0.nodes[q]
                if G.rule_only(R):
                    self.bypass+=1;z=(0,G.response(R,self.pool),None)
                elif t==0:z=(0,G.response(G.restrict(R,possible=0),self.pool),None)
                elif t==1:z=(1,put(a,R),None)
                elif t==2:z=(2,put(a,R),put(b,R))
                elif t==3:z=(3,put(a,G.restrict(R,present=G.delta(b))),None)
                else:raise ValueError('actual forest opcode')
                admit(4);S[j]=(q,R,z)
            admit(5*len(S));E=tuple((q,*z)for q,R,z in S)
            # Actual structural DAG no longer needs residual key map.
            # Keep its named reservation through evaluation (conservative).
            I.clear();S.clear()
            R=evaluate_geometry(F0,A,B,E,root)
            if self.keep_recipe:
                try:self.recipe=Recipe(F0,self.pool,E,root,B.L)
                except (ParseRefused,MemoryError):self.recipe=None
            return R,dict(contraction_calls=self.calls,contraction_hits=self.hits,
                          constant_subtrees=self.bypass,residual_graph_nodes=len(E),reverse_frames=1,
                          retained_recipes=int(self.recipe is not None))
        finally:
            if scratch:B.release(scratch)
    def forward(self):
        """Owner's exact last-use forward pushforward over residual
        tuples, if reverse residual DAG geometry does not fit."""
        G=self.G;A=self.A
        def advance(R,delta):return G.restrict(R,present=G.ids_for_delta(delta))
        def finish(R):return G.response(G.restrict(R,possible=0),self.pool)
        with self.F.contract(A,G.roots,advance,finish,state_cells=lambda R:1+len(R),finish_cells=lambda r:1)as Z:
            R=normalize(A,Z.mass,Z.rows,G.B)
        return R,dict(forward_frames=1)


def frac(x,L):
    if isinstance(x,Decimal)and L.bits is not None:
        d=x.as_tuple();e=d.exponent
        if 4*(len(d.digits)+abs(e))>L.bits:raise ParseRefused('actual endpoint conversion limb geometry')
    y=F(x)
    if L.bits is not None and max(y.numerator.bit_length(),y.denominator.bit_length())>L.bits:
        raise ParseRefused('actual normalized posterior limb geometry')
    return y


def intersect_mass(A,old,rows):
    q=A.sum(rows);a=max(q[0],old[0]);b=min(q[1],old[1])
    if not 0<a<=b:raise ParseRefused('actual positive forest normalizer unresolved')
    return a,b


def normalize(A,mass,rows,B):
    if mass[0]<=0:raise ParseRefused('actual positive parse measure unresolved')
    V=[];held=0
    try:
        for r,m in rows:
            if not m[1]:continue
            a,b=(frac(x,A.L)for x in A.div(m,mass));n=3+pair_cells((a,b));B.take(n);held+=n;V.append((r,(a,min(F(1),b))))
        if not V or sum(a for r,(a,b)in V)>1 or sum(b for r,(a,b)in V)<1:
            raise ValueError('actual normalized complete parse posterior')
        return tuple(sorted(V))
    finally:B.release(held)


def arithmetic(F0,L):
    return F0.A if F0.A.L is L else Arithmetic(L,F0.A.precision)


def contracted(C,F0,B,pool,mask=None,queries=None,keep_recipe=False):
    """Compile actual lineage once. Optional reverse support prep, exact
    reverse last-use pushforward; if local geometry refuses, try owner
    forward residual contraction with restored lineage. No failed work
    debit is refunded; caller reserves distinct fallback capacity."""
    F0.bind(C.P,F0.source_token) # external expected frame token bound by caller
    G=Lineage(C,F0,B,mask,queries);H=Contraction(G,pool,keep_recipe);H.A=arithmetic(F0,C.L)
    before=len(G.dd.nodes);snap=B.live;pool_snap=pool.snapshot()
    try:
        # Optional support masks only when full actual geometry fits the
        # caller's preparation allowance. May avoid all irrelevant subtrees.
        try:G.support_masks()
        except ParseRefused:G.absent=None
        borrowed=0
        if H.A.L is not F0.A.L:H.A.L.take(F0.cells);borrowed=F0.cells
        try:
            R,stats=H.run();return (R,stats,H.recipe)if keep_recipe else(R,stats)
        finally:
            if borrowed:H.A.L.release(borrowed)
    except (ParseRefused,Refused,DiagramLimit,RecursionError):
        # Every completed prior root remains immutable. Reclaim temporary
        # cofactor nodes and local route state, NOT consumed work.
        pool.rollback(pool_snap);G.delta_memo.clear();G.absent=None;G.dd.truncate(before);B.rollback(snap)
        R,stats=H.forward();return (R,stats,None)if keep_recipe else(R,stats)


class PointPool:
    """Fixed selected rule fallback: no symbolic rule branching needed."""
    def __init__(self,L):self.A=Arena(L);self.values=[];self.ids={}
    def close(self):self.A.close();self.values.clear();self.ids.clear()
    def leaf(self,x):
        j=self.ids.get(x)
        if j is not None:return j
        self.A.add(2+len(x)+sum(map(len,x)));j=len(self.values);self.values.append(x);self.ids[x]=j;return j
    def mk(self,*a):raise AssertionError('fixed rule lineage has no unknown rule bit')
    def snapshot(self):return len(self.values),self.A.n
    def rollback(self,s):
        n,c=s
        for x in self.values[n:]:del self.ids[x]
        del self.values[n:];self.A.drop(self.A.n-c)


@dataclass(frozen=True)
class ResponsePacket:
    """Completed actual source residual replay from owner carrier.
    compiler/pool identities prevent accidental mixing of different
    physical rule numbering, observer banks or quotient dictionaries.
    source_token must be the expected immutable per-frame raw/parse
    identity owned externally; answer is not used to construct packet.
    """
    compiler:object
    pool:object
    source_token:object
    weights:tuple # canonical shared rule-response IDs, normalized directed endpoints
    complete:bool=True


@dataclass(frozen=True)
class ForestFrame:
    forest:object
    source_token:object # actual immutable expected frame identity
    answer:bytes
    old:object
    count:int=1
    def __post_init__(self):
        p=self.old;a,b=(F(p),F(p))if isinstance(p,(int,F))else tuple(map(F,p))
        if self.source_token is None or type(self.answer)is not bytes or type(self.count)is not int or self.count<1 or not 0<a<=b<=1:
            raise ValueError('actual raw-answer forest frame')
        object.__setattr__(self,'old',(a,b))


def prep(L,work,cells):
    w=L.work-L.used;c=L.cells-L.live
    if work is not None:w=min(w,work)
    if cells is not None:c=min(c,cells)
    return Preparation(L,max(0,w),max(0,c))


def sig_cells(s):return 2+len(s)+sum(map(len,s))


def fixed_profile(C,f,mask,Q,work=None,cells=None):
    """Fixed mask lineage, then exact owner full DB/direct closure fallback."""
    F0=f.forest;F0.bind(C.P,f.source_token);L=C.L
    B=prep(L,work,cells);P=PointPool(L)
    try:
        try:
            R,_=contracted(C,F0,B,P,mask,Q)
            return tuple((P.values[r],p)for r,p in R)
        except REFUSALS:pass
    finally:B.close();P.close()
    A=arithmetic(F0,L);M={};held=0
    with F0.full(A)as Z:
        try:
            for D,m in Z.rows:
                # Forest.view owner certifies appended intensional empty
                # relations. No arbitrary schema recoding or write changes.
                D=tuple(D)+(frozenset(),)*(len(C.P.sigs)-len(D))
                s=C.direct(D,mask,Q);old=M.get(s);x=m if old is None else A.add(old,m)
                n=sig_cells(s)+pair_cells(x)if old is None else pair_cells(x)-pair_cells(old)
                if n>0:L.take(n);held+=n
                M[s]=x
                if n<0:L.release(-n);held+=n
            R=normalize(A,Z.mass,M.items(),L);return R
        finally:L.release(held)


class ForestPanel:
    """Stream completed actual response quotient; retain exact deferred forest only for fallback."""
    def __init__(self,C,source_token,old_token,fact_token,W,response_records,*,prep_work=None,prep_cells=None):
        if source_token is None or old_token is None or fact_token!=C.P.fact_wire():
            raise ValueError('actual same complete source/old/write binding')
        self.C=C;self.L=C.L;self.W=W;self.source_token=source_token;self.old_token=old_token;self.fact_token=fact_token
        self.prep_work=prep_work;self.prep_cells=prep_cells;self.pool=RulePool(C,W,response_records);self.A=Arena(self.L)
        self.frames=[];self.recipes=[];self.owned=[];self.DB=[];self._ids={};self.F=[];self.proofs=();self.stats=Counter();self.complete=True;self.closed=False;self.sealed=False
    def close(self):
        if self.closed:return
        self.closed=True
        for R in self.recipes:
            if R is not None:R.close()
        self.recipes.clear();self.pool.close();self.A.close()
        for f in self.owned:f.close()
        self.owned.clear();self.frames.clear();self.F.clear();self.DB.clear();self._ids.clear()
    def _store(self,R,f,retain):
        L=self.L;new=[]
        for r,p in R:
            if r not in self._ids:new.append(r)
        n=4+len(f.answer)+pair_cells(f.old)+sum(3+pair_cells(p)for r,p in R)+2*len(new)
        # Foreign owner forest geometry retained here; subsequent owner
        # borrow can conservatively charge it again. No physical AS claim.
        if retain and f.forest.A.L is not L:n+=f.forest.cells
        self.A.add(n)
        for r in new:self._ids[r]=len(self.DB);self.DB.append(r)
        A=tuple((self._ids[r],p)for r,p in R)
        self.F.append((A,f.answer,f.old,f.count));self.frames.append(f if retain else None)
    def add(self,f,*,release_success=False,keep_recipe=False):
        if self.sealed or self.closed or not isinstance(f,ForestFrame)or release_success and keep_recipe:raise ValueError('actual open source forest panel and explicit source lifetime')
        F0=f.forest;F0.bind(self.C.P,f.source_token);B=prep(self.L,self.prep_work,self.prep_cells);snap=self.pool.snapshot()
        try:
            try:
                # No actual answer enters Lineage/Contraction.
                X=contracted(self.C,F0,B,self.pool,keep_recipe=keep_recipe)
                if keep_recipe:R,stats,recipe=X
                else:R,stats=X;recipe=None
            except (ParseRefused,Refused,DiagramLimit,Unresolved,RecursionError):
                self.pool.rollback(snap);self.complete=False;self.stats['deferred_frames']+=1
                B.close();self._store((),f,True);self.recipes.append(None)
                if release_success:self.owned.append(F0)
                return False
            B.close();self.recipes.append(recipe);self._store(R,f,keep_recipe);self.stats.update(stats);self.stats['compiled_frames']+=1
            if release_success:F0.close()
            return True
        except MemoryError:
            # Python can fail halfway through a dictionary insertion:
            # never continue using uncertain compiler state. Prior released
            # forests cannot be replayed from this failed object; caller's
            # original source route remains authority.
            self.close();raise
        except BaseException:
            # Callers must discard on unexpected/commit-time failure.
            self.close();raise
        finally:B.close()
    def add_response(self,packet,expected_token,answer,old,count=1):
        """Actual pre-replay residual carrier output; no full fact packet.
        All declared whole rule-response classes already exact. Partial
        carrier output must refuse, not supply missing latent mass.
        """
        if self.closed or self.sealed or not isinstance(packet,ResponsePacket)or not packet.complete or packet.compiler is not self.C or packet.pool is not self.pool or expected_token is None or packet.source_token is not expected_token:
            raise ValueError('actual same complete pre-replay response packet binding')
        f=ForestFrame(None,expected_token,answer,old,count);M={}
        try:
            for r,p in packet.weights:
                self.pool.D.valid(r);a,b=(frac(x,self.L)for x in p)
                if not 0<=a<=b<=1:raise ValueError('actual directed normalized response weight')
                if not b:continue
                if r in M:raise ValueError('actual distinct canonical source response classes')
                M[r]=(a,b)
            if not M or not sum(a for a,b in M.values())<=1<=sum(b for a,b in M.values()):
                raise ValueError('actual complete response posterior mass')
            self.recipes.append(None);self._store(tuple(sorted(M.items())),f,False);self.stats['pre_replay_frames']+=1
            return True
        except BaseException:self.close();raise
    def seal(self,expected_frames=None):
        if self.closed or self.sealed or not self.F or expected_frames is not None and len(self.F)!=expected_frames:
            raise ValueError('actual complete immutable frame extent')
        self.sealed=True;return self
    def check(self):
        if self.closed or not self.sealed:raise ValueError('actual closed/unsealed source forest panel')
    def compile(self):
        self.check();return dict(self.stats,complete=self.complete,
                       response_functions=len(self.DB),rule_response_nodes=len(self.pool.D.A),
                       source_frames=len(self.F),named_response_cells=self.A.n+self.pool.A.n,
                       named_recipe_cells=sum(r.A.n for r in self.recipes if r is not None))
    def reweight(self,program):
        """Same-support marked choice edit over retained source geometry."""
        return ReweightedPanel(self,program)
    def values(self,mask,queries):
        self.check();Q=tuple(queries)
        if not self.C.B.possible(mask):raise ValueError('actual feasible offered physical rule mask')
        return tuple(tuple(s[j]for j in Q)for s in (self.pool.point(r,mask)for r in self.DB))
    def projected(self,Q):
        self.check();M={};snap=self.pool.snapshot();A=Arena(self.L)
        try:return tuple(self.pool.project(r,Q,M,A)for r in self.DB)
        except (Refused,ParseRefused,DiagramLimit,RecursionError):
            self.pool.rollback(snap);raise
        finally:A.close()
    def aggregate(self,R,labels):
        M={};A=Arena(self.L)
        try:
            for i,p in R:
                self.L.charge();k=labels[i];old=M.get(k);a,b=(F(0),F(0))if old is None else old;x,y=p
                q=(a+x,min(F(1),b+y));n=sig_cells(k)+pair_cells(q)if old is None else pair_cells(q)-pair_cells(old)
                if n>0:A.add(n)
                M[k]=q
                if n<0:A.drop(-n)
            return tuple(sorted(M.items()))
        finally:A.close()
    def profile_values(self,V):
        self.check()
        if not self.complete or len(V)!=len(self.DB):raise ValueError('actual complete response quotient required')
        return self._observations(V,known_only=False)
    def profile(self,mask,queries,values=None):
        self.check();Q=tuple(queries);V=self.values(mask,Q)if values is None else tuple(values)
        if len(V)!=len(self.DB):raise ValueError('actual selected response extent')
        O=[];A=Arena(self.L)
        try:
            for i,(R,y,p,n)in enumerate(self.F):
                X=self.aggregate(R,V)if R else fixed_profile(self.C,self.frames[i],mask,Q,self.prep_work,self.prep_cells)
                A.add(4+sum(sig_cells(k)+pair_cells(w)for k,w in X));O.append(Observation(X,y,p,n))
            return tuple(O)
        finally:A.close()
    def _observations(self,V,known_only):
        O=[];A=Arena(self.L)
        try:
            for R,y,p,n in self.F:
                if known_only and not R:continue
                X=self.aggregate(R,V);A.add(4+sum(sig_cells(k)+pair_cells(w)for k,w in X));O.append(Observation(X,y,p,n))
            return tuple(O)
        finally:A.close()
    def free_observations(self,roots=None):
        """All deterministic rule completions and any independent rule-
        set prior share this response congruence. Grant arbitrary proper
        answer law to each residual class. Missing frames pay reflexive
        raw ceiling outside this panel; no fake posterior for them."""
        self.check();V=tuple(self.DB if roots is None else roots)
        if len(V)!=len(self.DB):raise ValueError('actual residual class extent')
        labels=tuple((u(r),)for r in V)
        return self._observations(labels,known_only=True)
    def query_subsets(self,payload_cap=None):
        Q=self.C.queries;cost=tuple(min(query_bytes(q))for q in Q)
        def visit(i,R,c):
            self.L.charge()
            if payload_cap is not None and c>payload_cap:return
            if i==len(Q):yield R;return
            yield from visit(i+1,R,c)
            yield from visit(i+1,R+(i,),c+cost[i])
        yield from visit(0,(),0)
    def mix_profile(self,masks,tickets,Q):
        A=tuple(masks);T=tuple(tickets)
        if not A or len(A)!=len(T)or any(type(t)is not int or t<=0 for t in T):
            raise ValueError('actual positive independent rule-set mixture')
        n=sum(T);M=[{}for _ in self.F];H=Arena(self.L)
        try:
            for mask,t in zip(A,T):
                w=F(t,n);O=self.profile(mask,Q)
                for i,X in enumerate(O):
                    for k,(a,b)in X.weights:
                        Y=M[i];p=Y.get(k);q=(w*a,w*b)if p is None else(p[0]+w*a,min(F(1),p[1]+w*b))
                        c=sig_cells(k)+pair_cells(q)if p is None else pair_cells(q)-pair_cells(p)
                        if c>0:H.add(c)
                        Y[k]=q
                        if c<0:H.drop(-c)
            return tuple(Observation(tuple(sorted(Y.items())),y,p,n)for Y,(R,y,p,n)in zip(M,self.F))
        finally:H.close()


class ReweightedPanel(ForestPanel):
    """Borrow original response identities; actual decoded new choice
    law, same observation/rule library. Full original forest and response
    pool retained; no unsupported parameter or support change."""
    def __init__(self,S,P):
        from marked_latent_fact_forest import View,row_binding
        S.check()
        C=S.C
        if not S.complete or len(S.frames)!=len(S.F)or any(f is None for f in S.frames):
            raise ParseRefused('same-source complete retained marked forest panel required')
        if row_binding(P)!=row_binding(C.P)or P.rules!=C.P.rules or P.queries!=C.P.queries or P.rule_sets!=C.P.rule_sets:
            raise ValueError('actual same-support physical choice weights only')
        self.owner=S;self.C=Compiler(P,C.optional,C.queries,C.L,C.B.cap);self.L=S.L;self.W=S.W
        self.source_token=S.source_token;self.old_token=S.old_token;self.fact_token=P.fact_wire()
        self.prep_work=S.prep_work;self.prep_cells=S.prep_cells;self.pool=S.pool;self.A=Arena(self.L)
        self.frames=[];self.recipes=[];self.owned=[];self.DB=S.DB;self._ids=S._ids;self.F=[];self.proofs=()
        self.stats=Counter();self.complete=True;self.closed=False;self.sealed=False
        try:
            for f,recipe in zip(S.frames,S.recipes):
                V=View(f.forest,P,f.source_token)
                try:
                    if recipe is not None:
                        R=recipe.evaluate(V,self.prep_work,self.prep_cells);self.stats['reweighted_recipes']+=1
                    else:
                        # Same actual marked forest and support; rebuild
                        # query contraction only, never parser.
                        B=prep(self.L,self.prep_work,self.prep_cells);snap=self.pool.snapshot()
                        try:R,x=contracted(self.C,V,B,self.pool)
                        except (ParseRefused,Refused,DiagramLimit,RecursionError):
                            self.pool.rollback(snap);raise
                        finally:B.close()
                        self.stats['reweighted_lineages']+=1
                    if any(r not in self._ids for r,p in R):
                        raise ParseRefused('actual new response support needs fresh panel')
                    n=4+len(f.answer)+pair_cells(f.old)+sum(3+pair_cells(p)for r,p in R);self.A.add(n)
                    self.F.append((tuple((self._ids[r],p)for r,p in R),f.answer,f.old,f.count))
                finally:V.close()
            self.sealed=True
        except BaseException:self.close();raise
    def check(self):
        self.owner.check();super().check()
    def close(self):
        if not self.closed:self.closed=True;self.A.close();self.F.clear()
    def reweight(self,*a):raise ValueError('reweight original retained marked source panel')


def partition_roots(A):
    """Canonical equality partition; actual signature names/IDs not
    learned labels. Free arbitrary readout ceiling depends only on this."""
    I={};return tuple(I.setdefault(r,len(I))for r in A)


class ForestDriver(Driver):
    """Joint all-use rule mask search on exact semantic response diagrams.
    Branch only on actual globally shared live rule ID when the full
    source quotient is complete; omitted dead-rule bits set to zero
    without affecting any possible actual signature. Partial compiler
    uses all optional variables and exact fixed-program fallback.
    """
    def free_upper_at(self,roots=None):
        S=self.S;O=S.free_observations(roots);U=sum(n*ticks(1/p[0],self.bits)[1]for R,y,p,n in S.F if not R)
        if O:
            A=self.panel(O);h=A.global_upper
            try:
                J=A.deterministic_envelope()
                if J is not None:h=min(h,sum(J[0].values()))
                h=min(h,A.gradient({}).upper)
            except REFUSALS:pass
            U+=h
        return min(self.raw_global,U)
    def free_upper(self):
        try:self.raw_global=min(self.raw_global,self.free_upper_at())
        except REFUSALS:pass
        return self.raw_global-self.global_fee_floor
    def fit_fixed(self,m,Q,V=None):
        S=self.S
        if S.complete:return self.fit(m,Q,values=V)
        P=self.C.program(m,Q);fee=self.fee_floor(P)
        if self.raw_global-fee<=self.best:self.stats['physical_exclusions']+=1;self.record(self.raw_global-fee);return None
        return self.fit(m,Q,observations=S.profile(m,Q,V))
    def fit_mix(self,masks,tickets,Q):
        from latent_relational_joint_fit import mix_program
        P,m=mix_program(self.C,masks,tickets,Q)
        return self.fit(m,Q,observations=self.S.mix_profile(masks,tickets,Q),program=P)
    def solve(self,query_sets=None,offered=None,query_payload_cap=None,*,partial_fee=None,subset_price_monotone=False,compile=True,prioritize_proofs=True):
        """partial_fee(mask,Q) optional *certified* lower full active CP
        incremental ticks for every feasible descendant, NOT observed
        current CP price. Without it use supplied global floor.
        subset_price_monotone certifies deleting unused unprojected deterministic
        rule definitions with identical source signatures cannot increase
        actual complete physical price (including wrapper). Otherwise every
        offered rule bit is traversed even if semantically irrelevant.
        Exhaustion leaves full unresolved upper, no arbitrary beam.
        """
        S=self.S;B=self.C.B;D=S.pool.D;root=self.raw_global-self.global_fee_floor
        try:
            S.check();self.stats.update({'forest_'+k:v for k,v in S.compile().items()if type(v)is int})
            root=self.free_upper()
            if root<=self.best:return StructuralResult(None,None,None,None,root,True,True,dict(self.stats,global_excluded=True))
            if offered is not None:
                for m,Q in offered:
                    self.stats['structural_offers']+=1;self.fit_fixed(m,tuple(Q))
            else:
                bundles=(S.query_subsets(query_payload_cap)if query_sets is None else query_sets)
                for Q in bundles:
                    Q=tuple(Q);A=Arena(S.L);memo={};memo_cells=0;projected=True
                    try:
                        try:R=S.projected(Q)
                        except (ParseRefused,Refused,DiagramLimit,RecursionError):
                            # Exact full-observer response functions still
                            # refine selected queries: safe upper, same
                            # all-source representatives if complete.
                            R=tuple(S.DB);projected=False
                        A.add(len(R));P0=partition_roots(R);A.add(len(P0))
                        try:U0=self.free_upper_at(R)
                        except REFUSALS:U0=self.raw_global
                        def raw_bound(V,P,U):
                            nonlocal memo_cells
                            K=partition_roots(V)
                            if K==P:return K,U
                            x=memo.get(K)
                            if x is None:
                                try:x=self.free_upper_at(V)
                                except REFUSALS:x=self.raw_global
                                # Optional local cache only; no changed
                                # decision if not enough actual records.
                                n=1+len(K)
                                if n<=max(0,S.L.cells-S.L.live)and self.mem+memo_cells+n<=self.cap:
                                    A.add(n);memo_cells+=n;memo[K]=x
                            return K,min(U,x)
                        def visit(m,V,P,U,i=0):
                            S.L.charge(1+len(V))
                            if not B.possible(m):return
                            self.stats['rule_boxes']+=1
                            fee=self.global_fee_floor if partial_fee is None else partial_fee(m,Q)
                            if type(fee)is not int:raise ValueError('actual descendant physical code lower')
                            bound=U-fee
                            if bound<=self.best:
                                self.record(bound);self.stats['rule_box_exclusions']+=1;return
                            v=min((D.top(r)for r in V),default=B.n)if S.complete and subset_price_monotone else i
                            if v==B.n:
                                self.stats['structural_offers']+=1
                                if S.complete and projected:
                                    X=tuple(D.value[r]for r in V);self.fit_fixed(m,Q,X)
                                else:self.fit_fixed(m,Q)
                                return
                            # Actual full-source coherent variable choice,
                            # never per-frame rule selection.
                            for j in (0,1):
                                nm=m|(1<<v)if j else m
                                if not B.possible(nm):continue
                                S.L.take(len(V)*2)
                                try:
                                    W=tuple(D.at(r,v,j)for r in V);K,U1=raw_bound(W,P,U);visit(nm,W,K,U1,v+1)
                                finally:S.L.release(len(V)*2)
                        visit(0,R,P0,U0,0)
                    finally:A.close()
        except REFUSALS:self.complete=False;self.remaining=True
        H=root if self.remaining or self.closed is None else min(root,self.closed)
        if self.winner is not None:H=max(H,self.winner.paid[1])
        return StructuralResult(self.winner,self.wmask,self.wqueries,self.provisional,H,self.complete,H<=self.best and not self.remaining,dict(self.stats,partition_cache_records=self.mem))


def minimal_response_masks(S,Q,work,cells):
    """Complete minimal rule supports for each *actual full query result*
    of every reachable semantic response class, not merely proof paths.

    For a selected mask M, choose a minimal T_r subset M reproducing
    class r's actual signature. The union T lies inside M; positivity
    forces every class's existence/count/projected tuple result to
    remain unchanged between T_r and M. Thus T reproduces ALL source
    responses and has no larger unprojected physical rule-list code
    under the caller's explicit subset deletion premise.

    Resource refusal is None, not exclusion. This can be a second exact
    representation route when the response diagram has few minimal
    witnesses despite many syntactically offered physical rule bits.
    """
    from latent_rule_provenance import Antichain
    S.check()
    if not S.complete:return None
    B=prep(S.L,work,cells);A=Arena(B);D=S.pool.D;P=S.C.B;snap=S.pool.snapshot();H={}
    try:
        R=S.projected(tuple(Q))
        def go(r):
            z=H.get(r)
            if z is not None:return z
            b=D.A[r];B.charge();z={}
            if b is None:
                A.add(2);v=Antichain(P,A);v.put(0);z[r]=v
            else:
                for j,c in enumerate(b.ch):
                    m=(1<<b.v)if j else 0
                    for x,T in go(c).items():
                        if x not in z:A.add(2);z[x]=Antichain(P,A)
                        for t in T.S:z[x].put(t|m)
            A.add(1);H[r]=z;return z
        M=set()
        for r in set(R):
            for T in go(r).values():
                for m in T.S:
                    if m and m not in M:A.add(1+(P.n+63)//64);M.add(m)
        return tuple(sorted(M,key=lambda m:(P.price(m),m)))
    except (ParseRefused,Refused,DiagramLimit,RecursionError):
        S.pool.rollback(snap);return None
    finally:A.close();B.close()


def union_response_masks(C,supports):
    """Actual finite union closure of complete minimal response masks.
    Exact source-representative menu only with deterministic positive
    queries, same fact support and actual subset-code monotonicity.
    """
    from heapq import heappush,heappop
    if supports is None:raise ParseRefused('complete minimal response support menu required')
    B=C.B;L=C.L;A=Arena(L);Q=[];seen=set();w=1+(B.n+63)//64
    def put(m):
        if m in seen or not B.possible(m):return
        A.add(2*w);seen.add(m);heappush(Q,(B.price(m),m))
    try:
        put(0)
        while Q:
            c,m=heappop(Q);yield m
            for n in supports:L.charge();put(m|n)
    finally:A.close()

