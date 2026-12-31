"""Union mixed-occupancy graph for finite lexical parameter edit menu.
Only rows containing a changed original source state need regeneration.
Positive support birth included by safe support union, exact candidate
weights evaluated separately. Row-resolvent backend auto-selected by
structural arithmetic proxy; common union/direct replay retained.
"""
from fractions import Fraction as F
from collections import defaultdict,deque,Counter
from itertools import product
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_lexical_symbolic_price_20261231 as Y

def occ_support(n,k,allowed,max_local=None):
    D={(0,)*n}
    for _ in range(k):
        E=set()
        for a in D:
            for j in allowed:
                x=a[:j]+(a[j]+1,)+a[j+1:]
                if x not in E and max_local is not None and len(E)>=max_local:raise L.Limit('local occupancy support cap')
                E.add(x)
        D=E
    return D

def step_support(n,occ,table,b,max_local=None):
    D={(0,)*n}
    for i,k in enumerate(occ):
        if not k:continue
        A=table[i].get(b,())
        if not A:return set()
        G=occ_support(n,k,A,max_local);E=set()
        for a in D:
            for x in G:
                z=L.add_occ(a,x)
                if z not in E and max_local is not None and len(E)>=max_local:raise L.Limit('local occupancy support cap')
                E.add(z)
        D=E
    return D

def changed_rows(S,T):
    if S.n!=T.n:raise ValueError('source shape')
    return frozenset(i for i in range(S.n) if S.stop[i]!=T.stop[i] or S.table[i]!=T.table[i])

def active_row(occ,changed):
    return any(any(o[i] for i in A) for o,A in zip(occ,changed))

class UnionDegree:
    def __init__(self,menu,degree,obs,max_states=None,max_union_arcs=None,max_local=None):
        t0=perf_counter()
        self.menu=tuple(tuple(x) for x in menu);self.degree=tuple(degree);self.obs=obs
        if not self.menu or not sum(self.degree) or any(not isinstance(x,int) or x<0 for x in self.degree):raise ValueError('menu/degree')
        self.dims=tuple(S.n for S in self.menu[0])
        if len(self.dims)!=len(self.degree) or any(tuple(S.n for S in x)!=self.dims for x in self.menu):raise ValueError('source shape birth requires independent degree graph')
        base=self.menu[0];self.changed=tuple(tuple(changed_rows(S,T) for S,T in zip(base,x)) for x in self.menu)
        changed=tuple(frozenset().union(*(c[t] for c in self.changed)) for t,n in enumerate(self.dims));self.original_affected=changed
        tables=[];alpha=[]
        for t,n in enumerate(self.dims):
            A=set();D=[defaultdict(set) for _ in range(n)]
            for M in self.menu:
                S=M[t];A.update(i for i,x in enumerate(S.alpha) if x)
                for i,row in enumerate(S.table):
                    for b,E in row.items():D[i][b].update(E)
            tables.append(tuple({b:frozenset(E) for b,E in r.items()} for r in D));alpha.append(frozenset(A))
        Q=[];self.index={};todo=deque();A=[];support=[];edge_count=0;scache={};checks=0
        def intern(z):
            if z not in self.index:
                if max_states is not None and len(Q)>=max_states:raise L.Limit('union state cap')
                i=len(Q);self.index[z]=i;Q.append(z);todo.append(z);support.append(None)
                if active_row(z[0],changed):A.append(i)
            return self.index[z]
        init=[occ_support(n,k,Z,max_local) for n,k,Z in zip(self.dims,self.degree,alpha)]
        for z in product(*init):intern((tuple(z),obs.identity))
        while todo:
            z=todo.popleft();i=self.index[z];occ,e=z;alphabet=None
            for o,T in zip(occ,tables):
                for j,k in enumerate(o):
                    if k:
                        A0=set(T[j]);alphabet=A0 if alphabet is None else alphabet&A0
            D=set()
            for b in sorted(alphabet or ()):
                H=[]
                for t,(n,o,T) in enumerate(zip(self.dims,occ,tables)):
                    k=t,o,b
                    if k not in scache:scache[k]=step_support(n,o,T,b,max_local)
                    H.append(scache[k])
                e1=obs.next_effect(e,b)
                for q in product(*H):
                    checks+=1;j=intern((tuple(q),e1))
                    if j not in D:
                        if max_union_arcs is not None and edge_count>=max_union_arcs:raise L.Limit('union arc cap')
                        D.add(j);edge_count+=1
            support[i]=frozenset(D)
        self.states=tuple(Q);self.colors=tuple(e for o,e in Q);self.A=tuple(A);self.support=tuple(support);self.union_seconds=perf_counter()-t0
        t0=perf_counter();self.wcache={};self.source_ids={}
        for M in self.menu:
            for S in M:
                if S not in self.source_ids:self.source_ids[S]=len(self.source_ids)
        rows=[];stop=[];self.generated_rows=0
        for i,z in enumerate(self.states):
            D,f=self.row_at(base,i);rows.append(D);stop.append(f)
        self.base_rows=tuple(rows);self.base_stop=tuple(stop)
        self.patches=[];self.row_generated_by=[];self.initial=[];icache={}
        for j,M in enumerate(self.menu):
            patch={};n0=self.generated_rows
            for i in self.A:
                if not active_row(self.states[i][0],self.changed[j]):continue
                D,f=self.row_at(M,i)
                if D!=rows[i] or f!=stop[i]:patch[i]=(D,f)
            self.patches.append(patch);self.row_generated_by.append(self.generated_rows-n0)
            key=tuple(S.alpha if k else () for S,k in zip(M,self.degree))
            if key not in icache:
                u=[F(0)]*len(Q)
                for occ,w in L.cross([L.initial_occ(S,k) for S,k in zip(M,self.degree)]):
                    if w:u[self.index[occ,obs.identity]]+=w
                if sum(u,F(0))!=1:raise AssertionError('initial mass')
                icache[key]=tuple(u)
            self.initial.append(icache[key])
        self.row_seconds=perf_counter()-t0
        self.base_stats=dict(union_states=len(Q),union_arcs=edge_count,potential_affected=len(self.A),
                             source_affected_rows=[len(x) for x in changed],actual_changed_rows=[len(x) for x in self.patches],
                             candidate_regenerated_rows=self.row_generated_by,base_generated_rows=len(rows),weighted_row_cache=len(self.wcache),
                             union_support_cache=len(scache),union_combination_checks=checks,
                             union_seconds=self.union_seconds,row_generation_seconds=self.row_seconds)
    def row_at(self,M,i):
        self.generated_rows+=1;occ,e=self.states[i];f=L.occ_stop
        stop=F(1)
        for S,o in zip(M,occ):stop*=f(S,o)
        alphabet=None
        for S,o in zip(M,occ):
            for j,k in enumerate(o):
                if k:
                    z=set(S.table[j]);alphabet=z if alphabet is None else alphabet&z
        D=defaultdict(F)
        for b in sorted(alphabet or ()):
            H=[]
            for S,o in zip(M,occ):
                k=S.n,o,b,tuple(tuple(sorted(S.table[z].get(b,{}).items())) for z,n in enumerate(o) if n)
                if k not in self.wcache:self.wcache[k]=L.occ_step(S,o,b)
                H.append(self.wcache[k])
            e1=self.obs.next_effect(e,b)
            for q,w in L.cross(H):
                if w:
                    j=self.index.get((q,e1))
                    if j is None or j not in self.support[i]:raise AssertionError('support birth outside declared union')
                    D[j]+=w
        if stop+sum(D.values(),F(0))>1:raise AssertionError('product substochastic row')
        return dict(D),stop
    def view(self,j):
        D=self.patches[j]
        return tuple(D[i][0] if i in D else R for i,R in enumerate(self.base_rows)),tuple(D[i][1] if i in D else f for i,f in enumerate(self.base_stop)),self.initial[j]
    def semantic_key(self,j):
        return self.initial[j],tuple((i,tuple(sorted(row.items())),f) for i,(row,f) in sorted(self.patches[j].items()))
    def solve_all(self,backend='auto',max_scc=None,max_basis_records=None,max_factor_records=None):
        """Exact all candidate raw moments. Select by an explicit upper
        objective: exact count of rational matrix assembly/factor/solve and
        boundary assembly operations among eligible compiled backends.
        Symbolic planning, integer widths, cache and memory are separate;
        no claim about physical wall optimality. Strong direct uses same
        shared union rows and exact productive SCC trimming.
        """
        if backend not in ('auto','direct','boundary'):raise ValueError('backend')
        t=perf_counter();keys={};reps=[];which=[]
        for j in range(len(self.menu)):
            k=self.semantic_key(j)
            if k not in keys:keys[k]=len(reps);reps.append(j)
            which.append(keys[k])
        V=[self.view(j) for j in reps]
        DS=[R.direct_structure(*x) for x in V]
        costs=[R.shape_cost(x[1]) for x in DS]
        direct_upper=sum(c['factor']+c['solve'] for c in costs)
        direct_ok=all((max_scc is None or c['max_scc']<=max_scc) and (max_factor_records is None or c['records']<=max_factor_records) for c in costs)
        BS=None;BR=None;boundary_upper=None;boundary_ok=False
        # If all candidate semantics identical, or every row affected,
        # direct is a natural fallback; forced comparison still permitted.
        if backend=='boundary' or (backend=='auto' and (len(reps)>1 and len(self.A)<len(self.states) or not direct_ok)):
            BS=R.BoundaryStructure(self.base_rows,self.base_stop,self.A)
            BR=[BS.reduced_shape(*x) for x in V]
            boundary_upper=BS.prep_bound+sum(c['work_upper'] for c in BR)
            boundary_ok=(max_basis_records is None or BS.G_records+BS.Ucost['records']<=max_basis_records)
            boundary_ok=boundary_ok and (max_scc is None or BS.Ucost['max_scc']<=max_scc) and (max_factor_records is None or BS.Ucost['records']<=max_factor_records)
            boundary_ok=boundary_ok and all((max_scc is None or c['cost']['max_scc']<=max_scc) and (max_factor_records is None or c['cost']['records']<=max_factor_records) for c in BR)
        symbolic_seconds=0.0;dp=None;bp=None
        if backend=='auto':
            if direct_ok and boundary_ok:
                ts=perf_counter()
                dp=[Y.direct_price(*x,structure=DS[j]) for j,x in enumerate(V)]
                bp=Y.boundary_price(BS,V,BR)
                symbolic_seconds=perf_counter()-ts
                chosen='boundary' if bp['ops']<sum(c['ops'] for c in dp) else 'direct'
            elif boundary_ok:chosen='boundary'
            elif direct_ok:chosen='direct'
            else:raise L.Limit('neither exact row solver admitted')
        else:
            chosen=backend
            if chosen=='direct' and not direct_ok or chosen=='boundary' and not boundary_ok:raise L.Limit('requested row solver not admitted')
        selection_seconds=perf_counter()-t;t=perf_counter()
        prep=None;B=None
        if chosen=='boundary':
            B=R.Boundary(BS,max_scc,max_basis_records);prep=B.prep_stats
        basis_seconds=perf_counter()-t;t=perf_counter()
        out=[];details=[]
        for j,(rows,stop,alpha) in enumerate(V):
            if chosen=='direct':z=R.direct(rows,stop,alpha,self.colors,max_scc,structure=DS[j])
            else:z=B.evaluate(rows,stop,alpha,self.colors,max_scc,structure=BR[j],validated=True)
            if any(x<0 for x in z['colors'].values()) or sum(z['colors'].values(),F(0))>1:raise AssertionError('raw moment')
            out.append(z['colors']);details.append({k:v for k,v in z.items() if k!='colors'})
        solve_seconds=perf_counter()-t
        actual_ops=(prep['factor_ops']+prep['solve_ops'] if prep else 0)+sum(
            z['stats']['factor_ops']+z['stats']['solve_ops']+z.get('candidate_ops',0)+z.get('fixed_transpose_ops',0) for z in details)
        if dp is not None:
            expect=bp['ops'] if chosen=='boundary' else sum(c['ops'] for c in dp)
            assert actual_ops==expect
        stat=dict(**self.base_stats,backend=chosen,semantically_distinct=len(reps),direct_work_upper=direct_upper,
                  boundary_work_upper=boundary_upper,basis_G_records=None if BS is None else BS.G_records,
                  fixed_U_states=None if BS is None else len(BS.U),dead_U_states=None if BS is None else BS.dead_count,
                  fixed_LU_records=None if BS is None else BS.Ucost['records'],
                  prep_numeric=prep,actual_solver_ops=actual_ops,symbolic_seconds=symbolic_seconds,
                  direct_exact_ops=None if dp is None else sum(c['ops'] for c in dp),
                  boundary_exact_ops=None if bp is None else bp['ops'],
                  direct_symbolic_updates=None if dp is None else sum(c['symbolic_updates'] for c in dp),
                  boundary_symbolic_updates=None if bp is None else bp['symbolic_updates'],
                  selection_seconds=selection_seconds,basis_seconds=basis_seconds,solve_seconds=solve_seconds,
                  candidate_details=details)
        return tuple(out[i] for i in which),stat
