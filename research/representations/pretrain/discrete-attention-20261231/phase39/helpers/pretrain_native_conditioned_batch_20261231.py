"""Batch all-use exact globally conditioned likelihood.
Shared source-row union, optional sparse first-hit denominator Schur,
one common observation partition, exact complete-score/code ranking.
"""
from fractions import Fraction as F
from collections import defaultdict,Counter
from time import perf_counter
import pretrain_native_conditioned_observation_20261231 as O
import pretrain_native_regular_condition_20261231 as C
import pretrain_native_lexical_resolvent_20261231 as R
import pretrain_native_fresh_lexical_20261231 as L
from pretrain_native_record_key_exact_20261231 import Arithmetic,cmp
import pretrain_native_lexical_symbolic_price_20261231 as P0

def pshape(obj):
    f=obj['stop'];T=obj['rows'];A=tuple(sorted(R.productive(T,f)));Q=R.inscope(T,A);cost=R.shape_cost(Q)
    return A,Q,cost

class SuffixBatch:
    """Exact denominator h on common union atlas. Cache identical true
    (T,f) and reuse direct SCC factors for identical productive matrices.
    Optional first-hit elimination fixed U across declared candidate batch.
    Choose lower structural numerical-operation upper bound, not wall.
    """
    def __init__(self,objs,max_scc=None,max_factor_records=None,max_basis_records=None,max_suffix_ops=None,allow_boundary=True,plan_only=False):
        t=perf_counter();self.objs=tuple(objs);self.max_scc=max_scc;self.max_factor_records=max_factor_records;self.max_basis_records=max_basis_records
        self.h={};self.costs={};self.key=[];law={};shape={};fcost={};direct=0;upper=0;symbol={}
        for X in self.objs:
            k=O.rowkey(X['rows']),X['stop'];self.key.append(k)
            if k in law:continue
            law[k]=X;A,Q,c=pshape(X);j=A,O.rowkey(Q);shape[k]=(A,Q,c,j)
            if j not in fcost:
                fcost[j]=c;symbol[j]=P0.Symbolic(Q);direct+=symbol[j].factor_ops;upper+=c['factor']
            _,cost=symbol[j].suffix(tuple(X['stop'][i] for i in A));direct+=cost;upper+=c['solve']
        self.law=law;self.shape=shape
        def ok(c):return (max_scc is None or c['max_scc']<=max_scc) and (max_factor_records is None or c['records']<=max_factor_records)
        admissible0=all(ok(c) for c in fcost.values()) and (max_suffix_ops is None or direct<=max_suffix_ops)
        ref=self.objs[0];n=len(ref['stop']);affected=tuple(i for i in range(n) if any(X['rows'][i]!=ref['rows'][i] or X['stop'][i]!=ref['stop'][i] for X in law.values()))
        self.meta=dict(unique_laws=len(law),common_union_states=n,affected_product_rows=len(affected),
                       direct_factor_classes=len(fcost),direct_ops_upper=upper,direct_ops_symbolic=direct,direct_admitted=admissible0,
                       direct_symbolic_updates=sum(x.bookkeeping() for x in symbol.values()))
        use_boundary=False;S=None;sc={}
        # Reducing all rows leaves no fixed excursion to share. Single
        # law already benefits from direct reusable SCCs.
        if allow_boundary and len(law)>1 and 0<len(affected)<n:
            ts=perf_counter();S=R.BoundaryStructure(ref['rows'],ref['stop'],affected)
            F0=P0.Symbolic(S.R);_,c0=F0.suffix(S.f);b=F0.factor_ops+c0;b0=S.prep_bound;admissible=ok(S.Ucost)
            for j in sorted({j for u in S.B for j in u}):
                _,s0=F0.suffix(tuple(bool(u.get(j)) for u in S.B));b+=s0
            bprep=b;updates=F0.bookkeeping()
            if max_basis_records is not None and S.G_records+S.Ucost['records']>max_basis_records:admissible=False
            for k,X in law.items():
                # Structural first-return support, computed with zero α
                # because suffix h is needed for every productive state.
                Z=S.reduced_shape(X['rows'],X['stop'],(F(0),)*n)
                A=tuple(sorted(R.productive(Z['rows'],Z['positive_stop'])));c=R.shape_cost(R.inscope(Z['rows'],A))
                sc[k]=A,c
                U=P0.Symbolic(R.inscope(Z['rows'],A));_,s0=U.suffix(tuple(Z['positive_stop'][i] for i in A))
                b+=Z['assembly_bound']+U.factor_ops+s0+2*S.G_records;updates+=U.bookkeeping()
                b0+=Z['assembly_bound']+c['factor']+c['solve']+2*S.G_records
                admissible&=ok(c)
            admissible&=max_suffix_ops is None or b<=max_suffix_ops
            self.meta.update(boundary_ops_upper=b0,boundary_ops_symbolic=b,boundary_prep_symbolic=bprep,boundary_symbolic_updates=updates,boundary_admitted=admissible,basis_records=S.G_records+S.Ucost['records'],
                             fixed_states=len(S.U),dead_fixed_states=S.dead_count,boundary_structure_seconds=perf_counter()-ts)
            use_boundary=admissible and (not admissible0 or b<direct)
        self.mode='boundary' if use_boundary else 'direct' if admissible0 else None
        if self.mode is None:raise L.Limit('no suffix backend admitted')
        self.S=S;self.sc=sc;self.n=n;self.meta.update(chosen=self.mode,planned_ops=b if use_boundary else direct,planning_seconds=perf_counter()-t)
        if not plan_only:self.materialize()
    def materialize(self):
        if self.h:return self
        t=perf_counter();n=self.n;law=self.law;shape=self.shape;S=self.S;sc=self.sc
        if self.mode=='boundary':
            Q=R.Boundary(S,self.max_scc,self.max_basis_records);self.meta['basis_numeric_stats']=Q.prep_stats
            for k,X in law.items():self.h[k],self.costs[k]=self._boundary(Q,X,sc[k][0],self.max_scc)
        else:
            cache={}
            for k,X in law.items():
                A,Q,c,j=shape[k];hit=j in cache
                if not hit:cache[j]=R.Factors(Q,self.max_scc)
                G=cache[j];v0=G.stats();z=G.suffix(tuple(X['stop'][i] for i in A));v1=G.stats();h=[F(0)]*n
                for i,x in zip(A,z):h[i]=x
                self.h[k]=tuple(h);self.costs[k]=dict(factor_ops=0 if hit else v0['factor_ops'],solve_ops=v1['solve_ops']-v0['solve_ops'],factor_records=v1['factor_records'],factor_cache_hit=hit)
        for h in self.h.values():
            if any(not 0<=x<=1 for x in h):raise ArithmeticError('suffix probability')
        ops=sum(x.get('factor_ops',0)+x.get('solve_ops',0)+x.get('assembly_ops',0)+x.get('recover_ops',0) for x in self.costs.values())
        prep=self.meta.get('basis_numeric_stats',{});total=ops+prep.get('factor_ops',0)+prep.get('solve_ops',0)
        if total!=self.meta['planned_ops']:raise ArithmeticError('symbolic suffix arithmetic ledger')
        self.meta.update(numeric_seconds=perf_counter()-t,retained_potential_records=sum(map(len,self.h.values())),
                         actual_candidate_ops=ops,actual_total_ops=total)
        return self
    def _boundary(self,Q,X,P,max_scc):
        S=Q.S;rows,f=X['rows'],X['stop'];rr=[];ff=[];ops=0
        for i in S.A:
            D=defaultdict(F);r=f[i]
            for j,w in rows[i].items():
                if not w:continue
                if j in S.ai:D[S.ai[j]]+=w;ops+=1
                elif j in S.ui:
                    u=S.ui[j]
                    for k,g in Q.G[u].items():D[k]+=w*g;ops+=2
                    if Q.H[u]:r+=w*Q.H[u];ops+=2
            if sum(D.values(),r)>1:raise ArithmeticError('reduced row')
            rr.append(dict(D));ff.append(r)
        if tuple(sorted(R.productive(rr,ff)))!=P:raise AssertionError('structural productive reduction')
        G=R.Factors(R.inscope(rr,P),max_scc);z=G.suffix(tuple(ff[i] for i in P));h=[F(0)]*S.n
        for i,x in zip(P,z):h[S.A[i]]=x
        recover=0
        for i,u in enumerate(S.U):
            r=Q.H[i]
            for j,g in Q.G[i].items():r+=g*h[S.A[j]];recover+=2
            h[u]=r
        return tuple(h),G.stats()|dict(assembly_ops=ops,recover_ops=recover)
    def get(self,k):return self.h[self.key[k]]
    def report(self):return self.meta|dict(candidate_costs=tuple(self.costs[k] for k in self.law))

class ColorBatch:
    """Strong explicit observation-product comparator: direct colored
    visits with exact matrix cache, or shared first-hit boundary plus
    backward reconstruction. Same positive support symbolic price."""
    def __init__(self,objs,colors,max_scc=None,max_factor_records=None,max_basis_records=None):
        t=perf_counter();self.objs=tuple(objs);self.colors=tuple(colors);self.max_scc=max_scc;self.max_basis=max_basis_records
        def ok(c):return (max_scc is None or c['max_scc']<=max_scc) and (max_factor_records is None or c['records']<=max_factor_records)
        shape=[];sym={};d=0;agg=0;ad0=True
        for X in objs:
            A,T=R.direct_structure(X['rows'],X['stop'],X['alpha']);c=R.shape_cost(T);ad0&=ok(c);key=A,O.rowkey(T)
            if key not in sym:sym[key]=P0.Symbolic(T);d+=sym[key].factor_ops
            _,ops=sym[key].visits(tuple(X['alpha'][i] for i in A));d+=ops
            agg+=2*sum(bool(X['stop'][i]) for i in A);shape.append((A,T,key))
        ref=objs[0];n=len(ref['stop']);affected=tuple(i for i in range(n) if any(X['rows'][i]!=ref['rows'][i] or X['stop'][i]!=ref['stop'][i] for X in objs))
        self.meta=dict(direct_ops_symbolic=d,color_ops=agg,direct_factor_classes=len(sym),direct_admitted=ad0,
                       affected_product_rows=len(affected),direct_symbolic_updates=sum(x.bookkeeping() for x in sym.values()))
        S=None;red=None;ad1=False;bp=None
        if len(objs)>1 and 0<len(affected)<n:
            S=R.BoundaryStructure(ref['rows'],ref['stop'],affected);red=[S.reduced_shape(X['rows'],X['stop'],X['alpha']) for X in objs]
            ad1=ok(S.Ucost) and all(ok(z['cost']) for z in red) and (max_basis_records is None or S.G_records+S.Ucost['records']<=max_basis_records)
            if ad1:
                bp=P0.boundary_price(S,tuple((X['rows'],X['stop'],X['alpha']) for X in objs),red)
                self.meta.update(boundary_ops_symbolic=bp['ops'],boundary_prep_symbolic=bp['prep'],
                                 boundary_symbolic_updates=bp['symbolic_updates'],basis_records=S.G_records+S.Ucost['records'])
        self.mode='boundary' if ad1 and (not ad0 or bp['ops']<d) else 'direct' if ad0 else None
        if self.mode is None:raise L.Limit('no combined color backend admitted')
        self.S=S;self.red=red;self.shape=shape;self.meta.update(chosen=self.mode,planned_core_ops=(d if self.mode=='direct' else bp['ops'])+agg,
                         boundary_admitted=ad1,planning_seconds=perf_counter()-t)
    def materialize(self,obs):
        t=perf_counter();cost=0;out=[]
        if self.mode=='boundary':
            S=R.Boundary(self.S,self.max_scc,self.max_basis);prep=S.prep_stats;cost+=prep['factor_ops']+prep['solve_ops']
            self.meta['basis_numeric_stats']=prep
            for X,z in zip(self.objs,self.red):
                v=S.evaluate(X['rows'],X['stop'],X['alpha'],self.colors,self.max_scc,structure=z,validated=True)
                q=v['stats'];cost+=v['candidate_ops']+q['factor_ops']+q['solve_ops']+v['fixed_transpose_ops']
                out.append(obs.masses(v['colors'])|dict(stats={k:z for k,z in v.items() if k!='colors'},row_ops=X['row_ops']))
        else:
            cache={}
            for X,(A,T,key) in zip(self.objs,self.shape):
                hit=key in cache
                if not hit:cache[key]=R.Factors(T,self.max_scc)
                G=cache[key];b=G.stats();x=G.visits(tuple(X['alpha'][i] for i in A));a=G.stats()
                q=dict(factor_ops=0 if hit else b['factor_ops'],solve_ops=a['solve_ops']-b['solve_ops'],factor_cache_hit=hit)
                cost+=q['factor_ops']+q['solve_ops']
                C0=R.color_sum(x,tuple(X['stop'][i] for i in A),tuple(self.colors[i] for i in A))
                out.append(obs.masses(C0)|dict(stats=q,row_ops=X['row_ops']))
        cost+=self.meta['color_ops']
        if cost!=self.meta['planned_core_ops']:raise ArithmeticError('symbolic combined ledger')
        self.meta.update(actual_core_ops=cost,numeric_seconds=perf_counter()-t)
        return out

def trie_price(P,obs,B,max_scc=None,max_factor_records=None,max_transfer_records=None):
    """Support + *proof of equal incoming probability expressions*.
    No evaluation of incoming rational sums. Each child coefficient
    receives a canonical term ID from the exact local transfer key;
    incoming signatures are multisets of identical terms per state.
    Matching eps matrix and multiset => same visits, matching observed
    prefix and all relevant source rows => same local raw transfer.
    Thus guaranteed cache hits at unlimited logical cache or when
    cap admits the entire conservative distinct symbolic cache.
    Additional numeric coincidences may save more, never required.
    """
    t=perf_counter();cache={};rows=0;total=0;guaranteed=0;per=[];per_memo=[];visit={};tr={};vr=trr=0;ids={};rid={};rids=[]
    prove=len(P.sources)>1 and max_transfer_records!=0
    for S in P.sources if prove else ():
        r=[]
        for f,row in zip(S.stop,S.rows):
            k=f,row;rid.setdefault(k,len(rid));r.append(rid[k])
        rids.append(tuple(r))
    def intern(k):
        ids.setdefault(k,len(ids));return ids[k]
    q,l=obs.trie_states(P.D,P.min,P.max)
    for k,S in enumerate(P.sources):
        X=B.objs[k];prod=set(B.shape[B.key[k]][0]);cost=savecost=2*P.n # Z=dot
        if not any(a and i in prod for i,a in enumerate(X['alpha'])):
            per.append(cost);total+=cost;per_memo.append(savecost);guaranteed+=savecost;continue
        A=tuple(sorted(R.reachable(S.T,S.alpha)));T=tuple({j:p for j,p in e.items()} for e in C.aggregate(tuple(tuple((w,j,p) for w,j,p in S.rows[i] if not w) for i in A)))
        loc={v:i for i,v in enumerate(A)};T=tuple({loc[j]:p for j,p in e.items()} for e in T);key=A,O.rowkey(T)
        if key not in cache:
            c=R.shape_cost(T)
            if max_scc is not None and c['max_scc']>max_scc or max_factor_records is not None and c['records']>max_factor_records:raise L.Limit('trie epsilon factors cap')
            cache[key]=(len(cache),P0.Symbolic(T));o=cache[key][1].factor_ops;cost+=o;savecost+=o;rows+=c['records']
        ei,G=cache[key];pending={0:{i:[intern(('const',a))] if prove else [] for i,a in enumerate(S.alpha) if a}}
        for i in range(obs.n):
            if i not in pending:continue
            incoming=pending.pop(i)
            # Each term ID asserts structural equality of its exact
            # rational value. Multiset normal form, not equivalence of
            # arbitrary symbolic sums; duplicates retained.
            vk=(ei,tuple((s,tuple(sorted(v))) for s,v in sorted(incoming.items()))) if prove else None
            z0=visit.get(vk) if prove else None
            if z0 is None:
                V,z=G.visits(tuple(s in incoming for s in A));V=tuple(s for s,v in zip(A,V) if v)
                vi=len(visit)
                if prove:visit[vk]=(vi,V,z);vr+=len(incoming)+len(V)+1
                savecost+=z
            else:vi,V,z=z0
            cost+=z;tk=(i,vi,tuple((s,rids[k][s]) for s in V)) if prove else None;raw=tr.get(tk) if prove else None
            if raw is None:
                valid_stop=q[i] in P.D.accept and l[i]>=P.min and (P.max is None or l[i]<=P.max)
                stop_count=0;child=set();flux=set();local_ops=0
                for s in V:
                    if valid_stop and S.stop[s]:stop_count+=1;local_ops+=2
                    for w,j,p in S.rows[s]:
                        if not w:continue
                        u=P.advance(q[i],l[i],w)
                        if u is None:continue
                        q1,l1=u;dest=P.index[(j,q1,l1)];r=obs.step(i,w);local_ops+=2
                        if r>=0:child.add((r,j))
                        else:flux.add((obs.color(r),dest))
                ti=len(tr);raw=ti,stop_count,tuple(sorted(child)),tuple(sorted(flux)),local_ops
                if prove:tr[tk]=raw;trr+=len(V)+len(incoming)+len(child)+len(flux)+2
                savecost+=local_ops
            ti,stop_count,child,flux,local_ops=raw;cost+=local_ops
            v=int(bool(stop_count))+len(child)+2*sum(dest in prod for c,dest in flux);cost+=v;savecost+=v
            for r,j in child:
                V0=pending.setdefault(r,{}).setdefault(j,[])
                if prove:V0.append(intern(('child',ti,r,j)))
        per.append(cost);total+=cost;per_memo.append(savecost);guaranteed+=savecost
    admitted=prove and (max_transfer_records is None or vr+trr<=max_transfer_records)
    return dict(no_memo_ops_upper=total,per_candidate_ops_upper=tuple(per),guaranteed_unbounded_memo_ops_upper=guaranteed,
                per_candidate_guaranteed_memo_upper=tuple(per_memo),certified_memo_admitted=admitted,
                selected_ops_upper=guaranteed if admitted else total,symbolic_memo_records_upper=vr+trr,
                symbolic_distinct_visits=len(visit),symbolic_distinct_transfers=len(tr),symbolic_term_ids=len(ids),
                epsilon_factor_classes=len(cache),epsilon_factor_records=rows,symbolic_updates=sum(x[1].bookkeeping() for x in cache.values()),seconds=perf_counter()-t)

class ExactGroup:
    """All independent observations sharing one proper source context.
    Auto plans both exact representations before paying numerical solve;
    picks lower declared scalar core-operation upper (not wall/RSS).
    Both structural plans/all instantiated rows are charged. An optional
    explicit product cap can prohibit either; no cap is an optimum claim.
    """
    def __init__(self,sources,dfa,events,min_bytes=0,max_bytes=None,max_product_states=None,max_product_edges=None,
                 max_scc=None,max_factor_records=None,max_basis_records=None,max_suffix_ops=None,
                 max_transfer_records=None,max_core_ops=None,max_route_records=None,mode='auto'):
        t=perf_counter();self.O=events if isinstance(events,O.Observations) else O.Observations(events,max_route_records)
        if isinstance(events,O.Observations) and max_route_records is not None and events.max_routes!=max_route_records:raise ValueError('precompiled observer route cap differs')
        self.sources=O.align_sources(sources);self.D=dfa
        self.config=dict(min_bytes=min_bytes,max_bytes=max_bytes,max_states=max_product_states,max_edges=max_product_edges)
        self.solve=dict(max_scc=max_scc,max_factor_records=max_factor_records)
        self.results=[];self.meta={};plans={}
        if mode not in ('auto','factorized','combined'):raise ValueError('mode')
        def build(O0):
            P=O.UnionProduct(self.sources,dfa,O0,**self.config);obj=[P.instance(0)];obj.extend(P.instance(k,obj[0]) for k in range(1,len(self.sources)))
            return P,obj
        def inst(obj):return [{k:v for k,v in X.items() if k in ('row_ops','seconds','affected')} for X in obj]
        for name in (('factorized','combined') if mode=='auto' else (mode,)):
            ts=perf_counter()
            try:
                if name=='factorized':
                    P,obj=build(None);S=SuffixBatch(obj,max_scc,max_factor_records,max_basis_records,max_suffix_ops,plan_only=True)
                    T=trie_price(P,self.O,S,**self.solve,max_transfer_records=max_transfer_records);cost=S.meta['planned_ops']+T['selected_ops_upper']
                    plans[name]=(cost,P,obj,S,T);self.meta['factorized_plan']=dict(core_ops_upper=cost,base=P.stats(),instances=inst(obj),suffix=S.meta.copy(),trie=T)
                else:
                    P,obj=build(self.O);S=ColorBatch(obj,P.colors,max_scc,max_factor_records,max_basis_records);cost=S.meta['planned_core_ops']
                    plans[name]=(cost,P,obj,S,None);self.meta['combined_plan']=dict(core_ops_upper=cost,product=P.stats(),instances=inst(obj),color=S.meta.copy())
            except L.Limit as ex:self.meta['failed_'+name]=dict(reason=str(ex),seconds=perf_counter()-ts)
        self.meta['planning_seconds']=perf_counter()-t
        K=[name for name,p in plans.items() if max_core_ops is None or p[0]<=max_core_ops]
        if not K:raise L.Limit('no admitted exact observation backend')
        chosen=min(K,key=lambda k:(plans[k][0],k));cost,P,obj,S,T=plans[chosen]
        self.meta.update(chosen=chosen,selected_core_ops_upper=cost,
                         all_planning_row_ops=sum(X['row_ops'] for name,p in plans.items() for X in p[2]))
        # Discard unused product/plan before numerical materialization.
        plans.clear()
        if chosen=='factorized':
            S.materialize();F0=O.TrieClosure(P,self.O);cache={}
            memo=O.TransferMemo(self.sources,max_transfer_records) if T['certified_memo_admitted'] else None
            self.results=[F0.score(k,X,S.get(k),**self.solve,epsilon_cache=cache,memo=memo) for k,X in enumerate(obj)]
            ops=S.meta['actual_total_ops']+2*P.n*len(self.sources)+sum(y['stats'].get('epsilon_factor_ops',0)+y['stats'].get('epsilon_solve_ops',0)+y['stats'].get('propagation_ops',0) for y in self.results)
            if ops>cost:raise ArithmeticError('symbolic trie work upper')
            self.meta.update(base_product=P.stats(),suffix=S.report(),product_instantiation=inst(obj),
                             epsilon_factor_classes=len(cache),retained_epsilon_factor_records=sum(x.stats()['factor_records'] for x in cache.values()),
                             transfer_memo=None if memo is None else memo.report(),actual_core_ops=ops)
        else:
            self.results=S.materialize(self.O);self.meta.update(combined_product=P.stats(),combined_color=S.meta,actual_core_ops=S.meta['actual_core_ops'])
        self.meta['seconds']=perf_counter()-t

class PartialPartition:
    """Resumable nonnegative retained STOP buckets and residual bound.
    Prune productive support first (exact zero paths, not score pruning).
    """
    def __init__(self,obj,colors,obs):
        self.X=obj;self.colors=tuple(colors);self.O=obs;self.P=R.productive(obj['rows'],obj['stop'])
        self.v=tuple(a if i in self.P else F(0) for i,a in enumerate(obj['alpha']))
        self.B=defaultdict(F);self.k=0;self.ops=0
    def extend(self,k):
        if type(k) is not int or k<self.k:raise ValueError('monotone step budget')
        while self.k<k and any(self.v):
            nxt=[F(0)]*len(self.v)
            for i,a in enumerate(self.v):
                if not a:continue
                if self.X['stop'][i]:self.B[self.colors[i]]+=a*self.X['stop'][i];self.ops+=2
                for j,w in self.X['rows'][i].items():
                    if j in self.P:nxt[j]+=a*w;self.ops+=2
            self.v=tuple(nxt);self.k+=1
        return self.report()
    def report(self):
        r=self.O.masses(self.B);R0=r['Z'];U=sum(self.v,F(0));den=R0+U
        if not den:return dict(Z_bounds=(F(0),F(0)),event_bounds=None,steps=self.k,ops=self.ops,lower_buckets={},possible_colors=())
        Q=R.reachable(self.X['rows'],self.v,self.P)
        future=tuple(sorted({self.colors[i] for i in Q if self.X['stop'][i]}));possible=tuple(sorted(set(self.B)|set(future)))
        # Future STOP support improves individual ratio intervals without
        # assuming any mass assignment. For all-future-in-event, ratio
        # grows with O; for no-future-in-event it decreases.
        counts=self.O.masses({c:F(1) for c in future})['event'];bounds=[]
        for i,m in enumerate(r['event']):
            allin=bool(future) and counts[i]==len(future);anyin=bool(counts[i])
            lo=(m/R0 if R0 else F(1)) if allin else m/den
            hi=(m+U)/den if anyin else (m/R0 if R0 else F(0))
            bounds.append((lo,hi))
        return dict(Z_bounds=(R0,den),event_bounds=tuple(bounds),
                    lower_buckets=r['buckets'],unresolved_mass=U,possible_colors=possible,future_colors=future,steps=self.k,ops=self.ops)

def partial_group(obj,colors,obs,k):return PartialPartition(obj,colors,obs).extend(k)

def event_members(obs,color):
    e,p=color;V=[] if e<0 else [e]
    while p>=0:V.append(p);p=obs.pref_parent[p]
    return tuple(V)

def event_witness(obs,colors,indices):
    """Canonical bucket witness for every laminar observed event; linear
    color + trie traversal, not materialized ancestor incidence lists."""
    W=[None]*len(obs.ev)
    def put(e,j):
        if e>=0 and (W[e] is None or j<W[e]):W[e]=j
    for j in indices:
        e,p=colors[j];put(e,j);put(p,j)
    for t in range(obs.n-1,-1,-1):
        p=obs.pref[t]
        if p>=0 and W[p] is not None:put(obs.pref_parent[p],W[p])
    return tuple(W)

class ResidualBound:
    """Common-residual log-concave likelihood upper by weighted AM-GM.
    No independent event normalization. All true conditional bucket
    laws lie in a convex residual polytope with l_b=B_b/(R+U),
    extra rho times convex hull of normalized B and future color simplex.
    For any q0 there,
    positive on events, the tangent AM-GM bound is a rational-power
    product. It is tight at an optimum of the relaxation.
    """
    def __init__(self,obs,partial):
        self.O=obs;self.P=partial;self.colors=tuple(partial.get('possible_colors',()))
        self.N=obs.total;possible=event_witness(obs,self.colors,range(len(self.colors)))
        a,b=partial['Z_bounds'];self.impossible=(not b or any(j is None for j in possible))
        if self.impossible:
            self.q=();self.l=();self.rho=F(0);return
        self.l=tuple(partial['lower_buckets'].get(c,F(0))/b for c in self.colors);self.rho=1-sum(self.l,F(0))
        self.future=tuple(j for j,c in enumerate(self.colors) if c in partial.get('future_colors',self.colors))
        self.known=tuple(partial['lower_buckets'].get(c,F(0))/a for c in self.colors) if a else None
        if not self.colors:
            self.impossible=True;self.q=();return
        if not self.N:
            self.q=self.target([F(0)]*len(self.l));return
        # Deterministic feasible seed: each zero lower event gets a
        # witness bucket with residual mass; not a probability prior
        # regarding actual unresolved branch. If all already positive,
        # put residual at the best exact tangent gradient.
        v=self.event_mass(self.l);miss=[i for i,a in enumerate(v) if not a]
        q=list(self.l)
        if miss:
            if not self.rho:self.impossible=True;self.q=();return
            W=event_witness(obs,self.colors,self.future)
            for i in miss:
                j=W[i]
                if j is None:self.impossible=True;self.q=();return
                q[j]+=self.rho/len(miss)
        else:
            g=self.gradient(v);q=self.target(g)
        self.q=tuple(q)
    def event_mass(self,q):
        return self.O.masses({c:x for c,x in zip(self.colors,q) if x})['event']
    def gradient(self,p):
        v=tuple(F(n)/x for n,x in zip(self.O.count,p));pref={}
        for i in range(self.O.n):
            p=self.O.pref[i]
            if p>=0:pref[p]=v[p]+pref.get(self.O.pref_parent[p],F(0))
        return tuple((v[e] if e>=0 else F(0))+pref.get(p,F(0)) for e,p in self.colors)
    def target(self,g):
        """Exact feasible linear maximizer. If R>0, q=l+rho*r,
        r in convex hull of known accepted distribution and possible
        future STOP vertices. This equals residual interval relaxation,
        not arbitrary extra mass on an unreachable known-only color."""
        if not self.rho:return self.l
        k=max(self.future,key=lambda j:(g[j],-j)) if self.future else None
        a=sum((x*y for x,y in zip(self.known,g)),F(0)) if self.known is not None else None
        if a is not None and (k is None or a>=g[k]):return tuple(x+self.rho*y for x,y in zip(self.l,self.known))
        if k is None:raise ArithmeticError('positive residual without generator')
        q=list(self.l);q[k]+=self.rho;return tuple(q)
    def certificate(self):
        if self.impossible:return dict(upper_zero=True,terms=())
        if not self.N:return dict(upper_zero=False,terms=(),correction=F(1),stationary=True)
        p=self.event_mass(self.q);g=self.gradient(p)
        z=sum((x*y for x,y in zip(self.target(g),g)),F(0))
        if z<self.N:raise ArithmeticError('feasible point violates tangent upper')
        correction=z/self.N;T=tuple(zip(p,self.O.count))+((correction,self.N),)
        return dict(upper_zero=False,terms=T,correction=correction,stationary=correction==1,event=p)
    def step(self,bisections):
        """One exact derivative line-search proposal. Explicit work cap;
        certificate sound even if stopped immediately. No arbitrary
        tolerance or claim global optimizer for finite time."""
        if type(bisections) is not int or bisections<0:raise ValueError('proposal budget')
        if self.impossible or not self.N:return self.certificate()
        p=self.event_mass(self.q);g=self.gradient(p);q=self.target(g);v=self.event_mass(q);d=tuple(y-x for x,y in zip(p,v))
        def deriv(a):
            z=tuple(x+a*y for x,y in zip(p,d))
            if not all(z):return None # -infinity at forbidden endpoint
            return sum((n*y/x for n,y,x in zip(self.O.count,d,z)),F(0))
        if deriv(F(0))<=0:return self.certificate()
        x=deriv(F(1))
        if x is not None and x>=0:a=F(1)
        else:
            lo=F(0);hi=F(1)
            for i in range(bisections):
                mid=(lo+hi)/2;y=deriv(mid)
                if y is not None and y>=0:lo=mid
                else:hi=mid
            a=lo # derivative nonnegative to here, strict objective improvement if positive
        self.q=tuple(x+a*(y-x) for x,y in zip(self.q,q))
        return self.certificate()

def status(result,obs):
    if not result['Z']:return 'empty_condition'
    if any(not x for x in result['event']):return 'zero_observation'
    return 'finite'

def score_terms(groups,k,wire_bits):
    """Sparse exact log score as integer factor exponents plus binary
    code shift. Complete stopped / censored episodes independent GIVEN
    group context, no assumption same observed set exhaustive."""
    cnt=Counter();state=[]
    if type(wire_bits) is not int or wire_bits<0:raise ValueError('actual code bits')
    shift=-wire_bits
    def factor(a,n):
        nonlocal shift
        for z,m in ((a.numerator,n),(a.denominator,-n)):
            v=(z&-z).bit_length()-1;shift+=v*m;z>>=v
            if z>1:cnt[z]+=m
    for G in groups:
        X=G.results[k];s=status(X,G.O);state.append(s)
        if s!='finite':continue
        for a,n in zip(X['event'],G.O.count):factor(a,n)
        factor(X['Z'],-G.O.total)
    if any(s!='finite' for s in state):return dict(status=tuple(state),finite=False)
    return dict(status=tuple(state),finite=True,factors={x:n for x,n in cnt.items() if n},shift=shift)

def power_terms(terms,wire_bits=0):
    """Exact positive product with real code shift, no exponent materialization."""
    if type(wire_bits) is not int or wire_bits<0:raise ValueError('actual code bits')
    cnt=Counter();shift=-wire_bits
    for f,n in terms:
        if type(n) is not int:raise ValueError('integer factor exponent')
        f=C.frac(f)
        if not n:continue
        if f<=0:
            if f==0 and n>0:return dict(finite=False,reason='zero product')
            raise ValueError('positive rational factor')
        for x,k in ((f.numerator,n),(f.denominator,-n)):
            v=(x&-x).bit_length()-1;shift+=v*k;x>>=v
            if x>1:cnt[x]+=k
    return dict(finite=True,factors={x:n for x,n in cnt.items() if n},shift=shift)

def residual_upper(oracles,wire_bits,max_precision_bits=None,max_exact_product_bits=None):
    """Select a certified bound per independent context, charge global
    code once. Independent upper or joint AM-GM whichever is provably
    tighter; unresolved comparison may use either, still sound."""
    T=[];detail=[]
    for Q in oracles:
        cert=Q.certificate()
        if cert['upper_zero']:return dict(finite=False,reason='proven zero observation')
        A=tuple((u,n) for (l,u),n in zip(Q.P['event_bounds'],Q.O.count));B=cert['terms'];R0=((F(1),1),)
        options=(A,B,R0);w=0
        for i in (1,2):
            if compare_scores(power_terms(options[i]),power_terms(options[w]),max_precision_bits,max_exact_product_bits)['order']==-1:w=i
        T.extend(options[w]);detail.append(dict(method=('independent','coupled_amgm','probability_one')[w],correction=cert['correction'],stationary=cert['stationary']))
    return power_terms(T,wire_bits)|dict(bound_methods=detail)

def prune_against(incumbent,oracles,wire_bits,max_precision_bits=None,max_exact_product_bits=None):
    U=residual_upper(oracles,wire_bits,max_precision_bits,max_exact_product_bits)
    if not U['finite'] and incumbent['finite']:return dict(pruned=True,reason='zero upper',upper=U)
    q=compare_scores(U,incumbent,max_precision_bits,max_exact_product_bits)
    return dict(pruned=q['order']==-1,comparison=q,upper=U)
def compare_scores(a,b,max_precision_bits=None,max_exact_product_bits=None):
    """Strict exact/interval-certified ordering of score ratios. Actual
    full code bits already in shifts. Preserve unresolved under caps."""
    if any(x is not None and (type(x) is not int or x<0) for x in (max_precision_bits,max_exact_product_bits)):raise ValueError('arithmetic caps')
    if not a['finite'] or not b['finite']:
        if a['finite']!=b['finite']:return dict(order=1 if a['finite'] else -1,method='support')
        return dict(order=None,method='both nonfinite')
    D=Counter(a['factors']);D.subtract(b['factors']);D={x:n for x,n in D.items() if n};shift=a['shift']-b['shift']
    if not D:return dict(order=(shift>0)-(shift<0),method='factor cancellation',factors=0)
    bits=(sum(abs(n)*x.bit_length() for x,n in D.items() if n>0),sum(abs(n)*x.bit_length() for x,n in D.items() if n<0))
    # First width from weighted count of multiplication-round exposures,
    # not score values or guessed hardware threshold. Strict endpoint
    # decision always checked, near ties may need more or exact fallback.
    p=max(3,(sum(abs(n) for n in D.values())*2+1).bit_length()+2);attempts=[]
    if max_precision_bits is not None:p=min(p,max_precision_bits)
    while p>=3:
        A=Arithmetic(p);lo=hi=A.one
        for x,n in D.items():
            v=A.power(A.point(x),abs(n))
            if n>0:lo=A.mul(lo,v)
            else:hi=A.mul(hi,v)
        q=A.compare(A.shift(lo,shift),hi);attempts.append(p)
        if q is not None:return dict(order=q,method='directed dyadic',precision_attempts=attempts,factors=len(D),odd_product_bit_upper=bits)
        # Full materialization only if admitted. Otherwise grow precision
        # under an EXPLICIT caller cap; no endless exact-tie rounding.
        if max_exact_product_bits is None or max(bits)<=max_exact_product_bits:break
        if max_precision_bits is None or p>=max_precision_bits:break
        p=min(2*p,max_precision_bits)
    if max_exact_product_bits is not None and max(bits)>max_exact_product_bits:
        return dict(order=None,method='unresolved arithmetic cap',precision_attempts=attempts,factors=len(D),odd_product_bit_upper=bits)
    x=y=1
    for z,n in D.items():
        if n>0:x*=pow(z,n)
        else:y*=pow(z,-n)
    return dict(order=cmp((x,shift),(y,0)),method='exact odd products',precision_attempts=attempts,factors=len(D),odd_product_bit_upper=bits,
                odd_product_bits=(x.bit_length(),y.bit_length()))

def best(groups,wire_bits,max_precision_bits=None,max_exact_product_bits=None):
    if not groups or not wire_bits or any(len(G.results)!=len(wire_bits) for G in groups):raise ValueError('common candidate batch')
    V=[score_terms(groups,k,b) for k,b in enumerate(wire_bits)];history=[];w=None
    for i,a in enumerate(V):
        if not a['finite']:continue
        if w is None:w=i;continue
        q=compare_scores(a,V[w],max_precision_bits,max_exact_product_bits);history.append((i,w,q))
        if q['order']==1:w=i
    if w is None:return dict(status='no finite model',winner=None,scores=V,comparisons=history)
    # Recheck all candidates against final incumbent after any different
    # earlier unresolved. Only return a winner if exact score and index
    # tie-break are certified.
    unresolved=[]
    for i,a in enumerate(V):
        if i==w or not a['finite']:continue
        q=compare_scores(a,V[w],max_precision_bits,max_exact_product_bits);history.append((i,w,q))
        if q['order'] is None or q['order']==1 or q['order']==0 and i<w:unresolved.append(i)
    return dict(status='certified' if not unresolved else 'unresolved',winner=w if not unresolved else None,
                incumbent=w,unresolved=tuple(unresolved),scores=V,comparisons=history)
