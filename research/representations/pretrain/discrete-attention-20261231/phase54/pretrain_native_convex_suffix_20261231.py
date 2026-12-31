"""Exact convex suffix-law compiler for a finite positive byte kernel.
Retain all old extreme distributions, not the minimum arbitrary latent
automaton with new possible state laws."""
from fractions import Fraction as F
from collections import defaultdict
from time import perf_counter
import pretrain_native_resource_series_20261231 as E
import pretrain_native_convex_kernel_20261231 as K
import pretrain_native_convex_lp_20261231 as L

class Gram:
    """Memoized positive pair contractions; old successors strictly
    precede their parents. Each path pair sharing a raw word contributes
    once. No explicit raw support needed."""
    def __init__(self,C,max_pairs=None,max_ops=None):
        self.C=C;self.M={};self.max_pairs=max_pairs;self.L=E.Ledger(max_ops);self.count=0;self.terms=0;self.hits=0;self.peak_stack=0
        if max_pairs is not None and (type(max_pairs)is not int or max_pairs<0):raise ValueError('pair cap')
    def key(self,i,j):return (i,j) if i<=j else (j,i)
    def dot(self,i,j):
        q=self.key(i,j)
        if q in self.M:self.hits+=1;return self.M[q]
        C=self.C;stack=[]
        def push(k):
            if self.max_pairs is not None and self.count>=self.max_pairs:raise E.Limit('Gram pair+pending cap')
            self.count+=1;i,j=k;a=C.B[i];b=C.B[j]
            if a!=b or a==K.STOP:self.M[k]=F(int(a==b));return
            I=((self.key(u,v),p,r) for u,p in C.rows[i].items() for v,r in C.rows[j].items())
            stack.append([k,I,F(0),None]);self.peak_stack=max(self.peak_stack,len(stack))
        push(q)
        while stack:
            z=stack[-1]
            if z[3] is not None:
                k,p,r=z[3];z[3]=None;self.L.tick(3,'positive_pair_term');z[2]+=p*r*self.M[k];continue
            try:k,p,r=next(z[1])
            except StopIteration:self.M[z[0]]=z[2];stack.pop();continue
            z[3]=k,p,r;self.terms+=1
            if k in self.M:self.hits+=1
            else:push(k)
        return self.M[q]
    def norm(self,row):
        v=F(0);a=tuple(sorted(row.items()))
        for j,(i,x) in enumerate(a):
            q=self.dot(i,i);self.L.tick(3,'gram_norm');v+=x*x*q
            for k,y in a[:j]:
                q=self.dot(i,k);self.L.tick(4,'gram_norm');v+=2*x*y*q
        if v<0:raise ArithmeticError('Gram exact norm')
        return v
    def report(self):
        return dict(pairs=len(self.M),discovered=self.count,applicable_terms=self.terms,cache_hits=self.hits,peak_pending_stack=self.peak_stack,
            pair_numeric_index_bits=sum(max(1,i.bit_length())+max(1,j.bit_length())+E.width(w) for (i,j),w in self.M.items()),arithmetic=self.L.report())

class Convex:
    """Exact elimination in a declared finite set of old source laws.
    Each removed state has a verified positive normalized mixture of
    remaining states. Fully tested survivors are the distinct extreme
    points of the original convex hull. Arbitrary fresh hidden-state
    realizations and minimum wire not covered."""
    def __init__(self,C,*,backend='auto',max_map_records=None,max_gram_pairs=None,max_gram_ops=None,max_lp_records=None,max_pivots=None):
        t=perf_counter();self.C=C;self.complete=False;self.reason=None;self.pivots=0;self.lp=[];self.removed={};self.extreme_tests=0;self.duplicate=0;self.prefilter=0;self.candidate_records=0
        if any(x is not None and (type(x)is not int or x<0) for x in (max_map_records,max_gram_pairs,max_gram_ops,max_lp_records,max_pivots)):raise ValueError('caps')
        if backend not in ('auto','map','gram'):raise ValueError('backend')
        d=C.n*(C.n+1)//2;bound=C.path_bound(max_map_records if max_map_records is not None else d)
        self.path_bound=bound;self.bound_saturation=(max_map_records if max_map_records is not None else d)
        if backend=='auto':backend='map' if bound<=self.bound_saturation else 'gram'
        self.backend=backend;self.maps_stats=None;self.gram=None;self.M=None;self.live=set(range(C.n))
        try:
            if backend=='map':self.M,_,self.maps_stats=C.maps(max_map_records)
            else:self.gram=Gram(C,max_gram_pairs,max_gram_ops)
            groups=defaultdict(set)
            for i,b in enumerate(C.B):groups[b].add(i)
            for i in sorted(range(C.n),key=lambda i:(-C.height[i],i)):
                if i not in self.live:continue
                r=tuple(sorted(j for j in groups[C.B[i]]&self.live if j!=i and C.height[j]<=C.height[i]))
                if self.M is not None:r=tuple(j for j in r if self.M[j].keys()<=self.M[i].keys())
                self.candidate_records+=len(r)
                if not r:self.prefilter+=1;continue
                if self.M is not None:
                    # Exact duplicate and necessary coordinate bounds.
                    same=next((j for j in r if self.M[i]==self.M[j]),None)
                    if same is not None:self.duplicate+=1;self.live.remove(i);self.removed[i]={same:F(1)};continue
                    K0=tuple(sorted(self.M[i]))
                    A=tuple(tuple(self.M[j].get(w,F(0)) for j in r) for w in K0);b=tuple(self.M[i][w] for w in K0)
                else:
                    G=self.gram;s=G.dot(i,i);same=None
                    for j in r:
                        if s+G.dot(j,j)==2*G.dot(i,j):same=j;break
                    if same is not None:self.duplicate+=1;self.live.remove(i);self.removed[i]={same:F(1)};continue
                    # Orthogonality to target and all candidate laws
                    # is sufficient for their residual in joint span.
                    K0=(i,)+r
                    A=tuple(tuple(G.dot(k,j) for j in r) for k in K0);b=tuple(G.dot(k,i) for k in K0)
                if any(x<min(row) or x>max(row) for row,x in zip(A,b)):self.prefilter+=1;continue
                # Normalization row redundant mathematically for exact
                # distribution equality, kept explicit in feasibility.
                Q=L.PhaseOne(A+((F(1),)*len(r),),b+(F(1),),max_records=max_lp_records,
                    max_pivots=None if max_pivots is None else max_pivots-self.pivots)
                self.lp.append(Q.report());self.pivots+=Q.pivots
                if Q.feasible is None:raise E.Limit(Q.reason)
                if not Q.feasible:self.extreme_tests+=1;continue
                z={r[j]:v for j,v in Q.solution.items()}
                if self.M is None:
                    q={i:F(1)};q.update({j:-v for j,v in z.items()})
                    if self.gram.norm(q):raise ArithmeticError('convex Gram witness')
                else:
                    o={}
                    for j,w in z.items():
                        for u,v in self.M[j].items():K.add(o,u,w*v)
                    if o!=self.M[i]:raise ArithmeticError('convex raw witness')
                if sum(z.values(),F(0))!=1 or any(v<0 for v in z.values()):raise ArithmeticError('convex normalization')
                self.live.remove(i);self.removed[i]=z
            self.complete=True
        except E.Limit as e:self.reason=str(e)
        # Each removed decomposition only used survivors on its own
        # removal step. Expand in reverse chronology into final basis.
        rep={i:{i:F(1)} for i in self.live}
        for i,row in reversed(tuple(self.removed.items())):
            o={}
            for j,w in row.items():
                for k,v in rep[j].items():K.add(o,k,w*v)
            rep[i]=o
        self.rep=tuple(rep[i] for i in range(C.n))
        self.model,self.at=C.replace(self.rep);self.deployed,self.trim=self.model.trim()
        self.seconds=perf_counter()-t
    def interface_wire(self):
        """Price actual original state→extreme mixture map separately
        if all old named state laws (not merely root) remain queried."""
        import pretrain_native_relative_kernel_20261231 as W
        import pretrain_native_recursive_program_20261231 as R
        o=bytearray(b'CSI1'+W.uint(len(self.rep)))
        for d in self.rep:
            p=tuple(sorted((self.at[i],v) for i,v in d.items()))
            o+=W.uint(len(p))
            for k,(i,v) in enumerate(p):o+=W.uint(i)+(R.rational(v) if k+1<len(p) else b'')
        return bytes(o)
    def report(self):
        return dict(backend=self.backend,complete_extreme_basis=self.complete,reason=self.reason,
            path_record_upper_or_saturation=self.path_bound,path_bound_cap=self.bound_saturation,old_states=self.C.n,
            final_basis_states=len(self.live),removed_states=len(self.removed),duplicates=self.duplicate,
            nontrivial_convex=len(self.removed)-self.duplicate,retained_exact_infeasible_LP=self.extreme_tests,necessary_prefilter_rejections=self.prefilter,
            candidate_records_visited=self.candidate_records,LP_attempts=len(self.lp),LP_pivots=self.pivots,
            LP_named_scalar_ops=sum(x['named_scalar_ops'] for x in self.lp),max_tableau_records=max((x['tableau_records'] for x in self.lp),default=0),
            maps=self.maps_stats,gram=None if self.gram is None else self.gram.report(),
            interface_map_records=sum(map(len,self.rep)),interface_wire_bytes=len(self.interface_wire()),
            bank=self.model.report(),root_only=self.deployed.report(),seconds=self.seconds)
