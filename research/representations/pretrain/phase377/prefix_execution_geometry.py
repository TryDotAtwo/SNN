"""Actual shape geometry for exact finite stopped-prefix routes.

No source loading or prediction of CPU/GPU time. Count metadata of
the already admitted role snapshot/field plan, not hidden targets.
Distinguish historical recursive Prefix (with value/index cache),
forward residual Field, and general dense-position Backward transfer.
All counts/quotes refer to these implementations, not universal lower
bounds. Full wall/allocator/limb/old-shadow cost is separate.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from math import prod
from jmr_online import nbytes,qbytes

def nat(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative geometry")
    return x

@dataclass(frozen=True)
class TreeUse:
    tree:int
    depth:int
    nodes:int
    maps:tuple # actual distinct additive role map occurrences (record counts)
    direct:int # actual old MassIndex unprojected nonempty map occurrences
    def ready(self,n):return min(n+1,self.depth) # strict prefix cursor
    @property
    def out_degree_upper(self):return min(256,max(0,self.nodes-1))

@dataclass(frozen=True)
class Part:
    length:int
    trees:tuple=() # empty -> literal; actual finite role otherwise

@dataclass(frozen=True)
class Offer:
    template:int
    final:int
    parts:tuple # body plus final literal
    @property
    def gates(self):return len(self.parts)+1 # final done included

@dataclass(frozen=True)
class Shape:
    offers:tuple
    setup_offers:tuple # potential eligible before arbitrary validity exclusion
    exact_positive:bool # every actual positive valid offer, not just potential
    fast:object # True proved all-valid; False actual DFA; None unresolved
    dfa_extent:int # actual full table width, or structural upper
    dfa_states:int # no-hit states or upper
    max_delimiter:int
    map_rows:int # distinct active actual map record counts
    map_char_upper:int # bound by actual tree depths, no raw scan
    legacy_projection_upper:int # only prefix record payload
    root_direct_upper:int
    retained_named:object
    memo_rows:object
    tail_vectors:object
    cached_values:object
    cached_strict:object
    indexed_maps:object
    rendered_words:object
    mode:str
    @property
    def gate_upper(self):return sum(Q.gates for Q in self.offers)
    @property
    def role_tree_launch_upper(self):return sum(len(P.trees)for Q in self.offers for P in Q.parts)
    @property
    def pot_setup_upper(self):
        if self.fast is True:return 0
        # Per physical role/tree/tail occurrence; actual equal interned
        # tail vectors share, so this overbounds distinct memo records.
        return self.dfa_states*sum(T.nodes for Q in self.setup_offers for P in Q.parts for T in P.trees)
    def ready_upper(self,n):
        nat(n)
        # One actual observed suffix per consumed length. A strict
        # literal offset is < literal length, strict trie depth < max.
        return sum(sum(T.ready(n)for T in P.trees)if P.trees else min(n+1,P.length)
                   for Q in self.offers for P in Q.parts)
    def max_render(self):
        return max((sum(max((T.depth for T in P.trees),default=P.length)for P in Q.parts)for Q in self.offers),default=0)
    def setup(self):
        return dict(mode=self.mode,actual_or_possible_positive_offers=len(self.offers),setup_eligible_offers=len(self.setup_offers),exact_positive_offers=self.exact_positive,
            all_valid=self.fast,dfa_extent=self.dfa_extent,nohit_states=self.dfa_states,
            direct_old_root_subtree_visit_upper=self.root_direct_upper,
            all_valid_distinct_map_row_scan_upper=self.map_rows,
            all_valid_distinct_map_char_scan_upper=self.map_char_upper,
            legacy_optional_prefix_projection_payload_upper=self.legacy_projection_upper,
            general_potential_record_upper=self.pot_setup_upper,
            actual_retained_named=self.retained_named,actual_prepared_potential_records=self.memo_rows,
            actual_prepared_tail_vectors=self.tail_vectors,actual_cached_prefix_values=self.cached_values,
            actual_cached_strict_map_keys=self.cached_strict,actual_indexed_maps=self.indexed_maps,
            actual_rendered_words=self.rendered_words,preparation_work_not_wall=True)

def inspect(owner,p,D,*,E=None,P=None,charge=lambda n:None):
    """Actual RoleReader + same frozen role field. E optional prepared
    forward Field, generic Backward Expert, or historical Expert;
    P optional actual Prefix/Cursor wrapper for retained cache sizes.
    No scan of raw map strings or duplicate atom subtree evaluation.
    Caller charges the descriptor scan as planning work.
    """
    from streaming_template_frontier import Field
    from delimiter_template_transfer import Expert as Backward,_bind_phase
    from shared_template_span import Expert as Legacy,Prefix as LegacyPrefix
    D=_bind_phase(owner.M,p,D);F0=owner.F;A=F0.A;M=F0.M;G=owner.M.G
    if F0.A.j!=p or A.G is not G or A.trie is not owner.M.trie or owner.phase!=p:
        raise ValueError("actual same immutable role field geometry")
    emit=[];R={};maps={};root=0;Tmax=max((len(w)for i,w in D),default=0)
    for rid,r in enumerate(F0.roles):
        X=F0.law(rid);Q=[];charge(1)
        for t,V in ((0,((X.gcoef,X.global_atoms),(X.acoef,X.atoms))),(1,((X.dcoef,X.donors),))):
            tree=M.tree(t);m=[];direct=0
            for a,C in V:
                charge(1)
                if not a or not C:continue
                n=len(C);m.append(n);direct+=int(M.D.get((t,id(C)))is None)
                maps[t,id(C)]=(n,tree.depth)
            if m:
                Q.append(TreeUse(t,tree.depth,len(tree.A),tuple(m),direct));root+=direct*len(tree.A)
        R[r]=tuple(Q)
    for k,T in enumerate(G.templates):
        charge(1+len(T.anchors));Q=tuple(R[p,k,j]for j in range(len(T.namespaces)))
        if not A.T[k]or any(not V for V in Q):continue
        C=tuple(x for j,w in enumerate(T.anchors)for x in((Part(len(w)),Part(0,Q[j]))if j<len(Q)else(Part(len(w)),)))
        for d,x in enumerate(A.K):
            charge(1)
            if x:emit.append(Offer(k,d,C+(Part(len(dict(D)[d])if d else 1),)))
    setup=tuple(emit);exact=False;fast=None;extent=states=1+sum(len(w)for i,w in D);named=memo=tails=cv=cs=idx=rendered=None;mode="unprepared"
    if isinstance(E,Field):
        if E.owner is not owner or E.p!=p or E.closed:raise ValueError("actual same streaming plan")
        K={(Q.template,Q.final)for Q in E.offers};exact=True;fast=E.fast;extent=E.extent;states=len(E.states)
        named=E.B.named;memo=len(E.memo);tails=len(E.tails);mode="forward-shared"
        emit=[Q for Q in emit if(Q.template,Q.final)in K]
        if len(emit)!=len(K):raise ArithmeticError("actual complete forward offer geometry")
    elif isinstance(E,Backward):
        if E.M is not owner.M or E.p!=p or E.closed:raise ValueError("actual same backward plan")
        K={(Q.template,Q.final)for Q in E.offers if Q.tail[0][0]};exact=True;fast=None;extent=len(E.A.next);states=len(E.A.states)
        named=E.B.named;mode="backward-dfa";emit=[Q for Q in emit if(Q.template,Q.final)in K]
        if len(emit)!=len(K):raise ArithmeticError("actual complete backward offer geometry")
    elif isinstance(E,Legacy):
        if E.A is not owner.M or E.p!=p:raise ValueError("actual same historical prefix plan")
        mode="legacy-prefix";fast=E.cached is None
        if E.cached is None:
            K={(k,d)for k,T,V in E.offers for d,x in enumerate(E.K)if x and E.T[k]}
            exact=True;emit=[Q for Q in emit if(Q.template,Q.final)in K]
            if len(emit)!=len(K):raise ArithmeticError("actual complete historical offer geometry")
        else:rendered=len(E.cached)
        if isinstance(P,LegacyPrefix):
            if P.E is not E:raise ValueError("actual same historical prefix cache")
            named=P.named;cv=len(P.values);cs=len(P.cache);idx=len(P.index)
    elif E is not None:raise ValueError("actual supported prefix plan")
    n=sum(v[0]for v in maps.values());chars=sum(a*b for a,b in maps.values())
    # Prefix strings of strict lengths 0..depth-1, each named 8+len.
    proj=sum(a*(8*b+b*(b-1)//2)for a,b in maps.values())
    charge(len(maps)+len(emit))
    return Shape(tuple(emit),setup,exact,fast,extent,states,Tmax,n,chars,proj,root,named,memo,tails,cv,cs,idx,rendered,mode)

def forward(S,n,kind):
    """Structural upper for declared one call at actual/maximum
    prefix length n. kind target-read, full-read, advance, or start.
    Start normalizer already prepared. Separate control/lookup counts,
    not homogeneous time or measured CPU/GPU instruction counts.
    """
    nat(n)
    if kind not in("target-read","full-read","advance","start"):raise ValueError("actual prefix call")
    B=S.ready_upper(n)if kind!="start"else 0;G=S.gate_upper if kind in("advance","start")else 0
    A=0;Q=0;direct=0
    for O in S.offers:
        for P in O.parts:
            if not P.trees:
                if kind!="start":A+=min(n+1,P.length)
                continue
            for T in P.trees:
                r=T.ready(n)if kind!="start"else 0
                a=r*(T.out_degree_upper if kind=="full-read"else 1);A+=a
                q=a+int(kind in("advance","start"));Q+=q
                if S.fast is not False:direct+=q*T.direct*T.nodes
    return dict(kind=kind,prefix_length=n,ready_visit_upper=B,candidate_arc_upper=A,
        reached_gate_upper=G,atom_potential_query_upper=Q,
        ready_output_upper=S.ready_upper(0 if kind=="start"else n+1)if kind in("advance","start")else 0,
        shared_old_direct_subtree_visit_upper=direct,
        # Successful general prep computes all no-hit root states and
        # their reachable trie descendants for each actual tail.
        # No eviction except dropping entire plan/fallback.
        new_general_potential_memo_upper=0 if S.mode=="forward-shared"and S.fast is False else None,
        mixed_output_symbols=257 if kind=="full-read"else 1)

def current_frontier(E,V,*,all_arcs=False,charge=lambda n:None):
    """Optional actual current shape scan. Do only when it can change
    selection. Reading actual cursor keys/adjacency lengths, not words.
    Charge this scan in full; no extra inference/target query.
    """
    if V.closed or V.E is not E:raise ValueError("actual live same cursor")
    from streaming_template_frontier import LIT
    K=len(V.R.D);l=a=arcs=0
    if not all_arcs:return dict(ready=K,actual_named=V.named+V.R.named,all_arcs=None)
    for k in V.R.D:
        charge(1)
        if k[0]==LIT:l+=1;arcs+=1
        else:a+=1;arcs+=len(E.M.tree(k[3]).A[k[4]])
    return dict(ready=K,literals=l,atoms=a,candidate_arcs=arcs,actual_named=V.named+V.R.named)

def backward(S,n,kind,*,route=None,cache_misses=None):
    """One historical recursive or generic dense-position exact
    request. Legacy full law may reuse already cached p+(y) values;
    only explicit actual cache-hit certificate removes the replay.
    Generic backward transfer does not have prefix-value caching.
    """
    nat(n)
    if kind not in("advance","target-read","full-read"):raise ValueError("actual prefix call")
    route=S.mode if route is None else route
    if route not in("legacy-prefix","backward-dfa"):raise ValueError("actual backward route")
    m=n+1;k=257 if kind=="full-read"else 1
    if cache_misses is not None and(route!="legacy-prefix"or type(cache_misses)is not int or not 0<=cache_misses<=k):
        raise ValueError("actual current legacy prefix cache miss count")
    misses=k if cache_misses is None else cache_misses
    if not misses:return dict(route=route,kind=kind,prefix_length=n,actual_cache_misses=0,requested_child_cylinders=k,
        dp_control_positions_lower=0,dp_control_positions_upper=0,raw_map_entries_upper=0)
    if route=="legacy-prefix"and S.rendered_words is not None:
        return dict(route=route,kind=kind,prefix_length=n,actual_cache_misses=cache_misses,requested_child_cylinders=k,
            rendered_word_visits_lower=(0 if cache_misses is None else misses*S.rendered_words),rendered_word_visits_upper=misses*S.rendered_words,
            raw_prefix_compare_byte_upper=misses*S.rendered_words*min(m,S.max_render()),dp_control_positions_lower=0,dp_control_positions_upper=0)
    # Every dense offer visits each prefix position for each body
    # component and final check. Legacy recursion visits only reached
    # (component,prefix-position) states, hence no same mandatory grid.
    C=sum(len(Q.parts)for Q in S.offers)
    lower=k*C*(m+1)if route=="backward-dfa"and S.exact_positive else 0
    upper=misses*(m+1)*(C+(len(S.offers)if route=="legacy-prefix"else 0))
    paths=entries=chars=align=0
    for O in S.offers:
        for P in O.parts:
            if not P.trees:chars+=2*P.length;continue
            for T in P.trees:
                r=sum(T.maps)
                if route=="legacy-prefix":
                    # Direct exact atom mass for all candidate lengths;
                    # strict prefix may scan complete map on a miss.
                    align+=len(T.maps)*(m+1);entries+=r;chars+=r*T.depth+len(T.maps)*(m+1)*m
                else:
                    # Persistent trie matches vs direct donor scan;
                    # strict transfer on an uncached key can scan all.
                    if T.tree==0:paths+=2*len(T.maps)*min(m,T.depth)
                    # Optional CountView projection may refuse and
                    # shed its trie; matches then scans the map too.
                    # Without a live per-map view certificate quote
                    # both possible match and strict direct passes.
                    entries+=2*r;chars+=r*min(m,T.depth)+2*r*T.depth
    return dict(route=route,kind=kind,prefix_length=n,actual_cache_misses=cache_misses,requested_child_cylinders=k,
        dp_control_positions_lower=lower,dp_control_positions_upper=upper,
        exact_atom_candidate_map_lookups_upper=misses*(m+1)*align,trie_match_steps_upper=misses*(m+1)*paths,
        raw_map_entries_upper=misses*(m+1)*entries,raw_compare_or_suffix_char_operands_upper=misses*((m+1)*chars+m),
        actual_strict_map_cache_hits_unresolved=True,actual_rational_cost_unresolved=True,python_slice_hash_dfa_failure_cost_separate=True)

def cursor_payload_quote(S,n,bits,*,current_named=0):
    """Named ready/gate metadata + reduced rational slots upper in
    specified streaming Field. NOT complete peak: memo/tail/old state,
    map traversal scratch, unreduced bigint temporaries and allocator
    require separate actual admission. Unknown does not exclude law."""
    nat(n);nat(bits);nat(current_named)
    if not bits:raise ValueError("actual positive reduced limb cap")
    limb=max(1,(bits+7)//8)
    m=max((max((T.nodes for Q in S.offers for P in Q.parts for T in P.trees),default=0),
           len(S.offers),max((len(Q.parts)for Q in S.offers),default=0),S.max_render(),n+1))
    word=8+nbytes(m)
    R=24+5*word+4*limb;G=24+2*word+4*limb+16+2*nbytes(m)
    new=S.ready_upper(n+1)*R+S.gate_upper*G+64+6*limb
    return dict(current_named=current_named,new_cursor_gate_payload_upper=new,
                coexistent_cursor_gate_payload_upper=current_named+new,
                complete_peak_upper=None,scope="named reduced slots only")

