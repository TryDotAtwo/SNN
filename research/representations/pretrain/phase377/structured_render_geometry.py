"""Actual multi-donor stopped identity/form renderer cost geometry.

Separate semantic identity factor support, conditional explicit forms
or all-path parser×selector×prefix product, and outer anchored chain.
No raw loader, no materialized gold target, no assumed independence.
Combinatorial quote upper beyond caller's arithmetic cap is UNKNOWN, never
a proof resource exclusion or truncated support.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from joint_ticket_selector import Bound

def nat(x):
    if type(x)is not int or x<0:raise ValueError("actual nonnegative form geometry")
    return x

def product_bound(A,cap):
    z=1
    for x in A:
        if x==0:return 0
        if x is None:z=None;continue
        nat(x)
        if z is not None:z=None if z>cap//x else z*x
    return None if z is not None and z>cap else z

def add_bound(A,cap):
    z=0
    for x in A:
        if x is None:return None
        nat(x)
        if x>cap-z:return None
        z+=x
    return z

def choose_bound(n,k,cap,charge=lambda n:None):
    if k>n:return 0
    k=min(k,n-k);z=1
    for j in range(1,k+1):
        charge(1);z=z*(n-j+1)//j
        if z>cap:return None
    return z if z<=cap else None

def prefix_subsets(n,k,cap,charge=lambda n:None):
    # Sum binomial(n,j) over j<=k; stop when actual geometry quote
    # integer cannot be represented/admitted. No output truncation.
    z=t=1
    for j in range(1,min(n,k)+1):
        charge(1);t=t*(n-j+1)//j
        if t>cap-z:return None
        z+=t
    return z if z<=cap else None

def power_bound(base,exponent,cap):
    # Exact nonnegative integer power if <= cap, with logarithmic
    # repeated squaring and saturation, no enormous intermediary.
    z=1;x=base;e=exponent
    while e:
        if e&1:
            z=product_bound((z,x),cap)
            if z is None:return None
        e>>=1
        if e:x=product_bound((x,x),cap)
    return z if z<=cap else None

@dataclass(frozen=True)
class Product:
    source_bytes:int
    role_states:int
    selector_states:int
    physical_atoms:int
    holes:int
    polynomial_degree:int # every consumed descriptor edge nonempty
    selector_action_upper:object
    full_collect_tuple_upper:object # includes incomplete prefixes
    accepted_shape_tuple_upper:object
    actual_shape_polynomial_terms:int
    required_selector:bool
    def prefix(self,n,cap):
        nat(n)
        # State (source position,role state,selector state,selected
        # hole count,matched raw prefix position including strict N+1).
        q=product_bound((self.role_states,self.selector_states,self.holes+1,n+2),cap)
        live=product_bound((self.source_bytes+1,q),cap)
        edge=self.source_bytes*(self.source_bytes+1)//2+self.physical_atoms
        visits=product_bound((q,edge,self.selector_action_upper),cap) # yielded selector action upper
        return dict(product_state_records_upper=live,
            coefficient_slots_upper=product_bound((live,self.polynomial_degree+1),cap),
            base_candidate_edge_visits_upper=product_bound((q,edge),cap),
            selector_actions_upper=visits,
            positive_scale_merge_coefficient_slots_upper=product_bound((2,add_bound((visits,q),cap),self.polynomial_degree+1),cap),
            actual_parser_feature_dispatch_cost_separate=True,
            actual_bigint_limb_cost_separate=True)
    def collect(self,cap):
        # ProductRow.values calls full Projector.collect over ALL
        # selector output shapes before filtering one required row.
        # The accepted shape tuple bound alone is NOT its prep bound.
        q=product_bound((self.role_states,self.selector_states,self.full_collect_tuple_upper),cap)
        edge=self.source_bytes*(self.source_bytes+1)//2+self.physical_atoms
        live=product_bound((self.source_bytes+1,q),cap)
        h=min(self.physical_atoms,self.source_bytes)
        return dict(full_collect_state_records_upper=live,
            full_collect_selector_actions_upper=product_bound((q,edge,self.selector_action_upper),cap),
            full_collect_coefficient_slots_upper=product_bound((live,self.polynomial_degree+1),cap),
            full_collect_output_rows_upper=self.full_collect_tuple_upper,
            full_collect_output_gap_char_upper=product_bound((self.full_collect_tuple_upper,self.source_bytes),cap),
            full_collect_table_named_cells_upper=product_bound((self.full_collect_tuple_upper,5+4*h+self.source_bytes+self.polynomial_degree+1),cap),
            actual_accepted_shape_tuple_upper=self.accepted_shape_tuple_upper,
            whole_table_then_filter=True)

def product_shape(R,cap,*,action_upper=None,charge=lambda n:None):
    from identity_form_render_poly import ProductRow
    from identity_form_projection import Projection,Required,Selector
    if not isinstance(R,ProductRow)or R.closed:raise ValueError("actual live all-path form product row")
    R.X.check();J=R.X.J;P=J.P;C=J.C;S=J.S;N=C.n;m=len(C.edges);k=len(R.shape);q=1 if P.fast else len(P.M.rows)
    if type(S)is Projection:a=1
    elif type(S)is Required:a=2
    elif isinstance(S,Selector):
        # Arbitrary action callback may yield repeated action tickets.
        # A finite state count alone does NOT bound its emitted actions.
        a=None if action_upper is None else nat(action_upper)
    else:raise ValueError("actual decoded form selector")
    if isinstance(S,Required):
        allout=prefix_subsets(m,len(S.required),cap,charge)
        if len(S.required)!=k:raise ValueError("actual required selection shape")
    else:
        # Each physical atom edge can be absent or selected once with
        # a subset of actual role labels. Nonoverlap/order further
        # restricts support; count is only a safe upper.
        allout=power_bound(2,P.M.types*m,cap)
    accept=choose_bound(m,k,cap,charge)
    return Product(N,q,S.states,m,k,0 if P.mark is None else N,a,allout,accept,len(R.poly),isinstance(S,Required))

@dataclass(frozen=True)
class Explicit:
    forms:int
    holes:int
    gap_chars:int
    tagged_nodes_upper:int
    actual_trie_nodes:object
    trie_attempted:bool
    def scan(self,replacement_chars,cap):
        n=self.actual_trie_nodes if self.actual_trie_nodes is not None else self.tagged_nodes_upper
        # Direct sum actual 1+raw rendered length per finite form,
        # trie visits each tagged node/edge once + SEP comparisons.
        return dict(direct_render_visits=add_bound((self.forms,self.gap_chars,product_bound((self.forms,replacement_chars),cap)),cap),
            trie_node_visits_upper=n,trie_edge_visits_upper=max(0,n-1),
            sep_compare_chars_upper=product_bound((self.forms,replacement_chars),cap),
            optional_trie_build_upper=self.tagged_nodes_upper if not self.trie_attempted else 0)

@dataclass(frozen=True)
class Slot:
    variable:int
    states:tuple # (actual physical state ID, row descriptor identity, replacement length)
    max_forms:object
    @property
    def extent(self):return len(self.states)

@dataclass(frozen=True)
class Geometry:
    variables:tuple
    factors:tuple # (actual variable scope, positive directed rows)
    slots:tuple
    rows:tuple
    assignment_upper:object
    direct_render_paths_upper:object
    direct_values_starts_upper:tuple
    chain:bool
    alphabet:int
    cap:int
    retained_factor_rows:int
    retained_named_cells:object
    def prefix(self,n):
        nat(n);cap=self.cap;N=n;slots=self.slots
        if not self.chain:
            chain=None
        else:
            calls=[];fr=[];products=[];explicit=[];single=[]
            for S in slots:
                c=product_bound((N+1,S.extent),cap);calls.append(c)
                fr.append(product_bound((N+1,N+1,S.extent),cap))
                # One scan per actual (active start,state). No
                # assumption on actual reachable positions/identities.
                for _,j,w in S.states:
                    R=self.rows[j]
                    if isinstance(R,Product):
                        p=R.prefix(N,cap);single.append({k:x for k,x in p.items()if k.endswith("_upper")})
                        products.append({k:product_bound((N+1,x),cap)for k,x in p.items()
                                         if k.endswith("_upper")})
                    else:
                        p=R.scan(w,cap)
                        # Build cost separately (once per actual row,
                        # not once per state/start); only scan geometry.
                        explicit.append({k:product_bound((N+1,x),cap)for k,x in p.items()
                                         if k!="optional_trie_build_upper"})
            chain=dict(scan_calls_upper=add_bound(calls,cap),position_factor_rows_upper=add_bound(fr,cap),
                full_augmented_assignment_upper=product_bound((self.assignment_upper,power_bound(N+1,len(slots)+1,cap)),cap),
                product_scan_uppers=_combine(products,cap),explicit_scan_uppers=_combine(explicit,cap),
                single_product_scan_upper=_maxima(single),cumulative_scan_geometry_not_peak=True)
        # Full path count excludes hidden direct collection cost;
        # explicit values replay vs all-path collect separately.
        collect=[];explicit_direct=[];unknown_starts=False
        for S,c in zip(slots,self.direct_values_starts_upper):
            if c is None:unknown_starts=True
            for _,j,w in S.states:
                R=self.rows[j]
                if isinstance(R,Product):
                    p=R.collect(cap)
                    collect.append({k:product_bound((c,x),cap)for k,x in p.items()if k.endswith("_upper")})
                else:
                    v=R.scan(w,cap)["direct_render_visits"]
                    explicit_direct.append({"direct_form_render_visits_upper":product_bound((c,v),cap)})
            # Summing c over all states overbounds actual starts with
            # a single chosen state, never assumes equal frequencies.
        return dict(prefix_length=N,chain=chain,direct=dict(
            joint_identity_assignments_upper=self.assignment_upper,
            rendered_path_upper=self.direct_render_paths_upper,
            values_iterator_starts_upper=self.direct_values_starts_upper,
            product_full_collect_uppers=_combine(collect,cap),
            explicit_replay_uppers=_combine(explicit_direct,cap),
            unknown_starts=unknown_starts),
            factor_join_and_operation_compute_price_separate=True,
            quote_overflow_is_unknown_not_exclusion=True)
    def full_law(self,n):
        nat(n);return dict(requested_children=self.alphabet,denominator_prefix_length=n,
            each_child=self.prefix(n+1),denominator=None if not n else self.prefix(n),
            # Actual implementation invokes mass for each child; a
            # reusable plan/cache is allowed only if actual owner exposes it.
            repeated_child_calls=self.alphabet)
    def setup(self):
        return dict(actual_factor_rows=self.retained_factor_rows,actual_role_rows=len(self.rows),
            actual_valid_slot_states=sum(S.extent for S in self.slots),
            explicit_optional_trie_node_upper=add_bound((R.tagged_nodes_upper for R in self.rows if isinstance(R,Explicit)and not R.trie_attempted),self.cap),
            retained_named_cells=self.retained_named_cells,raw_law_support_domain_complete=True)

def _maxima(A):
    A=tuple(A);K={k for d in A for k in d};return {k:(None if any(d.get(k,0)is None for d in A)else max(d.get(k,0)for d in A))for k in K}

def _combine(A,cap):
    A=tuple(A)
    return {k:add_bound((d.get(k,0)for d in A),cap)for k in {k for d in A for k in d}}

def inspect(G,cap,*,charge=lambda n:None,selector_action_upper=None):
    """Actual already prepared Generator, source-correlated factors
    unchanged. Scan state/row lengths only, dedup identical row objects.
    cap bounds geometry arithmetic, NOT model or output acceptance.
    This optional planning work itself charged; no form enumeration.
    """
    from structured_render_factor import Generator,FormRow
    from identity_form_render_poly import ProductRow
    nat(cap)
    if not isinstance(G,Generator):raise ValueError("actual prepared stopped render factor source")
    G._check();rows=[];ids={};slots=[]
    for v in G.vars:
        S=G.slots[v];A=[];M=0;unknown=False
        charge(len(S.states))
        for a,(I,R,W)in S.states.items():
            if R.closed:raise ValueError("actual live conditional form row")
            if not R.den[1]:continue
            j=ids.get(id(R))
            if j is None:
                j=len(rows)
                if isinstance(R,FormRow):
                    n=len(R.rows);g=0
                    for x in R.rows:charge(1+len(x));g+=sum(map(len,x))
                    d=Explicit(n,len(R.shape),g,1+g+n*len(R.shape),None if R.trie is None else len(R.trie.nodes),R.tried)
                elif isinstance(R,ProductRow):
                    q=selector_action_upper(R)if callable(selector_action_upper)else selector_action_upper
                    d=product_shape(R,cap,action_upper=q,charge=charge)
                else:raise ValueError("actual supported conditional form row")
                rows.append(d);ids[id(R)]=j
            d=rows[j];z=d.forms if isinstance(d,Explicit)else d.accepted_shape_tuple_upper
            if z is None:unknown=True
            else:M=max(M,z)
            A.append((a,j,sum(map(len,W))))
        slots.append(Slot(v,tuple(A),None if unknown else M))
    factors=tuple((f.scope,len(f.rows))for f in G.F);charge(len(factors)+len(rows)+len(slots))
    # Every complete natural join assignment corresponds to a tuple
    # of one row from each original factor; injection even with
    # hidden variables and repeated aliases. No domain independence.
    assignment=0 if not G.den[1]else product_bound((n for _,n in factors),cap)
    starts=[];z=assignment
    for S in slots:
        starts.append(z);z=product_bound((z,S.max_forms),cap)
    chain=bool(G.chain and G.max_output is None)
    return Geometry(tuple(G.vars),factors,tuple(slots),tuple(rows),assignment,z,tuple(starts),chain,
        257 if G.alphabet is None else len(G.alphabet),cap,sum(n for _,n in factors),G.L.live)

