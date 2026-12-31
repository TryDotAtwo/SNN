"""Resource-scoped exact local marginal-MAP vs global ADD fallback.
Inputs are exact complete event likelihood roots, not latent factors
whose sum/max order might be wrong."""
from time import perf_counter
from fractions import Fraction as F
from latent_capture_factor import cap,Refused
from latent_symbolic_decision import Arena,lift_positive
from latent_symbolic_mdl import likelihood,maximize,ScoreCompare
from parameter_map_ve import Work,inspect,plan,eliminate,replay,Score
def copy_roots(A,R,B):
    at={};V=A.reachable(tuple(r for r,n,s in R))
    for i in V:
        g,x=A.N[i];at[i]=B.const(x)if g==A.n else B.node(g,tuple(at[j]for j in x))
    return B,tuple((at[r],n)for r,n,s in R),len(V)
def global_solve(A,info,fixed,*,max_nodes=None,max_apply=None,max_dp_nodes=None,max_product_width=None,compare=None):
    R,D,B,meta=info;t=perf_counter();S=None;clone=0;cap(max_product_width)
    cheap=tuple(min(v,key=lambda j:(B[g][j],j))for g,v in enumerate(D))
    if max_product_width is not None and meta['global_product_width_upper']>max_product_width:
        return dict(certified=False,reason="conservative global rational width admission",assignment=cheap,fee_bytes=fixed+sum(B[g][j]for g,j in enumerate(cheap)),score_known=False,route='global_ADD',seconds=perf_counter()-t)
    try:
        S=Arena(A.D,max_nodes=max_nodes,max_apply=max_apply);S,E,clone=copy_roots(A,R,S);L=likelihood(S,E)
        z=maximize(S,L,B,fixed,allowed=D,compare=compare,max_dp_nodes=max_dp_nodes)
        d=z['assignment'];w=replay(A,R,d,fixed,B)
        if bool(w)!=z['positive']or fixed+sum(B[g][j]for g,j in enumerate(d))!=z['fee_bytes']:raise RuntimeError("global assignment/fee")
        if w is not None:
            # Direct authority actual rational score already materialized.
            p=F(1)
            for n,e in w.powers:p*=F(n)**e
            if p!=z['mass']:raise RuntimeError("global score replay")
        return dict(**z,powers=()if w is None else w.powers,score_known=True,route='global_ADD',copied_source_nodes=clone,arena=S.report(),seconds=perf_counter()-t)
    except Refused as e:return dict(certified=False,reason=str(e),assignment=cheap,fee_bytes=fixed+sum(B[g][j]for g,j in enumerate(cheap)),score_known=False,route='global_ADD',copied_source_nodes=clone,arena=None if S is None else S.report(),seconds=perf_counter()-t)
def solve(A,events,fees,fixed=0,allowed=None,*,route='auto',work=None,compare=None,allow_global=True,
          max_global_nodes=None,max_global_apply=None,max_global_dp_nodes=None,max_global_product_width=None,global_compare=None):
    if route not in ('auto','VE','global_ADD')or type(fixed)!=int or fixed<0:raise ValueError("route / actual fixed fee")
    t=perf_counter();E=tuple(events);I=inspect(A,E,allowed,fees);R,D,B,meta=I;P=plan((s for r,n,s in R),D);W=Work()if work is None else work
    for x in (max_global_nodes,max_global_apply,max_global_dp_nodes,max_global_product_width):cap(x)
    admissible_global=allow_global and(max_global_product_width is None or meta['global_product_width_upper']<=max_global_product_width)
    local=W.icap is None or P['initial_cells']<=W.icap-W.cells
    # Structural rule: a strictly smaller dense factor peak than joint
    # domain warrants local scope route when preparation fits. Otherwise
    # preserve existing exact DD sharing. No runtime optimality claim.
    if route=='auto':first='VE'if local and(P['dense_peak_factor_rows']<P['full_domain_assignments']or not admissible_global)else 'global_ADD'if admissible_global else 'VE'
    else:first=route
    ledger=[]
    def run(which):
        if which=='VE':
            z=eliminate(A,E,B,fixed,D,W,compare,inspected=I,planned=P);z['route']='VE';return z
        if not admissible_global:return dict(certified=False,reason='global alternative not admitted',route='global_ADD',assignment=None,score_known=False)
        return global_solve(A,I,fixed,max_nodes=max_global_nodes,max_apply=max_global_apply,max_dp_nodes=max_global_dp_nodes,max_product_width=max_global_product_width,compare=global_compare)
    z=run(first);ledger.append(z)
    if not z['certified']and route=='auto':
        nxt='global_ADD'if first=='VE'else 'VE'
        if(nxt=='global_ADD'and admissible_global)or(nxt=='VE'and local):
            v=run(nxt);ledger.append(v)
            if v['certified']or(z.get('assignment')is None and v.get('assignment')is not None):z=v
    return dict(result=z,attempts=tuple(ledger),prepared_inspection=meta,route_plan=P,seconds=perf_counter()-t)
def from_positive_roots(C,primitive_choices,observations,roots,*,max_nodes=None,max_apply=None):
    """Actual raw typed grammar joint J/Z circuit → local event ADDs.
    primitive_choices maps circuit key to tuple exact coefficient option
    values with group ID; no product of whole observation likelihoods.
    Caller must declare independent frame/reset observations or pass one
    complete tape likelihood as a single factor.
    """
    from typed_interface_forest import event_dd
    D=tuple(primitive_choices[0]);values=primitive_choices[1];observations=tuple(observations);roots=tuple(roots)
    if len(observations)!=len(roots)or set(values)!=set(C.vars):raise ValueError('complete raw roots / primitive choices')
    A=Arena(D,max_nodes,max_apply);V=lift_positive(C,A,{k:A.leaf(g,tuple(v))for k,(g,v)in values.items()})
    return A,tuple((event_dd(A,V[z],V[j],o),o.n)for (z,j),o in zip(roots,observations))

def causal_prefix_factors(A,prefixes,stop=None):
    """Exact likelihood product for ONE continuous observed tape.
    Input roots are actual model prefix masses incl initial mass;
    optional stop is complete stopped word mass. Do not use unrelated
    frame marginals. Impossible prior prefix gets neutral score factor
    1 (NOT an actual conditional prediction), preceding zero kills product.
    """
    P=tuple(prefixes)
    if not P:raise ValueError("initial prefix mass")
    if stop is not None:P=P+(stop,)
    E=[]
    def prob(r):
        if type(r)!=int or not 0<=r<len(A.N)or any(not 0<=A.N[i][1]<=1 for i in A.reachable((r,))if A.head(i)==A.n):raise ValueError("proper prefix mass")
    for r in P:prob(r)
    if P[0]!=A.one:E.append((P[0],1))
    for a,b in zip(P,P[1:]):
        # Positive/zero rejected by exact Arena.div; all reachable
        # terminal ratios verified <=1, so prefix monotonicity exact.
        r=A.add(A.div(b,a),A.eq(a,A.zero));prob(r);E.append((r,1))
    return tuple(E)
