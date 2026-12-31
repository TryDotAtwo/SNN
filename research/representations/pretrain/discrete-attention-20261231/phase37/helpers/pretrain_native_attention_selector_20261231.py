"""Prior-free admission/selector for exact attention state representations.
Compares complete conservative rational-operation upper bounds over a
declared operation plan, including build and edits; structural record
caps, shared source metadata, query cache and actual wall/bit ledger.
Not a physical performance oracle or universally optimal circuit search.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
from fractions import Fraction as F
from math import prod
from time import perf_counter
import pretrain_native_attention_tensor_20261231 as T
import pretrain_native_attention_backends_20261231 as B

def rf(a,b):return a*b*(2*min(a,b)+1)
def red(r,n,m):
    # Dense upper for exact sparse-skip rank and matrix product kernels.
    d=len(n)
    if not d:return 0
    z=0
    for i,a in enumerate(n):
        x,y=r[i:i+2];z+=rf(a*x,y)
        z+=2*y*y*(n[i+1]*r[i+2] if i+1<d else m)
    z+=rf(r[-1],m)+2*n[-1]*r[-2]*r[-1]*r[-1]
    for i in range(d-1,0,-1):
        z+=rf(r[i],n[i]*r[i+1])+2*n[i-1]*r[i-1]*r[i]*r[i]
    return z
@dataclass(frozen=True)
class S:
    n:tuple
    r:tuple
    exp:tuple
    bound:int
    def records(self,m):
        return sum(a*x*y for a,x,y in zip(self.n,self.r,self.r[1:]))+self.r[-1]*m if self.bound else 0
def shrink(n,r,m,b):
    if not b:return (0,)*(len(n)+1)
    return (1,)+tuple(min(r[i],prod(n[:i]),m*prod(n[i:]),b) for i in range(1,len(n)+1))
def empty(d):return S((0,)*d,(0,)*(d+1),(0,)*d,0)
def plus(a,b,m):
    if not a.bound:return b,0,0
    if not b.bound:return a,0,0
    n=tuple(min(x+y,2*max(e,f)+1) for x,y,e,f in zip(a.n,b.n,a.exp,b.exp));r=(1,)+tuple(x+y for x,y in zip(a.r[1:],b.r[1:]));exp=tuple(max(x,y) for x,y in zip(a.exp,b.exp));bound=min(a.bound+b.bound,prod(n))
    x=S(n,r,exp,bound);return S(n,shrink(n,r,m,bound),exp,bound),red(r,n,m) if n else m,x.records(m)
def times(a,b,m):
    if not a.bound or not b.bound:return empty(len(a.n)),0,0
    exp=tuple(x+y for x,y in zip(a.exp,b.exp));n=tuple(min(x*y,2*e+1) for x,y,e in zip(a.n,b.n,exp));r=tuple(x*y for x,y in zip(a.r,b.r));bound=min(a.bound*b.bound,prod(n))
    z=(1+3*(m-1))*a.r[-1]*b.r[-1]
    for i,(x,y) in enumerate(zip(a.n,b.n)):z+=2*x*y*a.r[i]*a.r[i+1]*b.r[i]*b.r[i+1]
    z+=red(r,n,m)
    return S(n,shrink(n,r,m,bound),exp,bound),z,S(n,r,exp,bound).records(m)

def tt_profiles(A,roots):
    """Known structural rank upper, prices for same implemented TT compiler.
    No speculation about actual cancellations or unknown coordinate order."""
    out={};local={};peak={}
    for i in A.traverse(roots):
        N=A.nodes[i];d=A.d;m=A.m
        if N.kind=='literal':
            if not N.bound:z=empty(d);w=0;p=0
            else:
                # Sparse successive factor, actual suffix+channel support
                # column counts and rank bounds at each prefix cut.
                pref=(1,)+tuple(len({k[:j] for k,v in N.arg}) for j in range(1,d+1))
                cols=tuple(len({(k[j:],a) for k,v in N.arg for a,x in enumerate(v) if x}) for j in range(d+1))
                rr=[1];w=0;p=0
                for j in range(d):
                    x=rr[-1]*N.axis[j];y=cols[j+1];w+=rf(x,y);p=max(p,3*x*y);rr.append(min(x,y,pref[j+1]))
                z=S(N.axis,tuple(rr),N.exp,N.bound);p=max(p,z.records(m))
        elif N.kind=='sum':
            z=empty(d);w=0;p=0
            for j,c in N.arg:
                w+=out[j].r[-1]*m;z,v,q=plus(z,out[j],m);w+=v;p=max(p,q,z.records(m))
        else:
            z=out[N.arg[0]];w=0;p=z.records(m)
            for j in N.arg[1:]:
                z,v,q=times(z,out[j],m);w+=v;p=max(p,q,z.records(m))
        out[i]=z;local[i]=w;peak[i]=max(p,z.records(m))
    def compile_cost(i):
        ids=A.traverse([i]);return sum(local[j] for j in ids),sum(peak[j] for j in ids)
    return out,compile_cost

def validate_ops(A,initial,ops,Q=None):
    if not 0<=initial<len(A.nodes):raise ValueError('initial')
    ops=tuple(ops);queries=[];blocks=[initial]
    for v,x in ops:
        if v=='query':
            q=T.vec(x)
            if len(q)!=A.d or any(z<=0 for z in q):raise ValueError('character')
            queries.append(q)
        elif v in ('append','delete'):
            if type(x) is not int or not 0<=x<len(A.nodes):raise ValueError('edit block')
            blocks.append(x)
        else:raise ValueError('operation')
    if Q is not None:
        Q=tuple(dict.fromkeys(T.vec(x) for x in Q))
        if not Q or any(len(q)!=A.d or any(z<=0 for z in q) for q in Q) or any(q not in Q for q in queries):raise ValueError('declared query domain')
    return ops,Q,tuple(blocks)
def plans(A,initial,ops,query_domain=None,key_domain=None,max_records=None,prepared=None):
    """All plan estimates and selected plan. Costs bound rational arithmetic
    only. Source program metadata and structural workspace records included
    separately as shape proxies (not total live allocation); actual bit
    widths/time unknown before arithmetic. A rejected proxy admission is
    not a theorem of infeasibility."""
    t=perf_counter();ops,Q,blocks=validate_ops(A,initial,ops,query_domain);m=A.m;d=A.d
    reuse={i for i,c in Counter(blocks).items() if c>1}
    K=None if key_domain is None else tuple(sorted(set(tuple(k) for k in key_domain)))
    if K is not None and any(len(k)!=d or any(type(a) is not int for a in k) for k in K):raise ValueError('key domain')
    P,cost=tt_profiles(A,blocks);C={};prepared=prepared or {}
    for i,z in prepared.items():
        if z.zero:P[i]=empty(d)
        else:
            n=tuple(len(G) for G in z.cores);e=tuple(max(map(abs,G)) for G in z.cores)
            P[i]=S(n,z.ranks,e,min(A.nodes[i].bound,prod(n)))
    common=A.metadata(blocks)
    base_rec=common['terms_and_edges']+common['nodes']
    def remember(name,w,rec,why):
        C[name]=dict(arithmetic_upper=w,structural_records_proxy=rec+base_rec,backend_state_workspace_proxy=rec,
                     admitted=max_records is None or rec+base_rec<=max_records,reason=why)
    # Simulate representation shapes only, not target/query values.
    active={};seen_q=set();max_cache=0;cache_terms={};cache_tt={i:z.records() for i,z in prepared.items()};comp_verified=set()
    cw=dw=tw=0;cr=dr=tr=0;TS=empty(d)
    rank_cfg={}
    if Q is not None:
        rank_cfg['finite_eval']=dict(rank=len(Q),w=0,rec=len(Q)*(d+m+1),cache={},checked=set())
        if K is not None:
            KV=B.visible_representatives(Q,K);r=min(len(Q),len(KV));n=len(Q);k=len(KV)
            s=sum(d+sum(2*abs(a).bit_length()+int(a<0) for a in x) for x in KV)*n
            rank_cfg['finite_rank']=dict(rank=r,w=s+rf(n,k)+n*r*(2*r+1),
                    rec=3*n*k+n*r+r*r+n*d+len(K)*d+r*m,cache={},checked=set())
    def recombine():
        z=empty(d)
        for i in active:z=plus(z,P[i],m)[0]
        return z
    def edit(i,c):
        nonlocal cw,dw,tw,cr,dr,tr,TS
        cw+=1
        old=active.get(i,0)+c
        if old:active[i]=old
        else:active.pop(i,None)
        seen_q.clear()
        B0=A.nodes[i];n=B0.bound
        oldn=sum(A.nodes[j].bound for j in active)
        if i not in cache_terms:
            w,h=A.expansion_upper([i]);dw+=w
            dr=max(dr,(2*oldn+n+3*h)*(d+m)+sum(cache_terms.values()))
            if i in reuse:cache_terms[i]=n*(d+m)
        dw+=2*m*n;dr=max(dr,(oldn+n)*(d+m)+sum(cache_terms.values()))
        if i not in cache_tt:
            w,h=cost(i);tw+=w;tr=max(tr,TS.records(m)+h+sum(cache_tt.values()))
            if i in reuse:cache_tt[i]=P[i].records(m)
        tw+=P[i].r[-1]*m
        T1,w,h=plus(TS,P[i],m);tw+=w;tr=max(tr,TS.records(m)+P[i].records(m)+h+sum(cache_tt.values()))
        TS=recombine() # support/rank upper from exact active block expression
        tr=max(tr,TS.records(m)+sum(cache_tt.values()))
        cr=max(cr,len(active)+A.metadata(active)['terms_and_edges']+A.metadata(active)['nodes'])
        for R in rank_cfg.values():
            r=R['rank']
            if R is rank_cfg.get('finite_rank') and i not in R['checked']:
                w,h=A.expansion_upper([i]);R['w']+=w;R['checked'].add(i);R['rec']=max(R['rec'],r*m+3*h*(d+m)+sum(R['cache'].values()))
            if i not in R['cache']:
                R['w']+=r*A.eval_upper([i])
                if i in reuse:R['cache'][i]=r*m
            R['w']+=2*r*m;R['rec']=max(R['rec'],r*(d+m)+sum(R['cache'].values())+len(Q)*r)
    edit(initial,1)
    for v,x in ops:
        if v!='query':edit(x,1 if v=='append' else -1);continue
        q=T.vec(x)
        if q in seen_q:continue
        seen_q.add(q);max_cache=max(max_cache,len(seen_q)*m)
        roots=tuple(active)
        cw+=A.eval_upper(roots)+2*m*len(roots)
        n=sum(A.nodes[j].bound for j in roots)
        e=tuple(max((A.nodes[j].exp[i] for j in roots),default=0) for i in range(d))
        dw+=n*(d+2*m+sum(2*a.bit_length()+1 for a in e))
        if TS.bound:
            tw+=sum(2*n*a*b+2*a*b+n*(2*e.bit_length()+1)
                    for n,a,b,e in zip(TS.n,TS.r,TS.r[1:],TS.exp))+2*TS.r[-1]*m
        for name,R in rank_cfg.items():R['w']+=0 if name=='finite_eval' else 2*R['rank']*m
    remember('circuit',cw,cr+max_cache,'open-domain shared immutable arithmetic circuit')
    remember('dictionary',dw,dr+max_cache,'open-domain exact expansion, shared powers and repeated block cache')
    remember('tt',tw,tr+max_cache,'open-domain exact tensor-train upper from declared coordinate support/ranks')
    for name,R in rank_cfg.items():
        remember(name,R['w'],R['rec']+max_cache,'declared finite admissible query domain'+(' and support K checked' if name=='finite_rank' else ', arbitrary keys'))
    admitted=[(p['arithmetic_upper'],p['structural_records_proxy'],name) for name,p in C.items() if p['admitted']]
    return dict(chosen=min(admitted)[2] if admitted else None,plans=C,source_metadata=common,reuse=tuple(sorted(reuse)),
                selection_seconds=perf_counter()-t,max_records=max_records,domain_queries=None if Q is None else len(Q),domain_keys=None if K is None else len(K))

def lower_positive_profiles(A,roots):
    """Cheap rigorous lower on actual minimal TT shape for positive count
    programs. Projection cardinalities of integer Minkowski sums obey
    |U+V|>=|U|+|V|-1. No support enumeration; signed/unknown blocks get
    zero lower (not assumed positive)."""
    D={};s0={}
    for i in A.traverse(roots):
        N=A.nodes[i]
        if not N.bound:D[i]=None;s0[i]=empty(A.d);continue
        if N.kind=='literal':
            if not all(v[0]>0 for k,v in N.arg):x=None
            else:x=(tuple(len({k[j] for k,v in N.arg}) for j in range(A.d)),
                    tuple(min(k[j] for k,v in N.arg) for j in range(A.d)),
                    tuple(max(k[j] for k,v in N.arg) for j in range(A.d)))
        elif N.kind=='sum':
            Z=[D[j] for j,c in N.arg]
            if any(c<0 for j,c in N.arg) or any(z is None for z in Z):x=None
            else:x=(tuple(max(z[0][j] for z in Z) for j in range(A.d)),
                    tuple(min(z[1][j] for z in Z) for j in range(A.d)),
                    tuple(max(z[2][j] for z in Z) for j in range(A.d)))
        else:
            Z=[D[j] for j in N.arg]
            if any(z is None for z in Z):x=None
            else:x=(tuple(sum(z[0][j] for z in Z)-len(Z)+1 for j in range(A.d)),
                    tuple(sum(z[1][j] for z in Z) for j in range(A.d)),
                    tuple(sum(z[2][j] for z in Z) for j in range(A.d)))
        D[i]=x
        if x is None:s0[i]=empty(A.d);continue
        n,a,b=x;s0[i]=S(n,(1,)*(A.d+1),tuple(max(abs(u),abs(v)) for u,v in zip(a,b)),max((1,*n)))
    return s0
def tt_remaining_proxy(A,initial,ops,P):
    """Same monotone remaining-work proxy as prepared TT planner, given
    shape lower bounds. It bounds the proxy, not actual physical work."""
    m=A.m;active={};seen=set();TS=empty(A.d);cost=0
    def edit(i,c):
        nonlocal TS,cost
        old=active.get(i,0)+c
        if old:active[i]=old
        else:active.pop(i,None)
        seen.clear();cost+=P[i].r[-1]*m
        _,w,_=plus(TS,P[i],m);cost+=w
        z=empty(A.d)
        for j in active:z=plus(z,P[j],m)[0]
        TS=z
    edit(initial,1)
    for op,k in ops:
        if op!='query':edit(k,1 if op=='append' else -1);continue
        q=T.vec(k)
        if q in seen:continue
        seen.add(q)
        if TS.bound:
            cost+=sum(2*n*a*b+2*a*b+n*(2*e.bit_length()+1)
                    for n,a,b,e in zip(TS.n,TS.r,TS.r[1:],TS.exp))+2*TS.r[-1]*m
    return cost

def prepare_probe(A,initial,ops,Q,K,max_records,P):
    """Optional prior-free regret-priced structural compiler probe.
    Known fallback proxy B; direct TT original proxy U >= B. In the
    conservative declared uncertainty rectangle p∈[0,P], remaining
    refined TT proxy C∈[0,U], baseline action's possible regret ≤B;
    completed probe and conditional action's regret to oracle knowing
    p,C is ≤p≤P. Admit only if full arithmetic prep bound P<B and shape
    workspace proxy fits. This is not a minimax wall-time theorem.
    """
    fallback=P['chosen']
    if fallback is None or fallback=='tt':return None,dict(status='no_probe',reason='no fallback or TT already selected')
    blocks=tuple(dict.fromkeys([initial]+[k for op,k in ops if op!='query']))
    B0=P['plans'][fallback]['arithmetic_upper'];S0,cost=tt_profiles(A,blocks)
    # Compile each distinct block via recursive DAG compiler with one
    # shared memo, so sum of independent bounds is conservative.
    bound=sum(cost(i)[0] for i in blocks);records=sum(cost(i)[1] for i in blocks)
    low=tt_remaining_proxy(A,initial,ops,lower_positive_profiles(A,blocks))
    if low>=B0 or bound>=B0-low or max_records is not None and records>P['max_records']:
        return None,dict(status='no_probe',reason='cannot change proxy decision, full compile upper cannot beat regret ceiling, or shape cap',compile_upper=bound,
                         fallback_upper=B0,optimistic_remaining_proxy_lower=low,shape_proxy=records)
    L=T.Ledger(max_matrix_records=max_records,max_arithmetic=bound);t=perf_counter();memo={};data={}
    try:
        for i in blocks:data[i]=A.compile_tt(i,L,max_records,memo)
    except T.Limit as e:
        return None,dict(status='failed_probe',reason=str(e),compile_upper=bound,fallback_upper=B0,shape_proxy=records,optimistic_remaining_proxy_lower=low,
                         seconds=perf_counter()-t,actual=L.report())
    assert L.arithmetic<=bound
    return data,dict(status='prepared',compile_upper=bound,fallback_upper=B0,shape_proxy=records,optimistic_remaining_proxy_lower=low,
                     prepared_records=sum(x.records() for x in data.values()),shared_memo_records=sum(x.records() for x in memo.values()),
                     block_shapes={i:x.shape() for i,x in data.items()},seconds=perf_counter()-t,actual=L.report())

def run_one(A,initial,ops,Q,key_domain,max_records,P,chosen,prepared=None):
    L=T.Ledger(max_matrix_records=max_records);reuse=P['reuse'];t0=perf_counter();build=None;build_ops=None
    try:
        if chosen=='circuit':S0=B.Circuit(A,initial,L)
        elif chosen=='dictionary':S0=B.Dictionary(A,initial,L,max_terms=None if max_records is None else max_records,reuse=reuse)
        elif chosen=='tt':S0=B.Train(A,initial,L,max_records,reuse,prepared)
        else:
            plan=B.FinitePlan(Q,key_domain if chosen=='finite_rank' else None,L,max_records)
            S0=B.Finite(A,initial,L,plan,max_terms=max_records,reuse=reuse)
        build=perf_counter()-t0;build_ops=L.arithmetic;cache={};result=[];peak=Counter();t1=perf_counter();queries=0
        def record():
            z=S0.shape()
            for k,v in z.items():
                if type(v) is int and v>=0:peak[k]=max(peak[k],v)
            peak['query_cache_records']=max(peak['query_cache_records'],len(cache)*A.m)
        record()
        for op,k in ops:
            if op=='query':
                q=T.vec(k)
                if q not in cache:cache[q]=S0.query(q);queries+=1
                result.append(cache[q])
            else:S0.edit(k,F(1 if op=='append' else -1));cache.clear()
            record()
        wall=perf_counter()-t1;upper=P['plans'][chosen]['arithmetic_upper']
        if L.arithmetic>upper:raise AssertionError(('arithmetic upper violated',chosen,L.arithmetic,upper))
        return dict(status='exact',backend=chosen,build_seconds=build,build_ops=build_ops,execute_seconds=wall,
                    backend_seconds=perf_counter()-t0,actual=L.report(),upper_verified=True,
                    final_shape=S0.shape(),peak_logical=peak,unique_query_exec=queries,answers=tuple(result))
    except T.Limit as e:
        return dict(status='unresolved',backend=chosen,reason=str(e),build_seconds=build,build_ops=build_ops,
                    backend_seconds=perf_counter()-t0,actual=L.report())

def execute(A,initial,ops,query_domain=None,key_domain=None,max_records=None,force=None,probe=True):
    """Ordinary call chooses a complete exact plan by declared arithmetic
    proxy/resource constraints; optional regret-priced actual TT compiler
    work is charged in full, even when not selected. This is not a
    guarantee of fastest wall or best actual arithmetic over all methods.
    Resource failure restarts a different admitted exact backend from
    retained input plan, discards partial answers and charges failed work.
    """
    ops,Q,blocks=validate_ops(A,initial,ops,query_domain);t=perf_counter()
    key_domain=None if key_domain is None else tuple(key_domain)
    P0=plans(A,initial,ops,Q,key_domain,max_records);P=P0;data=None;probe_report=dict(status='disabled_or_forced')
    if probe and force is None:
        data,probe_report=prepare_probe(A,initial,ops,Q,key_domain,max_records,P0)
        if data is not None:
            P=plans(A,initial,ops,Q,key_domain,max_records,prepared=data)
            assert P['plans']['tt']['arithmetic_upper']>=probe_report['optimistic_remaining_proxy_lower']
    if force is not None:
        if force not in P['plans']:raise ValueError('backend not semantically applicable')
        menu=[force]
    else:menu=[x[2] for x in sorted((q['arithmetic_upper'],q['structural_records_proxy'],k) for k,q in P['plans'].items() if q['admitted'])]
    failed=[]
    for name in menu:
        result=run_one(A,initial,ops,Q,key_domain,max_records,P,name,data if name=='tt' else None)
        if result['status']=='exact':
            result.update(forced=force is not None,planning=P,original_planning=P0,probe=probe_report,failed_backends=failed,
                          total_seconds=perf_counter()-t,
                          full_rational_operations=result['actual']['arithmetic']+sum(z['actual']['arithmetic'] for z in failed)+probe_report.get('actual',{}).get('arithmetic',0))
            return result
        failed.append(result)
    return dict(status='unresolved',reason='no admitted completed backend',planning=P,original_planning=P0,probe=probe_report,failed_backends=failed,total_seconds=perf_counter()-t)
