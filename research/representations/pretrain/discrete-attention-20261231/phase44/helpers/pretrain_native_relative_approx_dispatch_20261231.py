"""Ordinary finite resource planner and exact all-use score oracle.
Only explicit resource proxies are hard-capped here. No guessed latency/
energy exchange rate or assumed prior. Compiler work is charged to caller.
"""
from fractions import Fraction as F
from math import lcm
from time import perf_counter
from functools import cmp_to_key
import pretrain_native_relative_approx_20261231 as A
import pretrain_native_relative_approx_modes_20261231 as B
import pretrain_native_record_key_exact_20261231 as D
import pretrain_native_relative_kernel_20261231 as W

def exact_temp_width(M,H):
    V=[x for T in (M.P,M.U,M.R) for v in T for i,x in v]+[x for v in M.prior for x in v]
    D0=lcm(*(x.denominator for x in V))
    b=max((A.ceil_log2(max(F(1),x)) for x in V),default=0)
    # Common denominator for every partial path sum divides D0^(H+2).
    # Bound absolute sum by (n+1)^(H+2)*2^(b(H+2)).
    return (H+2)*(A.ceil_log2(D0)+b+A.depth(M.n+1))+2

def price(o,steps,reads):
    M=o.M;n=M.n;E=sum(map(len,M.P));U=max(map(len,M.U),default=0);R=sum(len(M.R[q])*c for q,c in enumerate(reads));N=sum(reads)
    # Scalar arithmetic upper proxy for the update/read loops; counts
    # only explicit sums/products/floor, not address ops, conversion,
    # Python object overhead, gcd internals, or hardware latency.
    if isinstance(o,A.Relative):
        ops=steps*(2*M.A*E+U)+2*M.A*R+M.A*N
        bits=2*o.p+max(2,o.eb)+(A.depth(M.n+1))+2
        scratch=max(M.A,max(map(len,M.R),default=0)+1,max(map(len,o.I),default=0)+1)*(bits+o.eb+2)*2
        work=ops*bits*bits;runtime=2*o.payload_bytes+(scratch+7)//8;kind='relative'
    elif isinstance(o,B.Grid):
        ops=steps*(2*M.A*E+n*M.A)+2*M.A*R+M.A*N
        z=max((x.bit_length() for d,v,u in o.rows for x in (d,*u,*(w for j,w in v))),default=1)
        z=max(z,max((x.bit_length() for v,u in o.reads for x in (*u,*(w for i,w in v))),default=1))
        bits=max(o.widths,default=1)+z+A.depth(M.n+1)+2
        scratch=(M.A+3)*bits;work=ops*bits*bits;runtime=2*o.payload_bytes+(scratch+7)//8;kind='grid'
    elif isinstance(o,B.Scaled):
        ops=steps*(2*M.A*E+U+1)+2*M.A*R+M.A*N
        z=max((x.bit_length() for v in o.rows+tuple(tuple(r.items()) for r in o.U) for i,x in v),default=1)
        z=max(z,max((x.bit_length() for v,u in o.reads for x in (*u,*(w for i,w in v))),default=1),o.D.bit_length())
        bits=max(o.w,o.sd)+z+A.depth(M.n+1)+2
        scratch=(M.A+4)*bits;work=ops*bits*bits;runtime=2*o.payload_bytes+(scratch+7)//8;kind='scaled_exact'
    else:
        H=o.H;bits=exact_temp_width(M,H)
        ops=N*H*(2*(E+U)+1)
        # Two adjoint tables, output weights and bounded rational arithmetic
        # temporaries. Explicit payload upper, not total heap/GCD scratch.
        scratch=2*(2*n+M.A+5)*bits;work=ops*(2*bits)**2
        runtime=o.payload_bytes+(scratch+7)//8;kind='history_exact'
    model=len(A.pack(M));aux=len(o.prepared);snap=o.snapshot_upper()
    return dict(backend=kind,model_bytes=model,compiled_table_bytes=aux,state_payload_bytes=o.payload_bytes,snapshot_upper_bytes=snap,
                arithmetic_scalar_proxy_upper=ops,work_width_proxy_upper=work,arithmetic_bits_proxy=bits,
                explicit_runtime_payload_proxy_bytes=model+aux+runtime)

def prepare(M,H,reads,steps=None,TV=None,logloss=None,prefer='memory',
            max_payload_bytes=None,max_snapshot_bytes=None,max_model_bytes=None,max_table_bytes=None,max_runtime_payload_proxy_bytes=None,
            max_work_width_proxy=None,probe_contraction=False,max_solve_records=None,v=None,precision=None,force=None):
    """Ordinary caller declares maximum live horizon H, read counts,
    total update count, accuracy and resource caps. H=None permits only
    horizon-independent contractive grid, with separate finite workload
    count for pricing. Exact-only TV=0/logloss=0. Unchosen states NOT
    allocated, but preparation of coefficient tables is actually charged.
    """
    t0=perf_counter();M,S=A.trim(M);eta=A.bound_eta(TV,logloss)
    if H is not None and (type(H) is not int or H<0):raise ValueError('horizon')
    T=H if steps is None else steps;reads=tuple(reads)
    if type(T) is not int or T<0 or len(reads)!=M.Q or any(type(x) is not int or x<0 for x in reads):raise ValueError('workload')
    if prefer not in ('memory','work','payload'):raise ValueError('explicit resource preference')
    if force not in (None,'relative','grid','scaled_exact','history_exact'):raise ValueError('backend')
    for z in (max_payload_bytes,max_snapshot_bytes,max_model_bytes,max_table_bytes,max_runtime_payload_proxy_bytes,max_work_width_proxy,max_solve_records):
        if z is not None and (type(z) is not int or z<0):raise ValueError('resource cap')
    records=[];admitted=[];fail=[];contraction_info=None
    def add(o):
        z=price(o,T,reads);ok=all(c is None or z[k]<=c for c,k in (
            (max_payload_bytes,'state_payload_bytes'),(max_snapshot_bytes,'snapshot_upper_bytes'),(max_model_bytes,'model_bytes'),
            (max_table_bytes,'compiled_table_bytes'),(max_runtime_payload_proxy_bytes,'explicit_runtime_payload_proxy_bytes'),(max_work_width_proxy,'work_width_proxy_upper')))
        ok=ok and (force is None or force==z['backend']);records.append(z|dict(admitted=ok))
        if ok:admitted.append((o,z))
    if H is not None:
        if eta and force in (None,'relative'):add(A.Relative(M,H,eta,precision,False))
        if force in (None,'scaled_exact'):add(B.Scaled(M,H,False))
        if force in (None,'history_exact'):add(B.History(M,H,False))
    if eta and force in (None,'grid'):
        try:
            v0,g=B.verify_v(M,(1,)*M.n if v is None else v)
            cert=v0,g,dict(method='uniform' if v is None else 'supplied',ops=0);add(B.Grid(M,eta,cert,False));contraction_info=cert[-1]
        except A.Limit as e:
            # Exact resolvent is an optional priced probe, not automatic
            # when presently admitted plans already meet user's contract.
            if v is None and (probe_contraction or not admitted):
                try:
                    cert=B.contraction(M,max_solve_records);add(B.Grid(M,eta,cert,False));contraction_info=cert[-1]
                except A.Limit as e:fail.append(str(e))
            else:fail.append(str(e))
    if not admitted:raise A.Limit('no admitted representation: '+str(fail))
    if prefer=='memory':
        key=lambda x:(x[1]['explicit_runtime_payload_proxy_bytes'],x[1]['work_width_proxy_upper'],x[1]['snapshot_upper_bytes'],x[1]['backend'])
    elif prefer=='payload':
        key=lambda x:(x[1]['state_payload_bytes'],x[1]['explicit_runtime_payload_proxy_bytes'],x[1]['work_width_proxy_upper'],x[1]['backend'])
    else:key=lambda x:(x[1]['work_width_proxy_upper'],x[1]['explicit_runtime_payload_proxy_bytes'],x[1]['backend'])
    o,z=min(admitted,key=key);o.allocate()
    return o,dict(contract_eta=str(eta),original_live_state_ids=S,plans=tuple(records),failed=tuple(fail),contraction=contraction_info,
                  selected=z,steps=T,reads=reads,seconds=perf_counter()-t0)

def schedule(M,docs):
    """Immutable observed tape; each row (write_key,write_class,tuple
    of (query_id,observed_class)) scored AFTER that write. No assimilation
    of hidden teacher outcomes beyond caller-defined next tape."""
    D0=[]
    for d in docs:
        z=[]
        for k,y,R in d:
            A.event(M,k,y);R=tuple(R)
            for q,v in R:A.query(M,q);A.event(M,0,v)
            z.append((k,y,R))
        D0.append(tuple(z))
    return tuple(D0)
def score_bounds(M,docs,wire_bits,TV,logloss=None,score_precision=None,**plan):
    if type(wire_bits) is not int or wire_bits<0:raise ValueError('actual code bits')
    t0=perf_counter();docs=schedule(M,docs);H=max(map(len,docs),default=0);T=sum(map(len,docs));reads=[0]*M.Q
    for d in docs:
        for k,y,R in d:
            for q,v in R:reads[q]+=1
    eta=A.bound_eta(TV,logloss)
    # Exact product rounding precision selected from declared per-query
    # error + actual number of factors; no hidden huge exponent.
    p=(max(3,1+A.ceil_log2(F(max(1,sum(reads)))/eta)) if eta else 3) if score_precision is None else score_precision
    if type(p) is not int or p<3:raise ValueError('score precision')
    o,meta=prepare(M,H,reads,T,TV,logloss,**plan)
    C=D.Arithmetic(p);z=C.one;events=0;t=perf_counter()
    for d in docs:
        o.reset()
        for k,y,R in d:
            o.step(k,y);laws={}
            for q,v in R:
                if q not in laws:laws[q]=o.law(q)
                z=C.mul(z,laws[q].prob_interval(v,p));events+=1
    z=C.shift(z,-wire_bits)
    return z,dict(plan=meta,state=o.report(),score_precision=p,factors=events,loop_seconds=perf_counter()-t,seconds=perf_counter()-t0)
def exact_score(M,docs,wire_bits,max_product_bits=None,**plan):
    """Replay exact. Product cap bounds sum factor bit lengths BEFORE
    multiplying; no hidden full rational posterior. If unavailable, None.
    State/temporary arithmetic caps are separate from product cap.
    """
    t0=perf_counter();docs=schedule(M,docs);H=max(map(len,docs),default=0);T=sum(map(len,docs));reads=[0]*M.Q
    for d in docs:
        for k,y,R in d:
            for q,v in R:reads[q]+=1
    o,meta=prepare(M,H,reads,T,0,None,**plan);a=F(1);b=2;events=0
    for d in docs:
        o.reset()
        for k,y,R in d:
            o.step(k,y);laws={}
            for q,v in R:
                if q not in laws:laws[q]=o.law(q).exact_diagnostic()
                x=laws[q][v];bb=b+x.numerator.bit_length()+x.denominator.bit_length()
                if max_product_bits is not None and bb>max_product_bits:
                    return None,dict(reason='exact product bound',events=events,seconds=perf_counter()-t0,plan=meta,state=o.report())
                b=bb;a*=x;events+=1
    return (a,wire_bits),dict(events=events,product_bit_bound=b,actual_product_bits=a.numerator.bit_length()+a.denominator.bit_length(),plan=meta,state=o.report(),seconds=perf_counter()-t0)
def exact_compare(a,b):
    x,w=a;y,v=b
    return D.cmp((x.numerator*y.denominator,-w),(y.numerator*x.denominator,-v))
def exact_interval(x,p):
    q,b=x;A0=D.Arithmetic(p)
    return A0.shift(A0.point(q),-b)
def rank_intervals(Z):
    """A certified score winner only if lower outranks all other upper
    including total fixed original-index tie order. No arbitrary choice
    on overlap."""
    def above(a,b):
        i,v=a;j,w=b;c=D.cmp(v,w)
        return c>0 or c==0 and i<j
    i=min(range(len(Z)),key=cmp_to_key(lambda i,j:-D.cmp(Z[i][0],Z[j][0]) or (i>j)-(i<j)))
    possible=tuple(j for j in range(len(Z)) if j==i or not above((i,Z[i][0]),(j,Z[j][1])))
    return (i if len(possible)==1 else None),possible
def certified_selection(models,docs,wire_bits,TV,logloss=None,score_precision=None,
                        exact_fallback=False,max_product_bits=None,approx_plan=None,exact_plan=None):
    """All models share actual observation domains/tapes. First pass
    approximate score enclosure; exact replay only still possible winners
    under declared independent fallback resource policy. If unavailable
    report unresolved; never change the target objective or normalize
    survivors. No claim universally optimal replay order.
    """
    t0=perf_counter();models=tuple(models);wire_bits=tuple(wire_bits);docs=tuple(tuple(d) for d in docs)
    if not models or len(models)!=len(wire_bits) or any((m.K,m.A,m.Q)!=(models[0].K,models[0].A,models[0].Q) for m in models):raise ValueError('candidate domain')
    Z=[];info=[];exact={};replays={}
    for m,b in zip(models,wire_bits):
        z,a=score_bounds(m,docs,b,TV,logloss,score_precision,**(approx_plan or {}));Z.append(z);info.append(a)
    w,P=rank_intervals(Z)
    if w is None and exact_fallback:
        attempted=set()
        while w is None:
            j=next((j for j in P if j not in attempted),None)
            if j is None:break
            attempted.add(j)
            try:x,a=exact_score(models[j],docs,wire_bits[j],max_product_bits,**(exact_plan or {}))
            except A.Limit as e:x=None;a=dict(reason=str(e))
            replays[j]=a
            if x is None:continue
            exact[j]=x
            q=exact_interval(x,info[j]['score_precision'])
            Z[j]=(max(Z[j][0],q[0],key=cmp_to_key(D.cmp)),min(Z[j][1],q[1],key=cmp_to_key(D.cmp)))
            if D.cmp(*Z[j])>0:raise ArithmeticError('score enclosure inconsistency')
            w,P=rank_intervals(Z)
            # Exact replays relative to one another can remove a case
            # even if their outward endpoints overlap.
            if w is None and P and all(i in exact for i in P):
                w=min(P,key=cmp_to_key(lambda i,j:-exact_compare(exact[i],exact[j]) or (i>j)-(i<j)))
                P=(w,)
    return dict(winner=w,possible=P,intervals=tuple(Z),candidate=tuple(info),replays=replays,seconds=perf_counter()-t0)
