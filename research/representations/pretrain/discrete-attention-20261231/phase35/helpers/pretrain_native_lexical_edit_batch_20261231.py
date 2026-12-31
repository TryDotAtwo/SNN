"""Exact finite tied source-edit training through all observed fresh-name
program uses, including both lexical numerator and all-different
normalizers. No corpus; caller declares proper independent event episodes,
fixed source-only fallback/gate, finite candidate menu, and code contract.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from collections import defaultdict,Counter
from itertools import product
from math import prod
from time import perf_counter
import pretrain_native_fresh_lexical_20261231 as L
import pretrain_native_fresh_program_20261231 as P
import pretrain_native_fresh_wire_20261231 as W
import pretrain_native_lexical_union_20261231 as U

def compose(total,k):
    if not k:
        if total==0:yield ()
        return
    if k==1:yield (total,);return
    for z in range(total+1):
        for r in compose(total-z,k-1):yield (z,)+r

def ticket_rows(S,row,D,channels,fixed=None):
    """Finite complete local normalized ticket grid over declared outcomes.
    None=STOP, (byte,dst)=transition. Invalid reachable nonproper source
    rejected, not silently altered. Actual rational wire cost separate."""
    channels=tuple(channels);fixed=dict(fixed or {})
    if not isinstance(D,int) or D<=0 or not 0<=row<S.n or len(set(channels))!=len(channels) or any(x not in channels for x in fixed):raise ValueError('ticket menu')
    if any(not isinstance(v,int) or v<0 for v in fixed.values()) or sum(fixed.values())>D:raise ValueError('fixed tickets')
    free=tuple(x for x in channels if x not in fixed);n=D-sum(fixed.values());out=[];bad=0
    for v in compose(n,len(free)):
        q=fixed|dict(zip(free,v));stop=list(S.stop);edges=list(S.edges)
        stop[row]=F(q.get(None,0),D);edges[row]=tuple((b,j,F(q[b,j],D)) for x in channels if x is not None for b,j in (x,) if q[x])
        try:T=L.Source(S.alpha,tuple(stop),tuple(edges))
        except ValueError:bad+=1;continue
        out.append(T)
    return tuple(out),dict(feasible=len(out),rejected=bad,ticket_denominator=D,free_outcomes=len(free))

@dataclass(frozen=True)
class Observation:
    program:P.Program
    prefix:bytes
    kind:str='exact' # exact stopped output or raw prefix event
    forbidden:tuple=()
    base:object=None # exact mass of same proper fallback event
    gate:F=F(1)
    def __post_init__(self):
        if not isinstance(self.prefix,bytes) or self.kind not in ('exact','prefix') or not isinstance(self.gate,F) or not 0<=self.gate<=1:raise ValueError('observation')
        if self.base is None:
            if self.gate!=1:raise ValueError('missing fallback mass')
        elif not isinstance(self.base,F) or not 0<=self.base<=1:raise ValueError('base event mass')
        object.__setattr__(self,'forbidden',tuple(sorted(set(bytes(w) for w in self.forbidden))))

def bank_from_moments(sources,bounds,obs,forbidden,raw,wordcache=None):
    """Raw mixed moments *before* old-name exclusion. Exact candidate
    lexical evidence uses same normalizer and all color moments."""
    B=object.__new__(L.Bank);B.sources=tuple(sources);B.bounds=tuple(bounds);B.obs=obs;B.forbidden=frozenset(forbidden)
    B.moments={};B.stats={};B.reused=0
    qcache={} if wordcache is None else wordcache
    lex={}
    for w in B.forbidden:
        q=[]
        for S in B.sources:
            k=S,w
            if k not in qcache:qcache[k]=S.word(w)
            q.append(qcache[k])
        lex[w]=tuple(q)
    for a in L.indices(B.bounds)[1:]:
        D=dict(raw[a])
        for w,q in lex.items():
            z=prod((v**k for v,k in zip(q,a) if k),start=F(1))
            if z:
                c=obs.effect(w);D[c]=D.get(c,F(0))-z
                if D[c]<0:raise ArithmeticError('negative anchor-excluded moment')
        B.moments[a]={c:z for c,z in D.items() if z}
    colors={c for M in B.moments.values() for c in M};E={}
    for c in colors:E[c]=L.elementary({a:M.get(c,F(0)) for a,M in B.moments.items()},B.bounds)
    B.set_coefficients(E)
    return B

def source_pool_wire(sources):
    # Actual FL1 decodable shared source block with constant no-op program.
    # Any common program pool code is constant in this source-edit objective.
    return W.pack(tuple(sources),P.literal_program((),()))

def balanced(vals):
    a=list(vals)
    while len(a)>1:a=[a[i]*a[i+1] if i+1<len(a) else a[i] for i in range(0,len(a),2)]
    return a[0] if a else F(1)
def pricecmp(a,ba,b,bb):
    """Strict exact likelihood ratio against actual byte difference."""
    x=a.numerator*b.denominator;y=b.numerator*a.denominator;d=8*(ba-bb)
    if d>=0:y<<=d
    else:x<<=-d
    return (x>y)-(x<y)

def direct_moment(S,a,obs,limits):
    return L.moment(S,a,obs,(),**limits)[0]

def moments_batch(menu,requests,mode='auto',union_limits=None,solver_limits=None,direct_limits=None):
    """Exact all requested raw moments and all tied candidates. Same active
    source semantics reused; different source state shape separate group.
    Shared union compilation admitted by declared caps; on support cost
    failure, direct candidate replay. No dropped candidate called negative.
    """
    menu=tuple(tuple(S) for S in menu);union_limits=union_limits or {};solver_limits=solver_limits or {};direct_limits=direct_limits or {}
    if mode not in ('auto','independent','union_direct','union_boundary'):raise ValueError('mode')
    raw=[{} for _ in menu];stats=[];t0=perf_counter()
    for prefix,a,obs in requests:
        # Different inactive source groups do not affect a mixed moment.
        key={};reps=[];link=[]
        for j,S in enumerate(menu):
            k=tuple(x if n else None for x,n in zip(S,a))
            if k not in key:key[k]=len(reps);reps.append(j)
            link.append(key[k])
        G=defaultdict(list)
        for q,j in enumerate(reps):G[tuple(x.n for x in menu[j])].append((q,j))
        values=[None]*len(reps)
        for dim,idx in G.items():
            qids,ids=zip(*idx);S=[menu[j] for j in ids];t=perf_counter()
            diag=dict(prefix_hex=prefix.hex(),degree=a,shape=dim,candidates=len(ids))
            try:
                if mode=='independent' or len(ids)==1:
                    vals=tuple(direct_moment(x,a,obs,direct_limits) for x in S)
                    diag.update(backend='independent',seconds=perf_counter()-t)
                else:
                    try:
                        C=U.UnionDegree(S,a,obs,**union_limits)
                        backend={'auto':'auto','union_direct':'direct','union_boundary':'boundary'}[mode]
                        vals,z=C.solve_all(backend,**solver_limits);diag.update(z);diag['seconds']=perf_counter()-t
                    except L.Limit as e:
                        failed=perf_counter()-t
                        vals=tuple(direct_moment(x,a,obs,direct_limits) for x in S)
                        diag.update(backend='independent_fallback',fallback_reason=str(e),failed_seconds=failed,seconds=perf_counter()-t)
            except L.Limit as e:
                return {'status':'unresolved','reason':str(e),'partial_stats':stats+[diag],'seconds':perf_counter()-t0}
            for q,v in zip(qids,vals):values[q]=v
            stats.append(diag)
        for j,q in enumerate(link):raw[j][prefix,a]=values[q]
    return {'status':'exact','raw':raw,'stats':stats,'seconds':perf_counter()-t0}

def score(menu,observations,mode='auto',union_limits=None,solver_limits=None,direct_limits=None,program_limits=None):
    """Rank exactly the finite *global* source edit menu, not sum of local
    single-use surrogates. Product over declared independent event episodes.
    A proper positive base mixture retains full support; unavailable native
    normalizer uses base fallback exactly. No next-token mixture mismatch.
    """
    menu=tuple(tuple(x) for x in menu);obs=tuple(observations);t0=perf_counter()
    if not menu or not obs:raise ValueError('menu/observations')
    d=len(menu[0])
    if any(len(S)!=d for S in menu):raise ValueError('source group count')
    requests={};ob={}
    for x in obs:
        if x.prefix not in ob:ob[x.prefix]=L.next_observer(x.prefix)[0]
        bounds=x.program.bounds(d)
        if x.gate:
            for a in L.indices(bounds)[1:]:requests[x.prefix,a]=ob[x.prefix]
    req=tuple((p,a,o) for (p,a),o in sorted(requests.items()))
    M=moments_batch(menu,req,mode,union_limits,solver_limits,direct_limits)
    if M['status']!='exact':return M
    prep=perf_counter()-t0;t=perf_counter();prices=[];records=[];wordcache={};program_limits=program_limits or {}
    for j,S in enumerate(menu):
        masses=[];normal=[];valid=True
        for x in obs:
            if not x.gate:
                masses.append(x.base);normal.append(None);continue
            bounds=x.program.bounds(d);o=ob[x.prefix]
            raw={a:M['raw'][j][x.prefix,a] for a in L.indices(bounds)[1:]}
            B=bank_from_moments(S,bounds,o,x.forbidden,raw,wordcache)
            normal.append(B.Z)
            if not B.Z:
                if x.base is None:valid=False;break
                masses.append(x.base);continue
            try:D,_=P.output(B,x.program,**program_limits)
            except L.Limit as e:
                return dict(status='unresolved',reason=str(e),partial_stats=M['stats'],seconds=perf_counter()-t0)
            p=D.get(o.end,F(0))
            if x.kind=='prefix':p+=sum((D.get(o.base+b,F(0)) for b in range(256)),F(0))
            masses.append(p if x.base is None else (1-x.gate)*x.base+x.gate*p)
        w=source_pool_wire(S);prices.append(w)
        records.append(dict(valid=valid,masses=tuple(masses),normalizers=tuple(normal),
                            likelihood=balanced(masses) if valid else None,wire_bytes=len(w)))
    best=None
    for j,r in enumerate(records):
        if not r['valid']:continue
        if best is None:best=j;continue
        q=records[best];v=pricecmp(r['likelihood'],r['wire_bytes'],q['likelihood'],q['wire_bytes'])
        if v>0 or v==0 and (r['wire_bytes'],prices[j],j)<(q['wire_bytes'],prices[best],best):best=j
    return dict(status='exact',best=best,records=records,wire=None if best is None else prices[best],
                moment_requests=len(req),moment_stats=M['stats'],moment_seconds=M['seconds'],
                preparation_seconds=prep,score_seconds=perf_counter()-t,total_seconds=perf_counter()-t0)
