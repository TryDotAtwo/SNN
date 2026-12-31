"""Coordinator-only actual FIT runner for TMG1, no heldout access.

This file is supplied as source; its author did not execute it on corpus.
All source files are the coordinator's already authorized immutable FIT
ledger. Numeric WIS/rate proposals do not claim global raw optimality.
One actual native full replay, actual portable code, unique outputs.
"""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
from collections import defaultdict
import argparse,json,hashlib,resource,sys,ctypes as C
from phase112_multitransducer import NativeMulti,MultiRecord,Term,tmg_wire,tmg_read,mapwire,score_multi,fields,put,Unresolved
from phase79_context_fit import disp
from multi_transducer_select_v2 import Group,State,Generator,Summary,select,endpoint,eqceil,CandidateRefusal

def pair(r):return endpoint(r.lo),endpoint(r.hi)
def mask4(A):return sum(int(x)<<(64*i)for i,x in enumerate(A))
def rss():
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            if line.startswith('VmRSS:'):return 1024*int(line.split()[1])
    except OSError:pass
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
def available(mem):
    a=max(0,mem-rss())
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):a=min(a,1024*int(line.split()[1]));break
    except OSError:pass
    return a

def deep_tuple(x):return sys.getsizeof(x)+sum(deep_tuple(y)if isinstance(y,tuple)else sys.getsizeof(y)for y in x)
def named_state_bytes():
    # Worst fixed 256-source semantic state, actual Python object sizes.
    # Includes separate key/heap/map objects, bound cache, dict/set slot
    # shells. NOT a hard allocator/RSS bound (root process AS guard applies).
    p=tuple((i,(i+1)%256)for i in range(256));S=State(p,(1<<256)-1);c=S.concrete()
    d=sys.getsizeof({0:0});st=sys.getsizeof({0});ints=sys.getsizeof(1<<512)
    return sys.getsizeof(S)+sys.getsizeof(S.__dict__)+deep_tuple(p)+sys.getsizeof(S.active)+deep_tuple(c)+sys.getsizeof((0,0,0,0,S))+4*ints+2*d+st

def named_term_bytes():
    # Retained best+current native terms, FP vectors and Python WIS
    # backpointers/positive integer score lists. Named resource envelope only.
    ptr=sys.getsizeof([None])-sys.getsizeof([]);ival=sys.getsizeof(1<<128);fl=sys.getsizeof(0.)
    return 2*C.sizeof(Term)+10*8+3*(ptr+ival)+2*(ptr+fl)+2*ptr

def caps(P,G,activation,mem):
    # All groups retain one event per potential transformed launch (native ABI).
    total=sum(g.count for g in G);targets=defaultdict(set)
    for g in G:
        for a,b in g.req:targets[a].add(b)
    possible=1;active_sources=set(targets)|{i for i in range(256)if activation>>i&1}
    for a in active_sources:possible*=1+len(targets[a])+int(bool(activation>>a&1))
    sb=named_state_bytes();tb=named_term_bytes();m=available(mem)
    seeds=1+len({g.req for g in G if g.req})+activation.bit_count()
    # Prefer admitting all finite seed templates and as much actual term
    # support as possible. If that cannot fit, keep one root+seed and a
    # maximal term packet; additional seeds are explicitly unresolved.
    if m<2*sb+tb:return 0,0,dict(remaining_named_budget=m,per_state_named=sb,per_term_named=tb,total_terms=total,seed_states=seeds)
    reserve_state=min(seeds,max(2,(m-tb)//sb))*sb
    termcap=min(total,max(1,(m-reserve_state)//tb))
    # Leave actual maximal possible term packet, not fixed percentage.
    statecap=min(possible,max(0,(m-termcap*tb)//sb))
    return statecap,termcap,dict(remaining_named_budget=m,per_state_named=sb,per_term_named=tb,total_terms=total,seed_states=seeds,semantic_state_bound_decimal_digits=len(str(possible)))

def run(a):
    t=perf_counter();deadline=t+a.seconds;inc=Path(a.incumbent).read_bytes();base,*_=fields(inc)
    if a.incumbent_sha and hashlib.sha256(inc).hexdigest()!=a.incumbent_sha:raise ValueError('immutable incumbent')
    m=json.loads(Path(a.meta).read_text());raw=Path(a.raw).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=m['sha']:raise ValueError('immutable FIT raw')
    off=m['offsets'];memory=a.memory if a.memory else json.loads(Path(a.memory_reference).read_text())['AS_cap']
    # Reserve previous measured full source replay estimate (old native
    # score + all old preparation is conservative for same-base prep).
    # No hidden hard runtime claim: new native score has actual remaining
    # deadline, and may explicitly refuse. User may provide a measured reserve.
    if a.reserve is None:
        old=json.loads(Path(a.replay_reference).read_text());reserve=float(old['prepare_s'])+float(old['native']['seconds'])
    else:reserve=a.reserve
    fit_end=deadline-reserve
    if fit_end<=perf_counter():raise Unresolved('source budget below measured replay reserve')
    P=NativeMulti(a.lib,inc,raw,off,memory,fit_end-perf_counter());prep=perf_counter()-t;G=[];activation=0
    try:
        # No raw/word printing: only functional requirement pair IDs internal.
        for g in range(P.group_count):
            if perf_counter()>=fit_end:raise Unresolved('group extraction deadline')
            b,n,r=P.group_info(g)
            if n*C.sizeof(MultiRecord)+b>available(memory):raise Unresolved('group payload cap')
            z,records,rr=P.group(g);assert len(z)==b and len(records)==n
            req=tuple(zip(z[::2],z[1::2]));G.append(Group(req,n,eqceil(rr.hi)))
            if not req:
                for q in records:activation|=mask4(q.full)&~mask4(q.forbidden)
            del records
        extraction=perf_counter()-t-prep
        # TMG1 exact field length formula, no repeated 108KB CP serialization.
        # Length monotonically grows in map rows and ULEB odds; verify actual
        # encoder at both extremal legal map counts and actual selected wire.
        def wire(p,r):return tmg_wire(inc,p,r.numerator,r.denominator)
        def size(p,r):return 4+len(put(len(inc)))+len(inc)+len(put(2*len(p)))+2*len(p)+len(put(r.numerator))+len(put(r.denominator))
        for k in (1,256):
            q=tuple((i,(i+1)%256)for i in range(k));assert size(q,F(1))==len(wire(q,F(1)))
        def floor(k):return 8*(4+len(put(len(inc)))+len(put(2*k))+2*k+2)
        gen=Generator(G,activation,floor,F(a.inc_lower));current={}
        sc,tc,plan=caps(P,G,activation,memory)
        if sc<2 or tc<1:raise Unresolved(('named selector cap',plan))
        # One named expansion per admitted semantic state times complete
        # template count; actual per-transition deadline is authority, no
        # extrapolated timing assumption. Revisited earlier-last states are
        # permitted until this explicit named cap, then unresolved.
        transcap=sc*max(1,len(gen.templates))
        def summarize(p):
            q=P.query(p);current.clear();current[p]=int(q.terms)
            return Summary(pair(q.D),pair(q.debit.M),pair(q.debit.E),int(q.terms),eqceil(q.cheap_bound.hi))
        def terms(p):
            n=current[p]
            if n>tc or n*C.sizeof(Term)>available(memory):raise CandidateRefusal('actual term cap')
            return P.terms(p,n)
        rem=fit_end-perf_counter()
        if rem<=0:raise Unresolved('source proposal budget consumed')
        q=select(gen,summarize,terms,wire,len(inc),rem,sc,transcap,certify_best=False,wire_length=size)
        nativeprep=P.stats;selected=q['best']
        target=float(F(a.inc_lower))
        if selected is None or selected['numeric_wis']<=target:
            z=q['unconstrained']
            if z is not None and z['numeric_all']>target:selected=z
        # A negative numeric lower is never a proof of no gain. Without
        # potentially improving proposal, stop this finite proposal pass.
        if selected is not None and selected['numeric_all']<=target:selected=None
    finally:P.close()
    result=dict(scope='FIT-only finite functional signature unions; exact all-odds Doob exclusions, numerical WIS/rate offers, no global raw optimum or heldout',source_sha=m['sha'],incumbent_sha=hashlib.sha256(inc).hexdigest(),prepare=nativeprep,prepare_s=prep,group_extract_s=extraction,groups=len(G),strict_activation_count=activation.bit_count(),plan=plan,state_cap=sc,term_cap=tc,transition_cap=transcap,selector=q['generator'],counts=q['counts'],proposal_s=q['seconds'],reserve_s=reserve,elapsed_before_score=perf_counter()-t)
    if selected is not None:
        cp=selected['wire'];old,z,num,den=tmg_read(cp);assert old==inc and z==mapwire(selected['pairs']) and F(num,den)==selected['rate']
        name=a.out+'.bin';Path(name).write_bytes(cp)
        result['selected']={k:selected[k]for k in ('fee','upper','numeric_wis','numeric_all','terms','trials')};result['selected'].update(rate=str(selected['rate']),edits=len(z)//2,code_bytes=len(cp),cp_sha=hashlib.sha256(cp).hexdigest(),candidate=name)
        if not a.no_score and perf_counter()<deadline:
            try:
                x=score_multi(a.lib,inc,z,num,den,raw,off,memory,deadline-perf_counter(),fee=len(cp)-len(base),code=cp)
                result['actual_raw_gain_vs_base']=disp(x['relative']);result['actual_paid_gain_vs_base']=disp(x['paid']);result['native_score']=x
            except Unresolved as ex:result['score_refused']=str(ex)
        elif not a.no_score:result['score_refused']='actual source budget exhausted'
    else:result['selected']=None
    result.update(elapsed_s=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # Fractions in structural certificate are exact text, no hidden coercion.
    Path(a.out+'.json').write_text(json.dumps(result,indent=2,default=str));print(json.dumps(result,default=str),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',required=True,type=float);p.add_argument('--memory',type=int);p.add_argument('--reserve',type=float);p.add_argument('--inc-lower',default='0');p.add_argument('--no-score',action='store_true');p.add_argument('--incumbent-sha');p.add_argument('--lib',default='./libmultitransducer.so');p.add_argument('--incumbent','--inc',default='phase109_root_direct_candidate.bin');p.add_argument('--meta','--metadata',default='phase96_tinystories_train_meta.json');p.add_argument('--out',required=True);p.add_argument('--raw',default='phase96_tinystories_train.raw');p.add_argument('--memory-reference',default='phase79_pg244_ppm_result.json');p.add_argument('--replay-reference',default='phase111_transducer_fit_result.json');a=p.parse_args();run(a)
