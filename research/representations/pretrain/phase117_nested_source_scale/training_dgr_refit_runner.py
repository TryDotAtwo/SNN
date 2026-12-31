"""Coordinator-only generic FNG→DPR/DGR transfer/refit source runner.
No test or raw is read by this module's author. Input immutable FIT metadata,
new base CP and old transferred DGR CP supplied by authorized caller.
Exact grouped/relative conservative Q proposals; actual decoded source score
selects transfer or refit. One transfer replay, one refit replay at most.
"""
from pathlib import Path
from fractions import Fraction as F
from time import perf_counter
import argparse,json,hashlib,resource
from phase102_causal_provider import provider_wire,provider_read,NativeProvider,Unresolved
from phase102_provider_posterior import posterior
from phase109_direct_provider import direct_wire,direct_read,run as direct_score
from phase109_direct_bins import bins
from phase79_context_fit import disp
from provider_scalar_em import optimize as relative_opt
from grouped_direct_refit import Grouped,optimize as direct_opt
from neutral_lift_birth import ep

def compare_endpoint(x,y):
    m,e=map(int,x);n,f=map(int,y)
    if min(m,n)<0:raise ValueError('positive directed endpoint')
    if not m or not n:return (m>n)-(m<n)
    a=m.bit_length()+e;b=n.bit_length()+f
    if a!=b:return (a>b)-(a<b)
    if e>=f:m<<=e-f
    else:n<<=f-e
    return (m>n)-(m<n)

def dump(path,o):Path(path).write_text(json.dumps(o,indent=2,default=str))
def report(s,cp,base):return dict(cp_bytes=len(cp),cp_sha=hashlib.sha256(cp).hexdigest(),fee_bytes=len(cp)-len(base),raw_gain=disp(s['relative']),paid_gain=disp(s['paid']),stats=s)

def fit(a):
    t=perf_counter();end=t+a.seconds;base=Path(a.base).read_bytes();old=Path(a.transfer).read_bytes();w,n,d=direct_read(old);_,v,P=provider_read(w)
    if len(P)!=1:raise ValueError('declared single provider transfer structure')
    k,u=next(iter(P.items()));beta=F(u,v);lam=F(n,d)
    m=json.loads(Path(a.metadata).read_text());raw=Path(a.raw).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=m['sha']:raise ValueError('immutable FIT source')
    if a.base_sha and hashlib.sha256(base).hexdigest()!=a.base_sha:raise ValueError('immutable base')
    if a.transfer_sha and hashlib.sha256(old).hexdigest()!=a.transfer_sha:raise ValueError('immutable transfer source')
    off=m['offsets'];mem=a.memory;prefix=a.out
    T=provider_wire(base,v,P);transfer=direct_wire(T,n,d)
    R=dict(scope='FIT-only exact single existing causal provider structure transfer and one relative/direct grouped Q refit; no raw-optimum/test claim',source_sha=m['sha'],base_sha=hashlib.sha256(base).hexdigest(),transfer_origin_sha=hashlib.sha256(old).hexdigest(),program=k,old_beta=str(beta),old_direct=str(lam),stages={})
    def remaining(reserve=0):
        z=end-perf_counter()-reserve
        if z<=0:raise Unresolved('actual source deadline')
        return z
    def save(status):R.update(status=status,elapsed_s=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);dump(prefix+'.json',R)
    # Transfer control first, actual measured replay reserves a prospective
    # equal-structure final replay. No hidden repeat if candidate unchanged.
    t0=perf_counter();s=direct_score(a.direct_lib,T,n,d,raw,off,mem,remaining(),fee=len(transfer)-len(base));reserve=perf_counter()-t0
    R['stages']['transfer_score_s']=reserve;R['transfer']=report(s,transfer,base);Path(prefix+'_transfer.bin').write_bytes(transfer);Path(prefix+'.bin').write_bytes(transfer);R['selected']='transfer';save('transfer exact, refit pending')
    print(json.dumps({'stage':'transfer exact','seconds':reserve,'paid':R['transfer']['paid_gain']}),flush=True)
    try:
        # Relative-only old posterior on transferred writer; exact discrete
        # scalar Jensen proposal, source not reused as labels.
        q0=perf_counter();post,Q=posterior(a.post_lib,base,T,raw,off,mem,remaining(reserve));R['stages']['relative_posterior_s']=perf_counter()-q0
        R['relative_posterior']={'stats':post,'program':Q[k]};q0=perf_counter()
        try:
            z=relative_opt(beta,tuple(map(ep,Q[k]['boosts'])),tuple(map(ep,post['launches'])),tuple(map(ep,Q[k]['exposure'])),len(base),k,old_fee=len(T)-len(base))
        except ValueError as ex:z={'refused':str(ex),'paid_aux_lower_bits':0}
        R['stages']['relative_proposal_s']=perf_counter()-q0;R['relative_proposal']=z
        W=T
        if z['paid_aux_lower_bits']>0:
            W=provider_wire(base,z['den'],z['programs']);assert len(W)-len(base)==z['fee_bytes']
        _,vv,PP=provider_read(W);bb=F(PP[k],vv);R['refit_beta']=str(bb);Path(prefix+'_writer.bin').write_bytes(W);save('relative proposal, direct bins pending')
        print(json.dumps({'stage':'relative proposal','beta':str(bb),'seconds':R['stages']['relative_proposal_s']}),flush=True)
        q0=perf_counter();S,G=bins(a.bins_lib,W,raw,off,mem,remaining(reserve));R['stages']['direct_bins_s']=perf_counter()-q0
        M=sum(ep(x['M'][1])for x in G);E=sum(ep(x['E'][1])for x in G);A=tuple((ep(x['J'][0]),ep(x['JP'][1]))for x in G if ep(x['J'][0])>0)
        R['direct_bins']={'stats':S,'groups':len(G),'J_lo':str(sum(j for j,u in A)),'M_hi':str(M),'E_hi':str(E)}
        q0=perf_counter();z=direct_opt(Grouped(bb,A,M,E),len(W),seconds=remaining(reserve));R['stages']['direct_proposal_s']=perf_counter()-q0;R['direct_proposal']=z
        # If conservative direct lower offers no positive paid birth, use
        # prior transferred positive direct rate as explicit alternative;
        # cannot exclude actual raw gain from weak lower. Transfer remains
        # exact scored incumbent.
        ll=z['rate']if z['lower']>0 else lam;C=direct_wire(W,ll.numerator,ll.denominator);R['refit_direct']=str(ll);Path(prefix+'_refit.bin').write_bytes(C);save('refit proposed, whole replay pending')
        print(json.dumps({'stage':'direct proposal','lambda':str(ll),'seconds':R['stages']['direct_proposal_s'],'paid_aux_lower':str(z['lower'])}),flush=True)
        if C==transfer:R['refit']=R['transfer'];R['same_checkpoint']=True;save('same exact transfer checkpoint');return R
        q0=perf_counter();r=direct_score(a.direct_lib,W,ll.numerator,ll.denominator,raw,off,mem,remaining(),fee=len(C)-len(base));R['stages']['refit_score_s']=perf_counter()-q0;R['refit']=report(r,C,base)
        # Exact positive native interval sign, no floating-score acceptance.
        strict=compare_endpoint(r['paid'][0],s['paid'][1])>0
        R['refit_strict_paid_improvement']=strict
        if strict:Path(prefix+'.bin').write_bytes(C);R['selected']='refit'
        elif compare_endpoint(s['paid'][0],r['paid'][1])<=0:R['refit_overlap_unresolved']=True
        save('exact source comparison complete');return R
    except (Unresolved,ValueError)as ex:R['refit_refused']=str(ex);save('exact transfer retained; refit unresolved');return R

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--transfer',required=True);p.add_argument('--raw',required=True);p.add_argument('--metadata',required=True);p.add_argument('--out',required=True);p.add_argument('--seconds',required=True,type=float);p.add_argument('--memory',required=True,type=int);p.add_argument('--base-sha');p.add_argument('--transfer-sha');p.add_argument('--post-lib',default='./libprovider_posterior.so');p.add_argument('--bins-lib',default='./libdirect_bins.so');p.add_argument('--direct-lib',default='./libdirect_provider.so');a=p.parse_args();print(json.dumps(fit(a),default=str),flush=True)
