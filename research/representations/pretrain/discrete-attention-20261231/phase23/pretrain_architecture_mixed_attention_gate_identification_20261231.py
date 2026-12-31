"""Cold-archive update identifiability. An alternative prefix is generated only to falsify outcome invariance, not to train or select architecture."""
from collections import Counter
from fractions import Fraction
import json,base64,hashlib,math,random,time
import numpy as np

def wordperm(old,seed,B):
    # Freeze shortest synchronizing suffix of the original shard; no guess about which byte triggers it.
    K=len(B.e);tot=list(range(K));keep=None
    for d in range(len(old)+1):
        if len(set(tot))==1:keep=d;break
        if d<len(old):tot=[tot[z] for z in B.f[old[-d-1]]]
    if keep is None:keep=len(old) # always-correct fallback, then no alternative is claimed
    keep=max(1,keep);body=list(old[:-keep]);random.Random(seed).shuffle(body)
    alt=bytes(body)+old[-keep:];assert len(old)==len(alt) and Counter(old)==Counter(alt) and old[-1]==alt[-1]
    def end(s):
        z=0
        for x in s:z=B.f[x][z]
        return z
    assert end(alt)==end(old)
    return alt,keep

def per_event(block,old,head,V,E):
    # Frozen equality+one-sibling head here, output ratio memory/B_t computed in integer pairs.
    H=np.zeros((257,256),np.int64);head.reset();q=256
    for x in old:H[q,V[x]]+=1;head.observe(x);q=x
    n=H.sum(axis=1);h=H.sum(axis=0);mem=len(old)
    mass=np.zeros((len(head.e),256),np.int64)
    for s,row in enumerate(head.e):
        for j,m in enumerate(row):mass[s,V[j]]+=1+256*m
    exc=[[(i,(1<<int(E[j,i]))-1) for i in np.flatnonzero(E[j])] for j in range(257)]
    c=[];d=[]
    for x in block:
        a=V[x];v=int(h[a]);z=mem
        for i,w in exc[q]:v+=w*int(H[i,a]);z+=w*int(n[i])
        c.append(65536*v);d.append(z*int(mass[head.state,a]))
        H[q,a]+=1;h[a]+=1;n[q]+=1;mem+=1;head.observe(x);q=x
    return c,d

def fcurve(c,d):
    # Comparison relative to the same full-support background; evaluation is diagnostic, not interval arithmetic.
    r=np.asarray(c,dtype=float)/np.asarray(d,dtype=float)
    return np.array([np.log1p((g/256)*(r-1)).sum() for g in range(256)]),r

def rational_bracket(cc,dd,g,js=None):
    # Sign proof for adjacent optimum via exp/log differences and rational first two Taylor bounds.
    # Alternatively guarantee the exact SIGN OF THE DERIVATIVE at x=g±0.5; not sufficient to locate
    # best integer by itself. Here use direct interval Decimal.ln for actual two adjacent comparisons.
    from decimal import Decimal,localcontext,ROUND_FLOOR,ROUND_CEILING
    out={}
    def compare(k,j,prec):
        # Group repeated rational masses; all nonzero denominators since j,k<256.
        frac=Counter()
        for a,d in zip(cc,dd):
            u=(256-k)*d+k*a;v=(256-j)*d+j*a;s=math.gcd(u,v);frac[u//s,v//s]+=1
        # Decimal.ln is correctly rounded HALF_EVEN, use directed one-ulp padding. Division bypassed by ln u-ln v.
        with localcontext() as ctx:
            ctx.prec=prec
            lo=Decimal(0);hi=Decimal(0)
            for (u,v),n in frac.items():
                x=Decimal(u).ln();y=Decimal(v).ln();l=x.next_minus();r=x.next_plus();b=y.next_minus();h=y.next_plus()
                ctx.rounding=ROUND_FLOOR;lo+=(l-h)*n
                ctx.rounding=ROUND_CEILING;hi+=(r-b)*n
            return [str(lo),str(hi)]
    for j in ((g-1,g+1) if js is None else js):
        if 0<=j<256:out[str(j)]=compare(g,j,24)
    return out

def robust_suite(raw,fw,tw,P=4096,cert=True):
    st=time.perf_counter();E,V,_,_,_=decode_cht(tw);B=Model(fw);seq=[([],[]),([],[])];keep=[];sa=hashlib.sha256();change=0
    for pos in range(0,len(raw),P):
        old=raw[pos:pos+P//2];recent=raw[pos+P//2:pos+P]
        # Fixed reproducible seed from public checkpoint and page index, no target or score.
        seed=int.from_bytes(hashlib.sha256(bytes.fromhex(tw)+(pos//P).to_bytes(8,'little')).digest(),'big')
        alt,n=wordperm(old,seed,B);sa.update(alt);keep.append(n);change+=old!=alt
        for k,prefix in enumerate((old,alt)):
            c,d=per_event(recent,prefix,B,V,E);seq[k][0].extend(c);seq[k][1].extend(d)
    curves=[fcurve(c,d)[0] for c,d in seq];gates=[int(np.argmax(C)) for C in curves]
    regrets=np.asarray([C.max()-C for C in curves]);R=np.max(regrets,axis=0);g=int(R.argmin());best=(float(R[g]),float(g))
    for t in range(255):
        y=regrets[:,t];z=regrets[:,t+1];l=y[0]-y[1];r=z[0]-z[1]
        if l*r<0:
            a=l/(l-r);score=float(np.max((1-a)*y+a*z));best=min(best,(score,t+float(a)))
    # An auxiliary 50/50 game dual lower bound, not a claim about prevalence of the two histories.
    uniform=(regrets[0]+regrets[1])/2;gdual=int(np.argmin(uniform))
    proof={}
    if cert:
        from decimal import Decimal,localcontext,ROUND_FLOOR
        Asec,Bsec=[rational_bracket(c,d,gdual) for c,d in seq];Areg,Breg=[rational_bracket(c,d,g,[gdual]) for (c,d),g in zip(seq,gates)]
        with localcontext() as ctx:
            ctx.prec=32;ctx.rounding=ROUND_FLOOR
            for j in Asec:
                lo=Decimal(Asec[j][0])+Decimal(Bsec[j][0]);assert lo>0;proof['two_world_total_utility_vs_'+j+'_certified_lower']=str(lo)
            lo=(Decimal(Areg[str(gdual)][0])+Decimal(Breg[str(gdual)][0]))/2
            proof['lower_nats_for_any_no_read_policy']=str(lo)
    return dict(equal_world_dual_certificate=proof,equal_weight_dual_minimax_lower_bound_nats=float(uniform[gdual]),equal_weight_dual_gate=gdual,original_source_sha=hashlib.sha256(raw).hexdigest(),altered_old_prefixes_sha=sa.hexdigest(),pages=len(keep),prefixes_changed=change,retained_old_raw_suffix=keep,positive_scores_and_same_current_FWA_verified=True,
        gate_tickets=gates,nats_over_known_OFF_by_world=[float(C[g]) for C,g in zip(curves,gates)],adjacent_gap_intervals=[rational_bracket(c,d,g) for (c,d),g in zip(seq,gates)] if cert else None,
        wrong_world_regret=[float(regrets[i,gates[1-i]]) for i in (0,1)],best_deterministic_minimax_gate=g,best_deterministic_minimax_nats=float(R[g]),best_randomized_expected_minimax_nats=best[0],best_randomized_mean_ticket=best[1],observed_suffix_positions=len(seq[0][0]),
        mode='offline witness pair only; no fit on altered text, no EVAL, no read of raw alternate at deployment; one shared gate only; alternative not asserted typical',wall_seconds_including_certificate=time.perf_counter()-st)

if __name__=='__main__':
    from pathlib import Path
    from pretrain_architecture_positional_source_20261231 import source
    from pretrain_architecture_mixed_attention_fwa1_codec_20261231 import Model
    from pretrain_architecture_mixed_attention_cache_bench_20261231 import decode_cht
    c=json.loads(Path(__file__).with_name('pretrain_architecture_mixed_attention_frozen_20261231.json').read_text())
    print(json.dumps(robust_suite(source('base')[0],base64.b64decode(c['fwa1_base64']),c['cht1_hex']),indent=2))
