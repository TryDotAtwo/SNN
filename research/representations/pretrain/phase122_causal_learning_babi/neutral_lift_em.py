"""NCL1/NCL2 nonneutral all-use effective-arm M-step proposals.

Current native posterior provides directed J_l,J_boost,w,M_s and P_s(w).
Effective normalized shadow p_l=d_l/D, boost beta_w=(d_l/D)*u_w/v
(NCL1) or u_w/v (NCL2). Exact Q separates shadow-length multinomial
and boost log-sum-exp. Scalar source-only proposal uses aggregate Jensen
upper of denominator change, actual ULEB rectangle neighbors and code.
"""
from fractions import Fraction as F
from math import lcm,gcd
from collections import Counter
from struct import iter_unpack
from time import perf_counter
from neutral_lift_birth import ep,log2lo,inv_ln2_upper
from certified_log_accumulation import log2_bounds
from ctw_quant_row import predecessor
from phase100_neutral_lift import read,wire

def log2hi(q,p):
    q=F(q);a,b=log2_bounds(q.numerator,p);c,d=log2_bounds(q.denominator,p);return F(b-c,1<<p)

def directed_rows(raw):
    if len(raw)%32:raise ValueError('R32 packet extent')
    for a,b,c,d in iter_unpack('<QqQq',raw):
        l=ep((a,b));h=ep((c,d))
        if not 0<=l<=h:raise ValueError('positive directed packet')
        yield l,h

def sum_ceil(rows,p):
    S=1<<p;z=0
    for x in rows:
        q=x*S;z+=(q.numerator+q.denominator-1)//q.denominator
    return F(z,S)

def sum_floor(rows,p):
    S=1<<p;z=0
    for x in rows:
        q=x*S;z+=q.numerator//q.denominator
    return F(z,S)

def root_neighbor(q,A,B):
    a=predecessor(A,B,q,1)
    b=predecessor(B,A,1/q,1)
    return tuple(F(u,v)for v,u in (x for x in (a,None if b is None else(b[1],b[0]))if x is not None))

def width_caps():return tuple(min((1<<64)-1,(1<<(7*k))-1)for k in range(1,11))

def shadow_counts(duration,boost,lengths):
    R=[]
    for l,(a,b)in enumerate(duration):
        Q=[boost[j]for j,x in enumerate(lengths)if x==l]
        R.append((max(F(0),a-sum(y for x,y in Q)),max(F(0),b-sum(x for x,y in Q))))
    return tuple(R)

def factor_effective(base,tickets,boost,words,effective):
    D=sum(tickets);R={}
    for w,b in zip(words,boost):
        if b<=0:continue
        if effective:R[w]=b
        else:
            if not tickets[len(w)]:return None
            R[w]=b*D/tickets[len(w)]
    v=lcm(*(x.denominator for x in R.values()));U={w:int(v*b)for w,b in R.items()}
    g=gcd(v,*U.values());v//=g;U={w:u//g for w,u in U.items()}
    if not 0<v<1<<64 or any(not 0<u<1<<64 for u in U.values()):return None
    return wire(base,tickets,v,U,effective=effective)

def propose_single(cp,meta,launch,probs):
    st=perf_counter();base,d,v,W=read(cp);words=tuple(W);old_eff=cp[:4]==b'NCL2'
    if len(words)!=1 or meta['words']!=1:raise ValueError('single effective boost scalar')
    w=words[0];D=sum(d);b0=F(W[w],v)*(1 if old_eff else F(d[len(w)],D))
    P=tuple(directed_rows(probs));M=tuple(directed_rows(launch))
    if len(P)!=len(M)or len(M)!=meta['active_states']or any(p[1]>1 for p in P):raise ValueError('posterior / continuation packet')
    J=tuple(map(ep,meta['boost'][0]));Nlo=sum(x for x,y in M);Nhi=sum(y for x,y in M)
    if not 0<J[0]<=J[1]<Nlo:raise ValueError('interior positive boost count')
    # Directed total exposure at old beta. Fixed tick precision from
    # all native uint64 ticket ratios and <1/32 bit rounding budget.
    p=(32*len(M)*(1<<64)).bit_length()
    Slo=sum_floor((x*a/(1+b0*a)for(x,y),(a,b)in zip(M,P)),p)
    Shi=sum_ceil((y*b/(1+b0*b)for(x,y),(a,b)in zip(M,P)),p)
    if J[0]<=b0*Shi:return None,dict(reason='no robust increasing effective boost direction')
    # Jensen denominator majorant M log(1+delta*S/M), monotone in
    # M,S for positive delta; stationary ratio of conservative lower.
    root=J[0]*(1-b0*Shi/Nhi)/(Shi*(1-J[0]/Nhi))
    assert root>b0
    logp=(32*max(1,int(Nhi)+1)).bit_length()
    # Exact actual directed derivative at a positive ratio; use bounded
    # per-term fixed ticks rather than huge denominator LCM.
    def derivative(t):
        lo=sum_floor((x*t*a/(1+t*a)for(x,y),(a,b)in zip(M,P)),p)
        hi=sum_ceil((y*t*b/(1+t*b)for(x,y),(a,b)in zip(M,P)),p)
        return J[0]-hi,J[1]-lo
    # Monotone root bracket starts at old; doubling until sign negative.
    lo=b0;hi=max(2*b0,root);bracket=True
    while True:
        a,b=derivative(hi)
        if b<0:break
        if a<=0 or hi>=F((1<<64)-1):
            bracket=False;break
        lo=hi;hi=min(2*hi,F((1<<64)-1))
    # Need only resolve one-byte ratio separation; widths >1 additionally
    # offered near Jensen stationary and this bracket midpoint. If
    # endpoints unresolved, the Jensen root is the only certified target.
    sep=F(1,127**2)
    while bracket and hi-lo>sep:
        q=(lo+hi)/2;a,b=derivative(q)
        if a>0:lo=q
        elif b<0:hi=q
        else:break # directed uncertainty, no false exclusion
    target=(lo+hi)/2 if bracket else root
    best=None;offers=set();seen=set();trials=0
    # In each cumulative physical numerator/denominator width rectangle,
    # nearest ratio on either side of the conservative smooth optimum
    # is sufficient for unpriced Jensen lower in that rectangle. Actual
    # zlib fee is nonmonotone, so this is an offered physical menu ONLY.
    for effective in(0,1):
        scale=F(1)if effective else F(D,d[len(w)])
        for q in(root,target):
            for A in width_caps():
                for B in width_caps():
                    for t in root_neighbor(q*scale,A,B):
                        b=t/scale
                        if b>b0:offers.add((b,bool(effective)))
    for b,effective in sorted(offers):
        if b<=b0:continue
        z=factor_effective(base,d,(b,),words,effective)
        if z is None or z in seen:continue
        seen.add(z);trials+=1;delta=b-b0
        Q=J[0]*log2lo(b/b0,logp)-Nhi*log2hi(1+delta*Shi/Nhi,logp)
        paid=Q-8*(len(z)-len(cp))
        if best is None or paid>best[0]:best=paid,Q,b,z
    A=tuple(tuple(map(ep,x))for x in meta['duration']);S=shadow_counts(A,(J,),(len(w),));T0=sum(a for a,b in S);T1=sum(b for a,b in S)
    U=F(0)
    for l,(a,b)in enumerate(S):
        if not d[l]:
            if b:raise ValueError('unrepresented shadow length')
            continue
        if not T0:continue
        q=F(d[l],D);x=a/T1;y=b/T0
        U+=max(abs(x-q),abs(y-q))**2/q
    shadow_upper=T1*U*inv_ln2_upper(int(T1)+1)if T0 else None
    if best is None:return None,dict(reason='no native physical scalar candidate')
    gain,Q,b,z=best
    return z,dict(old_effective=str(b0),new_effective=str(b),actual_mode=z[:4].decode(),fee_delta_bytes=len(z)-len(cp),raw_aux_lower_bits=float(Q),paid_aux_lower_bits=float(gain),shadow_shape_continuous_gain_upper_bits=None if shadow_upper is None else float(shadow_upper),jensen_root=float(root),directed_true_root_bracket=(float(lo),float(hi))if bracket else None,directed_root_uncertainty=float(hi-lo)if bracket else None,physical_offers=len(offers),actual_wires=trials,fit_seconds=perf_counter()-st,scope='fixed incumbent one-word/length support, same shadow shape; actual lower auxiliary only, whole raw replay authority; nominal ULEB nearest candidates with actual zlib fee, not global physical scalar optimum')

def actual_main():
    from pathlib import Path
    import json,hashlib,resource
    m=json.loads(Path('phase100_post_incumbent_result.json').read_text());cp=Path('phase100_lift_birth_l2.bin').read_bytes()
    if hashlib.sha256(cp).hexdigest()!=m['cp_sha']:raise ValueError('posterior incumbent provenance')
    z,R=propose_single(cp,m,Path('phase100_post_incumbent_launch.r32').read_bytes(),Path('phase100_post_incumbent_probs.r32').read_bytes())
    if z is not None:
        assert read(z)
        name='phase100_effective_em_offer.bin';Path(name).write_bytes(z);R.update(checkpoint=name,sha256=hashlib.sha256(z).hexdigest())
    R.update(source_sha=m['source_sha'],old_cp_sha=m['cp_sha'],rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    Path('phase100_effective_em_result.json').write_text(json.dumps(R,indent=2));print(json.dumps(R,indent=2))
if __name__=='__main__':actual_main()
