"""Frozen single external contiguous block evaluation; no model fitting."""
import json,time,resource
def verify_eval(raw,cp,frozen,order2_ticket,phase=P if 'P' in globals() else 4096):
    P=phase;tab,D,t=unroll(cp);s,a=all_laws(raw,tab,D,P);b=s[:,D]*(1-t/256)+a[:,D]*t/256
    w=unpackpos(frozen);n=len(raw);st=time.perf_counter()
    laws={"base":b,"order2":s[:,2]*(1-order2_ticket/256)+a[:,2]*order2_ticket/256,
          "frozen_joint":mixture(raw,b,P,w),
          "same_ticket_literal":mixture(raw,b,P,{(0,d):z for (m,d),z in w.items()}),
          "matched_off_long":mixture(raw,b,P,w,cut=D)}
    # The unpriced best literal control was frozen on calibration; the paid best literal is exactly OFF.
    laws["best_unpaid_literal2758"]=mixture(raw,b,P,{(0,2758):1})
    laws["best_single_geo72"]=mixture(raw,b,P,{(1,72):1})
    rows={}
    for k,q in laws.items():
        ell=np.log(q/b);rows[k]=dict(nats=float(-np.log(q).sum()),bpb=float(-np.log2(q).mean()),gain=float(ell.sum()),
                        page_gains=ell.reshape(-1,P).sum(axis=1).tolist())
    # Independent self-contained exact rational chronological predictor, show maximum observed mass discrepancy.
    # Atoms first choose history then emit; snapshot direct historical replay on deterministic first/middle/last page states.
    head=PositionHead(ExactWB(cp),frozen,P);mx=0.;norms=[];sums_exact=0;max_bits=0;elapsed=time.perf_counter()
    bg_bytes=0
    for i,y in enumerate(raw):
        if i in (0,P//2,P-1):
            assert sum(head.prob(x) for x in range(256))==1;norms.append(i)
        prob=head.prob(y);mx=max(mx,abs(float(prob)-laws['frozen_joint'][i]));head.observe(y)
        if (i+1)%P==P-1:max_bits=max(max_bits,sum(z.bit_length() for z in head.bits.values()))
    ell=np.log(laws["frozen_joint"]/b)
    marginal=np.bincount(np.frombuffer(raw,'uint8'),weights=ell,minlength=256)
    return dict(results=rows,occs=int(n),weights=[[i,d,z] for (i,d),z in w.items()],max_abs_float=mx,
                exact_normalized_positions=norms,max_phase_payload_bitlength_sum=max_bits,exact_eval_seconds=time.perf_counter()-elapsed,
                pageheads=P,byte_contributions=sorted(enumerate(marginal.tolist()),key=lambda v:-v[1])[:6],
                rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
