# SPDX-License-Identifier: Apache-2.0
"""Cost a direct training action versus adding one independent candidate.
No test labels, invented success rates or device-name dispatch.
"""
import math
from statistics import mean

def estimate(actions,baseline,history,remaining,deadline_s=None,price_s=None,wall_s=None):
    """Actions are names. Each history row is one complete compatible workload.

    A fee is the extra seconds through validation, including preparation and
    failures. A switch is incurred only for the chosen checkpoint. A missed
    deadline always retains the available solution. For speculative training
    a known valid direct option is required on every matched observation.
    """
    if not actions or baseline not in actions or remaining<=0:raise ValueError("work and actions")
    if price_s is not None and (price_s<0 or not math.isfinite(price_s)):raise ValueError("loss price")
    support=[h for h in history if h.get("compatible")]
    def cold(reason):
        return dict(direct=baseline,actions=[baseline],matched=len(support),probe=None,reason=reason)
    if not support:return cold("no matched joint observations")
    # Never delete an unsuccessful trial when forming a candidate's distribution.
    names=[k for k in actions if all(k in h["methods"] for h in support)]
    if baseline not in names:return cold("no paired baseline")
    def parse(r):
        ok=bool(r["ok"])
        if "fee_s" in r:fee=float(r["fee_s"])
        else:fee=sum(float(r.get(k,0.)) for k in ("setup_s","train_s","transfer_s","calibration_s"))
        if "fee_s" not in r and not all(k in r for k in ("setup_s","train_s")):
            raise ValueError("missing incremental trial costs")
        recovery=float(r.get("recovery_s",0.))
        switch=float(r.get("switch_s",0.))
        if not all(math.isfinite(c) and c>=0 for c in (fee,recovery,switch)):raise ValueError("unpriced action")
        if not ok:
            if "recovery_s" not in r:raise ValueError("missing recovery cost")
            return fee+recovery,None,"inconclusive" if r.get("inconclusive") else "failed"
        z=float(r["val_loss"]);latency=float(r["latency_s"])
        if not math.isfinite(z) or not math.isfinite(latency) or latency<0:raise ValueError("missing observation")
        if deadline_s is not None and latency>deadline_s:return fee+recovery,None,"late"
        return fee,(z,switch+remaining*latency),"ok"
    table={k:[parse(h["methods"][k]) for h in support] for k in names}
    reliable=[k for k in names if all(r[1] is not None for r in table[k])]
    if not reliable:return cold("no observed universally usable first action")
    def direct(k):
        values=table[k]
        fit=mean(r[0] for r in values)
        loss=mean(r[1][0] for r in values)
        total=fit+mean(r[1][1] for r in values)
        if price_s is None:return loss,total
        return total+remaining*price_s*loss,loss
    first=min(reliable,key=direct)
    note=dict(direct=first,actions=[first],matched=len(support),probe=None,
              complete_history=len(names),deferred_for_coverage=len(actions)-len(names),
              direct_observed_loss=mean(r[1][0] for r in table[first]),
              direct_work_s=mean(r[0]+r[1][1] for r in table[first]))
    if price_s is None:
        note["reason"]="no exchange rate for quality and work"
        return note
    def serve(e):return e[1]+remaining*price_s*e[0]
    reference=direct(first)[0]
    best=reference;ledger={}
    for other in names:
        if other==first:continue
        benefits=[];fees=[];labels={"failed":0,"late":0,"inconclusive":0,"no_improvement":0,"improved":0}
        for h,(fee_a,a,_),(fee_b,b,status) in zip(support,table[first],table[other]):
            # A joint history may price the second training after reusing a
            # build, data upload or warmup. Charge that amount only once.
            delta=h.get("after",{}).get(first,{}).get(other,fee_b)
            if not math.isfinite(delta) or delta<0:raise ValueError("incremental cost")
            fees.append(delta)
            gain=max(0.,serve(a)-serve(b)) if b is not None else 0.
            labels[status if b is None else "improved" if gain else "no_improvement"]+=1
            benefits.append(gain)
        fee=mean(fees);saving=mean(benefits)
        score=reference+fee-saving
        affordable=wall_s is None or max(r[0]+f for r,f in zip(table[first],fees))<=wall_s
        ledger[other]=dict(expected_incremental_s=fee,expected_saved_s=saving,
            net_s=saving-fee,outcomes=labels,within_observed_budget=affordable)
        if affordable and score<best:
            best=score;note.update(probe=other,actions=[first,other])
    note.update(direct_total_s=reference,selected_total_s=best,probes=ledger)
    return note

def recommend(p,*,deadline_s,remaining,history=(),start=None,preserve=False,price_s=None,wall_s=None):
    from cells import Plan,PLANS,REFERENCE
    if start is None:
        legal=[s for s in PLANS if p.t>1 or (s.law=="lif" and s.matrix=="direct")]
        base=REFERENCE if p.t>1 else Plan("lif",0,"fast","direct")
    else:
        base=start.plan
        legal=[s for s in PLANS if (s.law,s.banks)==(base.law,base.banks)]
    if preserve:legal=[s for s in legal if s.path==base.path]
    note=estimate([s.name for s in legal],base.name,history,remaining,deadline_s,price_s,wall_s)
    direct=[Plan.read(k) for k in note["actions"]]
    # These are retries on an observed failure only. Do not probe this tail
    # to fine-tune an already usable model.
    unused=[s for s in legal if s not in direct]
    tail=sorted(unused,key=lambda s:(s!=base,s.banks,s.slow,s.rule,s.name))
    return direct+tail,note

def candidates(p,*,deadline_s,remaining,history=()):
    """Compatibility order. The recommendation reports the discretionary prefix."""
    return recommend(p,deadline_s=deadline_s,remaining=remaining,history=history)[0]
