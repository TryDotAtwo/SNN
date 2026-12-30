# SPDX-License-Identifier: Apache-2.0
"""Validation quality and empirical Bayes scheduling, with measured costs."""
import math
import numpy as np


def split(n):
    # Balance m/n held out with 1/sqrt(m) resolution.
    if n<3: raise ValueError("need a fit set and validation")
    return max(2,n-math.ceil(n**(2/3)))


def decide(records,remaining,deadline=None,max_loss=None):
    if remaining<=0: raise ValueError("positive residual work")
    a=[v for v in records if math.isfinite(v["val_loss"]) and math.isfinite(v["latency_s"])]
    if deadline is not None: a=[v for v in a if v["latency_s"]<=deadline]
    if max_loss is not None: a=[v for v in a if v["val_loss"]<=max_loss]
    if not a: return dict(choice=None,reason="no measured candidate within contract")
    # Sunk study costs stay in the experiment ledger.
    def cost(v): return remaining*v["latency_s"]+v.get("switch_s",0.)
    best=math.inf
    frontier=[]
    for v in sorted(a,key=lambda v:(cost(v),v["val_loss"])):
        if v["val_loss"]<best:
            frontier.append(v["id"])
            best=v["val_loss"]
    pick=min(a,key=lambda v:(v["val_loss"],cost(v))) if max_loss is None else min(a,key=cost)
    return dict(choice=pick["id"],estimated_s=cost(pick),frontier=frontier,
                remaining=remaining,val_loss=pick["val_loss"])


def schedule(rows,actions,remaining,probes=(),observe=None):
    """Each row is a prior matched workload. Keep failures and indeterminate
    outcomes, include fallback recovery in costs, never mix different answers.
    Charge a probe for all extra work including switching or lost useful work.
    """
    if not rows or not actions or remaining<=0: raise ValueError("empty decision")
    costs=np.asarray([[s["cost"][a]*remaining+s.get("switch",{}).get(a,0.)
                       for a in actions] for s in rows],float)
    if not np.isfinite(costs).all(): raise ValueError("missing recovery cost")
    prior=costs.mean(0)
    default=actions[int(prior.argmin())]
    direct=best=float(prior.min())
    result=dict(action=default,direct_s=direct,rows=len(rows),probes={},executed=False,
                perfect_info_s=max(0.,direct-float(costs.min(1).mean())))
    selected=None
    for key in probes:
        if not all(key in s.get("probe",{}) for s in rows):
            result["probes"][key]="missing joint probe outcomes and costs"
            continue
        groups={}
        fee=0.
        for i,s in enumerate(rows):
            outcome,extra=s["probe"][key]
            if not math.isfinite(extra) or extra<0: raise ValueError("unpriced probe")
            groups.setdefault(outcome,[]).append(i)
            fee+=extra/len(rows)
        post=0.
        policy={}
        for outcome,indices in groups.items():
            posterior=costs[indices].mean(0)
            policy[outcome]=actions[int(posterior.argmin())]
            post+=float(posterior.min())*len(indices)/len(rows)
        result["probes"][key]=dict(gross_s=direct-post,fee_s=fee,net_s=direct-post-fee,
                                   outcomes={str(k):len(v) for k,v in groups.items()})
        if post+fee<best: best,selected,update=post+fee,key,policy
    result.update(preferred_probe=selected,expected_s=best)
    if selected is not None and observe is not None:
        outcome=observe(selected)
        result.update(action=update.get(outcome,default),executed=True,
                      known_outcome=outcome in update)
    return result
