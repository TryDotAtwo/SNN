# SPDX-License-Identifier: Apache-2.0
"""Ordinary calls can use matching past fits. The factorial study opts in explicitly."""
from cells import Plan,PLANS,PRIOR,REFERENCE

def candidates(p,*,deadline_s,remaining,history=()):
    # With one tick, the two states start at zero. Neither reset nor
    # a recurrent weight can affect a spike before the window ends.
    legal=[q for q in PLANS if p.t>1 or (q.law=="lif" and q.matrix=="direct")]
    valid={q.name:q for q in legal}
    # A matched history groups all outcomes by the same source work,
    # including regimes in which compilation or convergence failed.
    support=[r for r in history if set(r["methods"])>=set(valid) and r["compatible"]]
    if not support:
        # Unknown performance. Offer the complete supported panel, starting
        # with the prior deployments. A wall budget can defer later entries.
        return sorted(legal,key=lambda q:(q!=REFERENCE,q!=PRIOR,q.banks,q.law,q.slope,q.matrix))
    def cost(plan):
        rows=[r["methods"][plan.name] for r in support]
        def miss(r):return not r["ok"] or (deadline_s is not None and r["latency_s"]>deadline_s)
        return (sum(map(miss,rows)),sum(r["val_loss"] for r in rows if not miss(r)),
                sum(r["setup_s"]+r["train_s"]+remaining*r["latency_s"]+r.get("recovery_s",0) for r in rows))
    return sorted(legal,key=cost)
