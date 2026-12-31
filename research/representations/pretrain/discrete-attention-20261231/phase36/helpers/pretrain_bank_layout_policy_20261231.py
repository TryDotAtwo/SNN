"""Separate exact physical representation from explicitly approximate model.
No guessed scalar memory price or scope transfer of a FIT quality claim."""
from dataclasses import dataclass
from fractions import Fraction as F
from bank_layout_codec import width
@dataclass(frozen=True)
class Candidate:
    name:str
    resource_upper:tuple  # includes conversion/replay/peak where required
    same_law:bool
    loss_upper:object=None
    scope:object=None
def certified_choices(candidates,resource_caps,loss_cap=None,scope=None):
    # Default exact-only. Approximate mode requires explicit loss tolerance
    # and actual certificate for requested scope. Unknown is not infeasible.
    assert loss_cap is None or F(loss_cap)>=0
    valid=[];unresolved=[]
    for x in candidates:
        if len(x.resource_upper)!=len(resource_caps):raise ValueError('resource dimensions')
        if any(v is None for v in x.resource_upper):unresolved.append((x.name,'unknown resource envelope'));continue
        if any(v>c for v,c in zip(x.resource_upper,resource_caps)):continue
        if x.same_law:ell=F(0)
        else:
            if loss_cap is None:continue
            if x.loss_upper is None or scope is None or x.scope!=scope:unresolved.append((x.name,'wrong/missing quality scope'));continue
            ell=F(x.loss_upper)
            if ell>F(loss_cap):continue
        valid.append((x,ell))
    # Pareto in conservative resource+quality upper envelopes, not claimed
    # actual-value dominance for an uncertain resource scenario.
    def coords(x):return x[0].resource_upper+(x[1],)
    R=[]
    for x in sorted(valid,key=lambda q:(coords(q),q[0].name)):
        if any(all(a<=b for a,b in zip(coords(y),coords(x)))for y in R):continue
        R=[y for y in R if not all(a<=b for a,b in zip(coords(x),coords(y)))];R.append(x)
    return dict(choices=tuple(R),unresolved=tuple(unresolved),scope='declared candidate menu; no universal impossibility claim')
def fixed_sparse_payload(banks,cells,horizon,A,J,D,map_bytes=0,counter_bytes=None):
    """Fixed packed sorted support-record snapshot, no per-row tags.
    One global counter width from declared horizon. Every bank stores one
    local total and direct ticket vector, compact end offsets. At a
    continuous reset-free observed trace, nonzero cells monotone.
    Does not price process metadata, runtime compaction scratch or capacity
    for unobserved different inputs. Actual counter widths need admission."""
    w=width(horizon)if counter_bytes is None else counter_bytes
    assert horizon<1<<(8*w) and cells<=min(banks*A,horizon)
    s=width(A-1);r=cells*(s+w);t=width(D-J+1)*J
    o=(banks+1)*width(r)
    n=banks*(w+t)
    return dict(records=r,local_totals_tickets=n,offsets=o,map=map_bytes,total=r+n+o+map_bytes)
